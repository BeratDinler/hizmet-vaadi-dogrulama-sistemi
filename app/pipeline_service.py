"""Tek bir yorumu uctan uca isleyen servis katmani.

Akis (batch pipeline 01-04 ile ayni mantik, tek yorum icin):
    1. 01_yorum_parcalama.yorumu_parcala      -> kural tabanli parcalama
    2. 02_llm_vaat_eslestirme.ollama_cagir    -> yerel Qwen2.5-7B ile JSON eslestirme
    3. 03_soft_dogrulama.soft_dogrula         -> otel bazli whitelist + GEN/DETAY temizligi
    4. 04_bertturk_duygu_karar                -> BERTurk duygu + UYUMLU/UYUMSUZ/BELIRSIZ karari

Batch pipeline'dan farklar:
    - Whitelist otel bazlidir (batch'te tum otellerin kodlari tek kume idi);
      boylece baska otelin kodu da halusinasyon olarak yakalanir.
    - Duygu girdisinden once Turkce-farkinda kucuk harf donusumu yapilir
      (Python'un str.lower() fonksiyonu "Iyi" -> "i yi" bolunmesine yol aciyordu).
    - Parcalamada 01'in duzeltilmis kopyasi kullanilir (legacy.parcalama_canli):
      uzun parca bolmede tek kelimelik sahte parca ("havuz") uretilmez.
    - Tekrar eden gecerli kodlar halusinasyon sayilmaz (kodlari_dogrula).
"""
from __future__ import annotations

import json
import logging
import socket
import threading
import time
import urllib.error
from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from . import legacy
from .config import Settings

log = logging.getLogger("hizmet_vaadi")


# --------------------------------------------------------------------------- hatalar
class ServiceError(Exception):
    """HTTP cevabina donusturulen, anlasilir servis hatasi."""

    status_code = 500
    kod = "SERVIS_HATASI"

    def __init__(self, mesaj: str, *, status_code: int | None = None, kod: str | None = None):
        super().__init__(mesaj)
        self.mesaj = mesaj
        if status_code is not None:
            self.status_code = status_code
        if kod is not None:
            self.kod = kod


class OllamaUnavailable(ServiceError):
    status_code = 503
    kod = "OLLAMA_ULASILAMIYOR"


class OllamaTimeout(ServiceError):
    status_code = 503
    kod = "OLLAMA_ZAMAN_ASIMI"


class HotelNotFound(ServiceError):
    status_code = 404
    kod = "OTEL_BULUNAMADI"


class SentimentUnavailable(ServiceError):
    status_code = 503
    kod = "DUYGU_MODELI_YOK"


# --------------------------------------------------------------------------- yardimcilar
def goreli_yol(yol) -> str:
    """API cevaplarinda kullanicinin mutlak dizinini sizdirmamak icin proje-goreli yol."""
    from .config import PROJE_KLASORU

    try:
        return yol.resolve().relative_to(PROJE_KLASORU).as_posix()
    except ValueError:
        return yol.name


def turkce_kucuk_harf(metin: str) -> str:
    """Turkce'ye uygun kucuk harf: I->ı, İ->i (str.lower() bunu yanlis yapar)."""
    return str(metin or "").replace("I", "ı").replace("İ", "i").lower()


def duygu_girdisi_hazirla(metin: str) -> str:
    """BERTurk egitim verisindeki formata benzetir (04'teki temizlik + Turkce kucuk harf)."""
    return legacy.duygu_karar().duygu_temizligi(turkce_kucuk_harf(metin))


def kodlari_dogrula(ham_kodlar: list[str], gecerli: set[str], ust_kod: dict[str, str]) -> tuple[list[str], list[str]]:
    """03_soft_dogrulama.soft_dogrula'yi tekrarlari ayiklayarak cagirir.

    Orijinal fonksiyon, gecerli bir kod LLM cevabinda iki kez gecerse ikinci kopyayi
    'katalog disi' listesine yaziyor (halusinasyon sayisini sisiriyor). Batch scripti
    degistirilmeden bu duzeltme burada yapilir.
    """
    tekil = list(dict.fromkeys(k for k in ham_kodlar if k))
    return legacy.soft_dogrulama().soft_dogrula(tekil, gecerli, ust_kod)


def json_gecerli_mi(ham_cevap: str) -> bool:
    try:
        veri = json.loads(str(ham_cevap or "").strip())
    except json.JSONDecodeError:
        return False
    return isinstance(veri, dict) and "eslesen_vaat_kodlari" in veri


# --------------------------------------------------------------------------- katalog
class VaatKatalogu:
    """Excel vaat katalogunu okur; otel bazli prompt, whitelist ve vaat metadatasi saglar."""

    GEREKLI = ["otel_adi", "hotel_code", "vaat_id", "ust_vaat_id", "kategori", "seviye", "llm_girdisi"]

    def __init__(self, df: pd.DataFrame):
        eksik = [k for k in self.GEREKLI if k not in df.columns]
        if eksik:
            raise ServiceError(f"Vaat kataloğunda eksik sütunlar: {eksik}")
        df = df.fillna("").astype(str)
        for kolon in df.columns:
            df[kolon] = df[kolon].str.strip()
        self.df = df[df["vaat_id"].ne("")].reset_index(drop=True)

    @classmethod
    def excelden(cls, yol) -> "VaatKatalogu":
        if not yol.exists():
            raise ServiceError(f"Vaat kataloğu bulunamadı: {yol}")
        return cls(pd.read_excel(yol, sheet_name="01_KATALOG_TEMIZ"))

    def oteller(self) -> list[dict[str, Any]]:
        sonuc = []
        for (kod, ad), grup in self.df.groupby(["hotel_code", "otel_adi"], sort=True):
            seviye = grup["seviye"].str.upper()
            sonuc.append(
                {
                    "hotel_id": kod,
                    "otel_adi": ad,
                    "vaat_sayisi": int(len(grup)),
                    "detay_vaat_sayisi": int(seviye.eq("DETAY").sum()),
                    "gen_vaat_sayisi": int(seviye.eq("GEN").sum()),
                    "kategoriler": sorted(grup["kategori"].unique().tolist()),
                }
            )
        return sonuc

    def otel(self, hotel_id: str) -> pd.DataFrame:
        anahtar = str(hotel_id or "").strip().upper()
        grup = self.df[self.df["hotel_code"].str.upper().eq(anahtar)]
        if grup.empty:
            gecerli = sorted(self.df["hotel_code"].unique().tolist())
            raise HotelNotFound(f"'{hotel_id}' kodlu otel katalogda yok. Geçerli kodlar: {gecerli}")
        return grup

    def prompt_metni(self, otel_df: pd.DataFrame) -> str:
        otel_adi = otel_df["otel_adi"].iloc[0]
        return legacy.llm_eslestirme().katalogu_prompta_cevir(otel_df, otel_adi)

    @staticmethod
    def whitelist(otel_df: pd.DataFrame) -> tuple[set[str], dict[str, str]]:
        return set(otel_df["vaat_id"]), dict(zip(otel_df["vaat_id"], otel_df["ust_vaat_id"]))

    @staticmethod
    def vaat_bilgisi(otel_df: pd.DataFrame) -> dict[str, dict[str, str]]:
        return {
            r["vaat_id"]: {
                "vaat_id": r["vaat_id"],
                "vaat_metni": r["llm_girdisi"],
                "kategori": r["kategori"],
                "seviye": r["seviye"].upper(),
                "ust_vaat_id": r["ust_vaat_id"] or None,
            }
            for r in otel_df.to_dict("records")
        }


# --------------------------------------------------------------------------- ollama
class OllamaClient:
    """02_llm_vaat_eslestirme.ollama_cagir'i (ayni prompt ve sampling ayarlari) kullanir."""

    def __init__(self, settings: Settings):
        self.settings = settings
        modul = legacy.llm_eslestirme()
        # 02 scripti URL'yi modul sabitinden okur; config'teki adrese yonlendir.
        modul.OLLAMA_URL = f"{settings.ollama_url}/api/chat"
        self._modul = modul

    def saglik(self) -> dict[str, Any]:
        try:
            cevap = requests.get(f"{self.settings.ollama_url}/api/tags", timeout=3)
            cevap.raise_for_status()
            modeller = [m.get("name", "") for m in cevap.json().get("models", [])]
        except requests.RequestException as hata:
            return {"ulasilabilir": False, "model": self.settings.ollama_model, "model_mevcut": False, "hata": str(hata)}
        return {
            "ulasilabilir": True,
            "model": self.settings.ollama_model,
            "model_mevcut": self.settings.ollama_model in modeller,
            "hata": None,
        }

    def eslestir(self, katalog_metni: str, parca: str) -> tuple[str, float]:
        prompt = self._modul.KULLANICI_PROMPTU.format(katalog=katalog_metni, parca=parca)
        basla = time.perf_counter()
        try:
            ham = self._modul.ollama_cagir(self.settings.ollama_model, prompt, self.settings.ollama_timeout_s)
        except urllib.error.HTTPError as hata:
            if hata.code == 404:
                raise OllamaUnavailable(
                    f"Ollama'da '{self.settings.ollama_model}' modeli yok. "
                    f"Kurmak için: ollama pull {self.settings.ollama_model}"
                ) from hata
            raise OllamaUnavailable(f"Ollama HTTP {hata.code} hatası döndürdü.") from hata
        except urllib.error.URLError as hata:
            if isinstance(hata.reason, (socket.timeout, TimeoutError)):
                raise OllamaTimeout(self._zaman_asimi_mesaji()) from hata
            raise OllamaUnavailable(
                f"Ollama'ya bağlanılamadı ({self.settings.ollama_url}). 'ollama serve' çalışıyor mu? "
                f"Kurulum yapmadan denemek için uygulamayı OTEL_DEMO=1 ile başlatın. Ayrıntı: {hata.reason}"
            ) from hata
        except (socket.timeout, TimeoutError) as hata:
            raise OllamaTimeout(self._zaman_asimi_mesaji()) from hata
        except (ConnectionError, OSError) as hata:
            raise OllamaUnavailable(f"Ollama bağlantı hatası: {hata}") from hata
        except json.JSONDecodeError as hata:
            raise ServiceError("Ollama geçersiz bir HTTP cevabı döndürdü.", status_code=502, kod="OLLAMA_GECERSIZ_CEVAP") from hata
        return ham, time.perf_counter() - basla

    def _zaman_asimi_mesaji(self) -> str:
        return (
            f"Ollama {self.settings.ollama_timeout_s:.0f} sn içinde cevap vermedi. "
            "Model ilk istekte VRAM'e yükleniyor olabilir; biraz sonra tekrar deneyin "
            "veya OTEL_OLLAMA_TIMEOUT değerini artırın."
        )


# --------------------------------------------------------------------------- BERTurk
class DuyguModeli:
    """Fine-tune edilmis BERTurk modelini bir kez yukler; VRAM yetmezse CPU'ya duser.

    Cihaz politikasi (OTEL_DEVICE):
      - cpu  : her zaman CPU
      - cuda : CUDA varsa CUDA, yoksa CPU (uyari ile)
      - auto : CUDA var VE bos VRAM >= OTEL_MIN_FREE_VRAM_MB ise CUDA, aksi halde CPU
    Calisma aninda: CUDA'dayken bos VRAM esigin altina inerse (or. Ollama 7B modeli
    VRAM'i doldurduysa) veya CUDA OOM alinirsa model kalici olarak CPU'ya tasinir ve
    istek CPU'da tekrar calistirilir. Istek basarisiz olmaz.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self.hazir = False
        self.hata: str | None = None
        self.cihaz = "yok"
        self.cpu_gecis_nedeni: str | None = None
        self._torch = None
        self._model = None
        self._tokenizer = None
        self._id2label: dict[int, str] = {}

    # -- yukleme -----------------------------------------------------------------
    def yukle(self) -> None:
        model_dir = self.settings.model_dir
        if not model_dir.exists():
            self.hata = (
                f"BERTurk model klasörü bulunamadı: {goreli_yol(model_dir)}. "
                "Model ağırlıkları depoda bulunmuyor; scripts/00_bertturk_finetune.py ile eğitin "
                "veya OTEL_BERTURK_MODEL_DIR ile yolunu verin."
            )
            log.warning(self.hata)
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            legacy.duygu_karar()  # temizlik ve karar fonksiyonlari
            self._torch = torch
            self._tokenizer = AutoTokenizer.from_pretrained(model_dir)
            model = AutoModelForSequenceClassification.from_pretrained(model_dir)
            model.eval()
            self._id2label = {int(k): v for k, v in model.config.id2label.items()}
            self._model = model
            self._cihaza_tasi(self._baslangic_cihazi())
            self.hazir = True
            self.hata = None
            log.info("BERTurk yüklendi (cihaz=%s)", self.cihaz)
        except Exception as hata:  # model bozuk / paket eksik: servis yine ayaga kalksin
            self.hata = f"BERTurk modeli yüklenemedi: {type(hata).__name__}: {hata}"
            self.hazir = False
            log.exception(self.hata)

    def _bos_vram_mb(self) -> float | None:
        torch = self._torch
        if torch is None or not torch.cuda.is_available():
            return None
        try:
            bos, _toplam = torch.cuda.mem_get_info()
            return bos / (1024 * 1024)
        except Exception:
            return None

    def _baslangic_cihazi(self) -> str:
        torch = self._torch
        istenen = self.settings.device
        cuda_var = torch is not None and torch.cuda.is_available()
        if istenen == "cpu":
            return "cpu"
        if not cuda_var:
            if istenen == "cuda":
                self.cpu_gecis_nedeni = "OTEL_DEVICE=cuda istendi ama CUDA kullanılamıyor"
            return "cpu"
        if istenen == "cuda":
            return "cuda"
        bos = self._bos_vram_mb()
        if bos is not None and bos < self.settings.min_free_vram_mb:
            self.cpu_gecis_nedeni = f"Başlangıçta boş VRAM {bos:.0f} MB < eşik {self.settings.min_free_vram_mb} MB"
            return "cpu"
        return "cuda"

    def _cihaza_tasi(self, cihaz: str) -> None:
        model = self._model
        if cihaz == "cuda":
            model = model.to("cuda")
            if self.settings.cuda_fp16:
                model = model.half()  # ~220 MB VRAM; Ollama ile birlikte 8 GB'a sigmasi icin
        else:
            model = model.float().to("cpu")
        self._model = model
        self.cihaz = cihaz

    def _cpuya_gec(self, neden: str) -> None:
        log.warning("BERTurk CPU'ya alınıyor: %s", neden)
        self.cpu_gecis_nedeni = neden
        self._cihaza_tasi("cpu")
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    # -- cikarim -----------------------------------------------------------------
    def tahmin(self, metinler: list[str]) -> list[tuple[str, float]]:
        if not self.hazir:
            raise SentimentUnavailable(self.hata or "BERTurk modeli hazır değil.")
        if not metinler:
            return []
        with self._lock:
            if self.cihaz == "cuda":
                bos = self._bos_vram_mb()
                if bos is not None and bos < self.settings.min_free_vram_mb:
                    self._cpuya_gec(f"Çalışma anında boş VRAM {bos:.0f} MB < eşik {self.settings.min_free_vram_mb} MB")
            try:
                return self._calistir(metinler)
            except Exception as hata:
                if self.cihaz == "cuda" and self._oom_mu(hata):
                    self._cpuya_gec(f"CUDA OOM: {hata}")
                    return self._calistir(metinler)
                raise

    def _oom_mu(self, hata: Exception) -> bool:
        torch = self._torch
        oom_sinifi = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if oom_sinifi is not None and isinstance(hata, oom_sinifi):
            return True
        return "out of memory" in str(hata).lower()

    def _calistir(self, metinler: list[str]) -> list[tuple[str, float]]:
        torch = self._torch
        sonuc: list[tuple[str, float]] = []
        for basla in range(0, len(metinler), self.settings.batch_size):
            batch = metinler[basla : basla + self.settings.batch_size]
            enc = self._tokenizer(
                batch, truncation=True, padding=True, max_length=self.settings.max_length, return_tensors="pt"
            )
            enc = {k: v.to(self.cihaz) for k, v in enc.items()}
            with torch.inference_mode():
                logits = self._model(**enc).logits.float()
            olasilik = torch.softmax(logits, dim=1)
            guven, idx = torch.max(olasilik, dim=1)
            for i, g in zip(idx.cpu().tolist(), guven.cpu().tolist()):
                sonuc.append((self._id2label[int(i)], float(g)))
        return sonuc

    def durum(self) -> dict[str, Any]:
        torch = self._torch
        bos = self._bos_vram_mb()
        return {
            "yuklu": self.hazir,
            "cihaz": self.cihaz,
            "istenen_cihaz": self.settings.device,
            "cuda_kullanilabilir": bool(torch is not None and torch.cuda.is_available()),
            "bos_vram_mb": round(bos) if bos is not None else None,
            "cpu_gecis_nedeni": self.cpu_gecis_nedeni,
            "etiketler": list(self._id2label.values()) if self._id2label else None,
            "model_dir": goreli_yol(self.settings.model_dir),
            "hata": self.hata,
        }


# --------------------------------------------------------------------------- pipeline
@dataclass
class PipelineService:
    settings: Settings
    katalog: VaatKatalogu
    ollama: OllamaClient
    duygu: DuyguModeli
    demo_modu: bool = False

    def analiz_et(self, hotel_id: str, review_text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        uyarilar: list[str] = []
        otel_df = self.katalog.otel(hotel_id)
        otel_kodu = otel_df["hotel_code"].iloc[0]
        otel_adi = otel_df["otel_adi"].iloc[0]

        if self.settings.strict_sentiment and not self.duygu.hazir:
            raise SentimentUnavailable(self.duygu.hata or "BERTurk modeli hazır değil.")

        # 1) parcalama (01)
        t = time.perf_counter()
        parcalar = legacy.parcalama_canli().yorumu_parcala(review_text)
        if len(parcalar) > self.settings.max_segments:
            uyarilar.append(f"Yorum {len(parcalar)} parçaya bölündü; ilk {self.settings.max_segments} parça işlendi.")
            parcalar = parcalar[: self.settings.max_segments]
        sure_parcalama = time.perf_counter() - t
        if not parcalar:
            uyarilar.append("Yorumdan analiz edilebilir bir parça çıkmadı (çok kısa veya yalnızca noktalama).")

        # 2-3) LLM eslestirme (02) + soft dogrulama (03)
        katalog_metni = self.katalog.prompt_metni(otel_df)
        gecerli, ust_kod = self.katalog.whitelist(otel_df)
        bilgi = self.katalog.vaat_bilgisi(otel_df)
        soft = legacy.soft_dogrulama()

        segmentler: list[dict[str, Any]] = []
        sure_llm = 0.0
        for sira, parca in enumerate(parcalar, start=1):
            ham, sure = self.ollama.eslestir(katalog_metni, parca)
            sure_llm += sure
            ham_kodlar = soft.ham_kodlari_oku(ham)
            kodlar, katalog_disi = kodlari_dogrula(ham_kodlar, gecerli, ust_kod)
            segmentler.append(
                {
                    "parca_id": sira,
                    "parca_metni": parca,
                    "llm_ham_cevap": ham,
                    "json_gecerli": json_gecerli_mi(ham),
                    "llm_ham_kodlar": ham_kodlar,
                    "eslesen_vaatler": [bilgi[k] for k in kodlar],
                    "katalog_disi_kodlar": katalog_disi,
                    "duygu": None,
                    "duygu_guven": None,
                    "karar": "ESLESME_YOK" if not kodlar else None,
                    "llm_sure_sn": round(sure, 3),
                }
            )
        gecersiz_json = sum(1 for s in segmentler if not s["json_gecerli"])
        if gecersiz_json:
            uyarilar.append(f"{gecersiz_json} parçada LLM beklenen JSON şemasını döndürmedi; eşleşme boş sayıldı.")

        # 4) BERTurk duygu + karar (04) - yalnizca eslesen parcalar (batch ile ayni)
        t = time.perf_counter()
        eslesen = [s for s in segmentler if s["eslesen_vaatler"]]
        if eslesen:
            if self.duygu.hazir:
                girdiler = [duygu_girdisi_hazirla(s["parca_metni"]) for s in eslesen]
                karar_uret = legacy.duygu_karar().karar_uret
                for s, (etiket, guven) in zip(eslesen, self.duygu.tahmin(girdiler)):
                    s["duygu"] = etiket
                    s["duygu_guven"] = round(guven, 4)
                    s["karar"] = karar_uret(",".join(v["vaat_id"] for v in s["eslesen_vaatler"]), etiket)
            else:
                uyarilar.append(f"Duygu analizi yapılmadı: {self.duygu.hata}")
                for s in eslesen:
                    s["karar"] = "DUYGU_YOK"
        sure_duygu = time.perf_counter() - t

        ozet = {"UYUMLU": 0, "UYUMSUZ": 0, "BELIRSIZ": 0, "DUYGU_YOK": 0}
        for s in eslesen:
            ozet[s["karar"]] = ozet.get(s["karar"], 0) + len(s["eslesen_vaatler"])

        return {
            "hotel_id": otel_kodu,
            "otel_adi": otel_adi,
            "parca_sayisi": len(segmentler),
            "eslesen_parca_sayisi": len(eslesen),
            "vaat_eslesme_sayisi": sum(len(s["eslesen_vaatler"]) for s in eslesen),
            "halusinasyon_kod_sayisi": sum(len(s["katalog_disi_kodlar"]) for s in segmentler),
            "karar_ozeti": ozet,
            "segmentler": segmentler,
            "modeller": {
                "llm": f"{self.settings.ollama_model} (kayıtlı cevap)" if self.demo_modu else self.settings.ollama_model,
                "duygu": (
                    "BERTurk (kayıtlı cevap)" if self.demo_modu
                    else str(self.settings.model_dir.name) if self.duygu.hazir else None
                ),
                "duygu_cihazi": self.duygu.cihaz,
            },
            "sure_sn": {
                "parcalama": round(sure_parcalama, 4),
                "llm": round(sure_llm, 3),
                "duygu": round(sure_duygu, 4),
                "toplam": round(time.perf_counter() - t0, 3),
            },
            "uyarilar": uyarilar,
            "demo_modu": self.demo_modu,
        }
