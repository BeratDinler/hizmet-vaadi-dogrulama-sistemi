"""LLM/GPU gerektirmeyen saf fonksiyon testleri + sahte (mock) bagimliliklarla API testleri."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from app import legacy
from app.pipeline_service import (
    OllamaUnavailable,
    PipelineService,
    VaatKatalogu,
    json_gecerli_mi,
    kodlari_dogrula,
    turkce_kucuk_harf,
)

parcalama = legacy.parcalama()
soft = legacy.soft_dogrulama()


# ----------------------------------------------------------------------------- 01: parcalama
def test_cumle_sonlarindan_bolunur():
    parcalar = parcalama.yorumu_parcala("Oda cok temizdi. Personel ilgiliydi! Tekrar gelir miyiz?")
    assert parcalar == ["Oda cok temizdi.", "Personel ilgiliydi!", "Tekrar gelir miyiz?"]


def test_zitlik_baglacinda_bolunur_ve_baglac_ikinci_parcada_kalir():
    parcalar = parcalama.yorumu_parcala("Yemekler harikaydi ama havuz cok kalabalikti.")
    assert parcalar == ["Yemekler harikaydi", "ama havuz cok kalabalikti."]


def test_html_url_emoji_ve_kisa_parcalar_temizlenir():
    metin = "Harika&nbsp;bir <b>tatil</b> 😀 https://ornek.com idi!!! Ok. ..."
    parcalar = parcalama.yorumu_parcala(metin)
    assert parcalar == ["Harika bir tatil idi!"]  # "Ok." (<5 karakter) ve "..." atilir


def test_uzun_parca_konu_baslangicindan_bolunur():
    uzun = ("Tatil genel olarak cok keyifliydi ve her sey yolundaydi " * 5).strip() + ", havuz temizdi ve genisti"
    assert len(uzun) > 260
    # Bilinen batch davranisi: 01 yakalayan grup yuzunden tek kelimelik sahte "havuz" parcasi uretir.
    assert parcalama.uzun_parcayi_konudan_bol(uzun)[1] == "havuz"
    # Canli servisin kullandigi duzeltilmis kopya: dogru iki parca.
    parcalar = legacy.parcalama_canli().uzun_parcayi_konudan_bol(uzun)
    assert parcalar == [uzun.split(", havuz")[0], "havuz temizdi ve genisti"]
    # Diskteki 01 modulu degismedi (iki ayri modul nesnesi).
    assert legacy.parcalama() is not legacy.parcalama_canli()


# ----------------------------------------------------------------------------- 03: JSON parse
@pytest.mark.parametrize(
    "ham, beklenen",
    [
        ('{"eslesen_vaat_kodlari":["RIX_A09","RIX_GEN_HAVUZ"]}', ["RIX_A09", "RIX_GEN_HAVUZ"]),
        ('{"eslesen_vaat_kodlari":"RIX_A09"}', ["RIX_A09"]),  # string -> tek elemanli liste
        ('{"eslesen_vaat_kodlari":[" RIX_A09 ", ""]}', ["RIX_A09"]),  # bosluk/bos eleman temizligi
        ('{"eslesen_vaat_kodlari":[]}', []),
        ("{}", []),
        ("bu json degil", []),
        ("", []),
        (None, []),
        ('{"hata":"timed out"}', []),
    ],
)
def test_ham_kodlari_oku(ham, beklenen):
    assert soft.ham_kodlari_oku(ham) == beklenen


def test_json_gecerli_mi():
    assert json_gecerli_mi('{"eslesen_vaat_kodlari":[]}')
    assert not json_gecerli_mi("{}")
    assert not json_gecerli_mi("gecersiz")


# ----------------------------------------------------------------------------- 03: whitelist + GEN/DETAY
GECERLI = {"RIX_GEN_YEMEK", "RIX_A09", "RIX_A10", "RIX_GEN_HAVUZ", "RIX_A21"}
UST = {"RIX_A09": "RIX_GEN_YEMEK", "RIX_A10": "RIX_GEN_YEMEK", "RIX_A21": "RIX_GEN_HAVUZ", "RIX_GEN_YEMEK": "", "RIX_GEN_HAVUZ": ""}


def test_katalog_disi_kodlar_silinir_ve_raporlanir():
    kodlar, gecersiz = soft.soft_dogrula(["GEN_YEMEK", "RIX_A09", "CLB_A14"], GECERLI, UST)
    assert kodlar == ["RIX_A09"]
    assert gecersiz == ["GEN_YEMEK", "CLB_A14"]  # otel oneki eksik + baska otelin kodu


def test_detay_secilince_ust_gen_kodu_atilir():
    kodlar, gecersiz = soft.soft_dogrula(["RIX_GEN_YEMEK", "RIX_A09"], GECERLI, UST)
    assert kodlar == ["RIX_A09"] and gecersiz == []


def test_farkli_ailedeki_gen_korunur_diger_atilir_max_iki_kod():
    kodlar, gecersiz = soft.soft_dogrula(["RIX_GEN_HAVUZ", "Diger", "RIX_A09", "RIX_A10"], GECERLI, UST)
    assert kodlar == ["RIX_GEN_HAVUZ", "RIX_A09"]  # ilk 2 kod tutulur
    assert gecersiz == []  # "Diger" halusinasyon sayilmaz


def test_tekrar_eden_gecerli_kod_halusinasyon_sayilmaz():
    ham = ["RIX_A09", "RIX_A09", "RIX_GEN_HAVUZ"]
    # Bilinen batch davranisi: 03 tekrar eden gecerli kodu 'katalog disi' olarak raporluyor.
    assert soft.soft_dogrula(ham, GECERLI, UST)[1] == ["RIX_A09"]
    # Servis katmani once tekillestirir; tekrar halusinasyon sayilmaz.
    assert kodlari_dogrula(ham, GECERLI, UST) == (["RIX_A09", "RIX_GEN_HAVUZ"], [])


# ----------------------------------------------------------------------------- servis yardimcilari
def test_turkce_kucuk_harf():
    assert turkce_kucuk_harf("İyi IŞIK Çok") == "iyi ışık çok"
    assert "̇" not in turkce_kucuk_harf("İSTANBUL")  # str.lower() birlestirici nokta uretir


# ----------------------------------------------------------------------------- VRAM / CPU fallback
class _SahteOOM(Exception):
    pass


def _sahte_torch(bos_mb: float):
    cuda = type("cuda", (), {
        "OutOfMemoryError": _SahteOOM,
        "is_available": staticmethod(lambda: True),
        "mem_get_info": staticmethod(lambda: (bos_mb * 1024 * 1024, 8 * 1024**3)),
        "empty_cache": staticmethod(lambda: None),
    })
    return type("torch", (), {"cuda": cuda})


def _cudada_duygu_modeli(bos_mb: float, oom_sayisi: int = 0):
    from app.config import Settings
    from app.pipeline_service import DuyguModeli

    m = DuyguModeli(Settings())
    m.hazir, m.cihaz, m._torch = True, "cuda", _sahte_torch(bos_mb)
    m._cihaza_tasi = lambda cihaz: setattr(m, "cihaz", cihaz)
    kalan = {"oom": oom_sayisi}

    def calistir(metinler):
        if m.cihaz == "cuda" and kalan["oom"] > 0:
            kalan["oom"] -= 1
            raise _SahteOOM("CUDA out of memory")
        return [("Pozitif", 0.9)] * len(metinler)

    m._calistir = calistir
    return m


def test_cuda_oom_olursa_cpuya_gecip_istegi_tamamlar():
    m = _cudada_duygu_modeli(bos_mb=6000, oom_sayisi=1)
    assert m.tahmin(["a", "b"]) == [("Pozitif", 0.9)] * 2
    assert m.cihaz == "cpu" and "OOM" in m.cpu_gecis_nedeni


def test_bos_vram_esigin_altindaysa_once_cpuya_gecer():
    m = _cudada_duygu_modeli(bos_mb=300)  # Ollama VRAM'i doldurmus senaryosu
    m.tahmin(["a"])
    assert m.cihaz == "cpu" and "VRAM" in m.cpu_gecis_nedeni


def test_vram_yeterliyse_cudada_kalir():
    m = _cudada_duygu_modeli(bos_mb=6000)
    m.tahmin(["a"])
    assert m.cihaz == "cuda" and m.cpu_gecis_nedeni is None


# ----------------------------------------------------------------------------- API (mock'lu)
def _katalog() -> VaatKatalogu:
    satirlar = [
        ("Rixos Test", "RIX", "RIX_GEN_YEMEK", "", "yemek_restoran", "GEN", "Genel yemek deneyimi"),
        ("Rixos Test", "RIX", "RIX_A09", "RIX_GEN_YEMEK", "yemek_restoran", "DETAY", "Turquoise ana restoran"),
        ("Rixos Test", "RIX", "RIX_GEN_HAVUZ", "", "havuz", "GEN", "Genel havuz deneyimi"),
        ("Club Test", "CLB", "CLB_GEN_SPA", "", "spa_wellness", "GEN", "Genel spa deneyimi"),
    ]
    return VaatKatalogu(pd.DataFrame(satirlar, columns=VaatKatalogu.GEREKLI))


class SahteOllama:
    def __init__(self, cevaplar=None, hata=None):
        self.cevaplar, self.hata = cevaplar or {}, hata

    def saglik(self):
        return {"ulasilabilir": self.hata is None, "model": "sahte", "model_mevcut": True, "hata": None}

    def eslestir(self, katalog_metni, parca):
        if self.hata:
            raise self.hata
        for anahtar, kodlar in self.cevaplar.items():
            if anahtar in parca.lower():
                return json.dumps({"eslesen_vaat_kodlari": kodlar}), 0.01
        return '{"eslesen_vaat_kodlari":[]}', 0.01


class SahteDuygu:
    hazir, hata, cihaz = True, None, "cpu"

    def tahmin(self, metinler):
        return [("Negatif", 0.97) if "kalabalik" in m else ("Pozitif", 0.91) for m in metinler]

    def durum(self):
        return {"yuklu": True, "cihaz": "cpu"}


@pytest.fixture
def client_olustur(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main
    from app.config import Settings

    # Duygu girdisi hazirlama 04 scriptini (torch) yukler; testte saf fonksiyonla degistir.
    monkeypatch.setattr("app.pipeline_service.duygu_girdisi_hazirla", lambda s: turkce_kucuk_harf(s))
    karar = {"Pozitif": "UYUMLU", "Negatif": "UYUMSUZ"}
    monkeypatch.setattr(
        "app.pipeline_service.legacy.duygu_karar",
        lambda: type("M", (), {"karar_uret": staticmethod(lambda k, d: karar.get(d, "BELIRSIZ"))}),
    )

    def _olustur(ollama):
        main.app.state.service = PipelineService(
            settings=Settings(), katalog=_katalog(), ollama=ollama, duygu=SahteDuygu()
        )
        return TestClient(main.app)

    yield _olustur
    main.app.state.service = None


def test_api_hotels_ve_analyze_uctan_uca(client_olustur):
    ollama = SahteOllama({"yemek": ["RIX_GEN_YEMEK", "RIX_A09"], "havuz": ["RIX_GEN_HAVUZ", "UYDURMA_KOD"]})
    with client_olustur(ollama) as c:
        oteller = c.get("/api/hotels").json()
        assert oteller["otel_sayisi"] == 2
        rix = next(o for o in oteller["oteller"] if o["hotel_id"] == "RIX")
        assert (rix["vaat_sayisi"], rix["detay_vaat_sayisi"], rix["gen_vaat_sayisi"]) == (3, 1, 2)

        r = c.post("/api/analyze", json={"hotel_id": "rix", "review_text": "Turquoise yemekleri harikaydi ama havuz kalabalikti. Tesekkurler herkese."})
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["parca_sayisi"] == 3 and d["eslesen_parca_sayisi"] == 2
        s1, s2, s3 = d["segmentler"]
        assert [v["vaat_id"] for v in s1["eslesen_vaatler"]] == ["RIX_A09"] and s1["karar"] == "UYUMLU"
        assert s2["katalog_disi_kodlar"] == ["UYDURMA_KOD"] and s2["karar"] == "UYUMSUZ"
        assert s3["karar"] == "ESLESME_YOK"
        assert d["halusinasyon_kod_sayisi"] == 1
        assert d["karar_ozeti"]["UYUMLU"] == 1 and d["karar_ozeti"]["UYUMSUZ"] == 1
        assert d["sure_sn"]["toplam"] >= 0


def test_api_hata_kodlari(client_olustur):
    with client_olustur(SahteOllama(hata=OllamaUnavailable("Ollama kapali"))) as c:
        r = c.post("/api/analyze", json={"hotel_id": "RIX", "review_text": "Yemekler guzeldi."})
        assert r.status_code == 503 and r.json()["hata"]["kod"] == "OLLAMA_ULASILAMIYOR"

        r = c.post("/api/analyze", json={"hotel_id": "YOK", "review_text": "Yemekler guzeldi."})
        assert r.status_code == 404 and r.json()["hata"]["kod"] == "OTEL_BULUNAMADI"

        r = c.post("/api/analyze", json={"hotel_id": "RIX", "review_text": "   "})
        assert r.status_code == 422 and r.json()["hata"]["kod"] == "GECERSIZ_ISTEK"
