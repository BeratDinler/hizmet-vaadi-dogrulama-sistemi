"""Demo modu: Ollama ve BERTurk modeli kurulmadan çalışan kayıtlı cevaplar.

`OTEL_DEMO=1` ile açılır. Arayüzdeki örnek yorumlar için gerçek sistemden bir kez
alınmış LLM ve duygu cevapları (`demo_kayitlari.json`) geri oynatılır. Parçalama,
katalog doğrulaması ve karar kuralları normal moddaki kodla çalışır; yalnızca iki
model çağrısı kayıttan gelir.

Kayıtlar `scripts/demo_kayitlari_olustur.py` ile yeniden üretilebilir.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .pipeline_service import ServiceError, VaatKatalogu

KAYIT_DOSYASI = Path(__file__).resolve().parent / "demo_kayitlari.json"
ORNEK_DOSYASI = Path(__file__).resolve().parent / "static" / "ornekler.json"


class DemoKaydiYok(ServiceError):
    status_code = 422
    kod = "DEMO_KAYIT_YOK"


def kayitlari_oku(yol: Path = KAYIT_DOSYASI) -> dict[str, Any]:
    if not yol.exists():
        raise ServiceError(f"Demo kayıt dosyası bulunamadı: {yol.name}")
    return json.loads(yol.read_text(encoding="utf-8"))


def ornekleri_oku(yol: Path = ORNEK_DOSYASI) -> list[dict[str, str]]:
    return json.loads(yol.read_text(encoding="utf-8"))


def _kayit_yok_mesaji() -> str:
    return (
        "Demo modunda yalnızca arayüzdeki örnek yorumlar analiz edilebilir. "
        "Kendi yorumunuzu analiz etmek için uygulamayı Ollama ve BERTurk modeliyle normal modda çalıştırın."
    )


class DemoOllama:
    """OllamaClient yerine geçer; parça başına kayıtlı ham LLM cevabını döndürür."""

    def __init__(self, kayitlar: dict[str, Any], katalog: VaatKatalogu, model_adi: str):
        self._cevaplar: dict[str, dict[str, str]] = kayitlar.get("llm", {})
        self.model_adi = model_adi
        # Servis eslestir() cagrisina otel kodunu degil katalog metnini verir;
        # katalog metni otele ozgu oldugu icin oteli buradan bulunur.
        self._otel_by_katalog = {
            katalog.prompt_metni(katalog.otel(o["hotel_id"])): o["hotel_id"] for o in katalog.oteller()
        }

    def saglik(self) -> dict[str, Any]:
        return {"ulasilabilir": True, "model": f"{self.model_adi} (kayıtlı cevaplar)", "model_mevcut": True, "hata": None}

    def eslestir(self, katalog_metni: str, parca: str) -> tuple[str, float]:
        otel = self._otel_by_katalog.get(katalog_metni)
        ham = self._cevaplar.get(otel or "", {}).get(parca)
        if ham is None:
            raise DemoKaydiYok(_kayit_yok_mesaji())
        return ham, 0.0


class DemoDuygu:
    """DuyguModeli yerine geçer; temizlenmiş parça metni için kayıtlı duygu tahminini döndürür."""

    hazir = True
    hata = None
    cihaz = "demo"

    def __init__(self, kayitlar: dict[str, Any]):
        self._tahminler: dict[str, dict[str, Any]] = kayitlar.get("duygu", {})

    def tahmin(self, metinler: list[str]) -> list[tuple[str, float]]:
        sonuc = []
        for metin in metinler:
            kayit = self._tahminler.get(metin)
            if kayit is None:
                raise DemoKaydiYok(_kayit_yok_mesaji())
            sonuc.append((kayit["duygu"], float(kayit["guven"])))
        return sonuc

    def durum(self) -> dict[str, Any]:
        return {
            "yuklu": True,
            "cihaz": "demo",
            "istenen_cihaz": "demo",
            "cuda_kullanilabilir": False,
            "bos_vram_mb": None,
            "cpu_gecis_nedeni": None,
            "etiketler": ["Negatif", "Nötr", "Pozitif"],
            "model_dir": "kayıtlı cevaplar",
            "hata": None,
        }
