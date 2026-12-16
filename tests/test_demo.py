"""Demo modu testleri: Ollama ve BERTurk modeli olmadan kayıtlı cevaplarla çalışma."""
from __future__ import annotations

import pytest

from app import main
from app.config import get_settings
from app.demo import DemoDuygu, DemoOllama, kayitlari_oku, ornekleri_oku

GECERLI_KARARLAR = {"UYUMLU", "UYUMSUZ", "BELIRSIZ", "ESLESME_YOK"}


@pytest.fixture
def demo_servisi(monkeypatch):
    monkeypatch.setenv("OTEL_DEMO", "1")
    # Demo modunda dis servise istek atilmamali.
    monkeypatch.setattr("requests.get", lambda *a, **k: pytest.fail("demo modunda HTTP istegi atildi"))
    return main.servis_olustur(get_settings())


@pytest.fixture
def demo_client(demo_servisi):
    from fastapi.testclient import TestClient

    main.app.state.service = demo_servisi
    with TestClient(main.app) as c:
        yield c
    main.app.state.service = None


def test_demo_ayari_varsayilan_olarak_kapali(monkeypatch):
    monkeypatch.delenv("OTEL_DEMO", raising=False)
    assert get_settings().demo is False


def test_demo_modu_gercek_model_siniflarini_kullanmaz(demo_servisi):
    assert demo_servisi.demo_modu is True
    assert isinstance(demo_servisi.ollama, DemoOllama)
    assert isinstance(demo_servisi.duygu, DemoDuygu)


def test_kayitlar_tum_otel_ve_ornekleri_kapsar(demo_servisi):
    kayitlar = kayitlari_oku()
    for otel in demo_servisi.katalog.oteller():
        for ornek in ornekleri_oku():
            sonuc = demo_servisi.analiz_et(otel["hotel_id"], ornek["metin"])
            assert sonuc["demo_modu"] is True
            assert sonuc["parca_sayisi"] > 0 and sonuc["eslesen_parca_sayisi"] > 0
            for s in sonuc["segmentler"]:
                assert s["llm_ham_cevap"] == kayitlar["llm"][otel["hotel_id"]][s["parca_metni"]]
                assert s["karar"] in GECERLI_KARARLAR


def test_demo_api_health_ve_analyze(demo_client):
    saglik = demo_client.get("/api/health").json()
    assert saglik["durum"] == "ok" and saglik["demo_modu"] is True

    ornek = ornekleri_oku()[0]["metin"]
    r = demo_client.post("/api/analyze", json={"hotel_id": "RIX", "review_text": ornek})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["demo_modu"] is True
    assert sum(d["karar_ozeti"][k] for k in ("UYUMLU", "UYUMSUZ", "BELIRSIZ")) == d["vaat_eslesme_sayisi"]


def test_demo_kaydi_olmayan_yorum_anlasilir_hata_doner(demo_client):
    r = demo_client.post("/api/analyze", json={"hotel_id": "RIX", "review_text": "Bu yorum demo kayıtlarında yok."})
    assert r.status_code == 422
    assert r.json()["hata"]["kod"] == "DEMO_KAYIT_YOK"
