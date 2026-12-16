"""Demo modu için kayıtlı cevapları gerçek sistemden üretir.

Ollama (qwen2.5:7b-instruct) ve eğitilmiş BERTurk modeli hazırken çalıştırılır.
Katalogdaki her otel için `app/static/ornekler.json` içindeki örnek yorumlar normal
modda analiz edilir; parça başına ham LLM cevabı ve duygu tahmini
`app/demo_kayitlari.json` dosyasına yazılır.

    python scripts/demo_kayitlari_olustur.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

PROJE_KLASORU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJE_KLASORU))

from app.config import get_settings  # noqa: E402
from app.demo import KAYIT_DOSYASI, ornekleri_oku  # noqa: E402
from app.main import servis_olustur  # noqa: E402
from app.pipeline_service import duygu_girdisi_hazirla  # noqa: E402


def main() -> None:
    settings = get_settings()
    if settings.demo:
        raise SystemExit("HATA: Kayıtlar gerçek modellerden üretilir; OTEL_DEMO ayarını kapatın.")
    servis = servis_olustur(settings)
    if not servis.duygu.hazir:
        raise SystemExit(f"HATA: BERTurk modeli yüklenemedi: {servis.duygu.hata}")
    saglik = servis.ollama.saglik()
    if not (saglik["ulasilabilir"] and saglik["model_mevcut"]):
        raise SystemExit(f"HATA: Ollama hazır değil: {saglik}")

    llm: dict[str, dict[str, str]] = {}
    duygu: dict[str, dict[str, object]] = {}
    for otel in servis.katalog.oteller():
        kod = otel["hotel_id"]
        llm[kod] = {}
        for ornek in ornekleri_oku():
            sonuc = servis.analiz_et(kod, ornek["metin"])
            for s in sonuc["segmentler"]:
                llm[kod][s["parca_metni"]] = s["llm_ham_cevap"]
                if s["duygu"] is not None:
                    duygu[duygu_girdisi_hazirla(s["parca_metni"])] = {"duygu": s["duygu"], "guven": s["duygu_guven"]}
            print(f"{kod} | {ornek['ad']}: {sonuc['karar_ozeti']}")

    kayit = {
        "olusturma": {
            "tarih": date.today().isoformat(),
            "llm": settings.ollama_model,
            "duygu_modeli": settings.model_dir.name,
        },
        "llm": llm,
        "duygu": duygu,
    }
    KAYIT_DOSYASI.write_text(json.dumps(kayit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Kaydedildi: {KAYIT_DOSYASI.relative_to(PROJE_KLASORU)} ({sum(len(v) for v in llm.values())} LLM, {len(duygu)} duygu kaydı)")


if __name__ == "__main__":
    main()
