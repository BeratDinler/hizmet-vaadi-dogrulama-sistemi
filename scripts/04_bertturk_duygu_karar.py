from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJE_KLASORU = Path(__file__).resolve().parents[1]
GIRDI_DOSYASI = PROJE_KLASORU / "outputs" / "calisma" / "03_soft_dogrulanmis_eslesme.csv"
MODEL_KLASORU = PROJE_KLASORU / "outputs" / "models" / "bertturk_duygu_clean_like_dataset" / "final_model"
CIKTI_KLASORU = PROJE_KLASORU / "outputs" / "calisma"

TURKCE_STOPWORDS = {
    "bir", "ve", "bu", "cok", "ama", "daha", "da", "de", "ile", "icin",
    "gibi", "su", "o", "ki", "mi", "ben", "sen", "biz", "siz", "onlar",
    "sey", "her", "hic", "ne", "var", "yok", "bile", "ise", "ya", "en",
    "veya", "olan", "oldu", "olsun", "diye", "cunku",
}


def duygu_temizligi(metin: object) -> str:
    """BERTurk egitim verisindeki temiz yorum formatina benzetir."""
    deger = str(metin or "").lower()
    deger = re.sub(r"[^\w\sçğıöşü]", " ", deger, flags=re.UNICODE)
    deger = re.sub(r"\d+", " ", deger)
    deger = re.sub(r"\s+", " ", deger).strip()
    kelimeler = [kelime for kelime in deger.split() if kelime not in TURKCE_STOPWORDS]
    return " ".join(kelimeler)


def karar_uret(kodlar: str, duygu: str) -> str:
    if not str(kodlar or "").strip():
        return "ESLESME_YOK"
    if duygu == "Pozitif":
        return "UYUMLU"
    if duygu == "Negatif":
        return "UYUMSUZ"
    return "BELIRSIZ"


def duygu_tahmin_et(metinler: list[str], batch_size: int) -> tuple[list[str], list[float]]:
    if not MODEL_KLASORU.exists():
        raise SystemExit(
            "HATA: BERTurk model klasoru yok. Model agirliklari depoda bulunmuyor; "
            "README'deki 'BERTurk modeli' bolumune bakin."
        )

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Kullanilan cihaz: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_KLASORU)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_KLASORU)
    model.to(cihaz)
    model.eval()

    id_to_label = {int(k): v for k, v in model.config.id2label.items()}
    etiketler: list[str] = []
    guvenler: list[float] = []

    for basla in range(0, len(metinler), batch_size):
        batch = metinler[basla : basla + batch_size]
        enc = tokenizer(batch, truncation=True, padding=True, max_length=128, return_tensors="pt")
        enc = {k: v.to(cihaz) for k, v in enc.items()}
        with torch.no_grad():
            olasilik = torch.softmax(model(**enc).logits, dim=1)
        tahmin_id = torch.argmax(olasilik, dim=1).cpu().tolist()
        tahmin_guven = torch.max(olasilik, dim=1).values.cpu().tolist()
        etiketler.extend(id_to_label[int(i)] for i in tahmin_id)
        guvenler.extend(float(g) for g in tahmin_guven)
    return etiketler, guvenler


def main() -> None:
    parser = argparse.ArgumentParser(description="Eslesen yorum parcalarina BERTurk duygu analizi ekler.")
    parser.add_argument("--input", type=Path, default=GIRDI_DOSYASI)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    veri = pd.read_csv(args.input, encoding="utf-8-sig")
    veri = veri[veri["eslesen_vaat_kodlari"].fillna("").astype(str).str.strip().ne("")].copy()
    veri["duygu_model_girdisi"] = veri["parca_metni"].map(duygu_temizligi)

    duygu, guven = duygu_tahmin_et(veri["duygu_model_girdisi"].tolist(), args.batch_size)
    veri["duygu"] = duygu
    veri["duygu_guven"] = [round(g, 4) for g in guven]
    veri["karar"] = [karar_uret(kod, duygu) for kod, duygu in zip(veri["eslesen_vaat_kodlari"], veri["duygu"])]

    kolonlar = [
        "global_yorum_id", "otel_adi", "parca_id", "parca_metni",
        "eslesen_vaat_kodlari", "eslesen_vaat_metinleri", "duygu", "duygu_guven", "karar",
    ]
    cikti = veri[[kolon for kolon in kolonlar if kolon in veri.columns]].copy()
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)
    cikti.to_csv(CIKTI_KLASORU / "04_duygu_karar.csv", index=False, encoding="utf-8-sig")
    cikti.to_excel(CIKTI_KLASORU / "04_duygu_karar.xlsx", index=False)
    print("BERTurk duygu analizi tamamlandi.")
    print(cikti["karar"].value_counts().to_string())


if __name__ == "__main__":
    main()
