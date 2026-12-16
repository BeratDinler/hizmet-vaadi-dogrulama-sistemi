from __future__ import annotations

import argparse
import html
import re
import unicodedata
from pathlib import Path

import pandas as pd


PROJE_KLASORU = Path(__file__).resolve().parents[1]
GIRDI_DOSYASI = PROJE_KLASORU / "data" / "girdi" / "aktif_oteller_yorumlar.csv"
CIKTI_KLASORU = PROJE_KLASORU / "outputs" / "calisma"

PILOT_OTELLER = [
    "Rixos Premium Belek - The Land of Legends Access",
    "Lujo Hotel Bodrum",
    "Sealife Family Resort",
    "Club Med Palmiye",
    "Seaden Quality Resort & Spa",
]

BAGLAC_BOLME = ["ama", "fakat", "ancak", "lakin", "yalniz"]
KONU_BASLANGICLARI = [
    "yemek",
    "kahvalti",
    "restoran",
    "bar",
    "oda",
    "temizlik",
    "personel",
    "deniz",
    "plaj",
    "havuz",
    "spa",
    "hamam",
    "masaj",
    "cocuk",
    "kids",
    "animasyon",
    "eglence",
    "aktivite",
    "spor",
    "transfer",
    "konum",
]


def emoji_mi(karakter: str) -> bool:
    kod = ord(karakter)
    if 0x1F300 <= kod <= 0x1FAFF:
        return True
    if 0x2600 <= kod <= 0x27BF:
        return True
    return unicodedata.category(karakter) in {"So", "Sk", "Cs", "Co", "Cn"}


def yuzeysel_temizle(metin: object) -> str:
    """Parcalama oncesi metni bozmadan yuzeysel temizlik yapar."""
    deger = "" if metin is None else str(metin)
    deger = html.unescape(deger)
    deger = re.sub(r"<[^>]+>", " ", deger)
    deger = re.sub(r"https?://\S+|www\.\S+", " ", deger, flags=re.IGNORECASE)
    deger = deger.replace("\r", " ").replace("\n", " ").replace("\xa0", " ")
    deger = "".join(ch for ch in deger if not emoji_mi(ch))
    deger = re.sub(r"([.!?]){2,}", r"\1", deger)
    deger = re.sub(r"([,;:]){2,}", r"\1", deger)
    deger = re.sub(r"\s*([,;:])\s*", r"\1 ", deger)
    deger = re.sub(r"\s*([.!?])\s*", r"\1 ", deger)
    return re.sub(r"\s+", " ", deger).strip()


def cumlelere_bol(metin: str) -> list[str]:
    """Nokta, soru ve unlem isaretlerine gore ilk bolmeyi yapar."""
    parcalar = re.split(r"(?<=[.!?])\s+", metin)
    return [p.strip() for p in parcalar if p.strip()]


def zit_baglactan_bol(cumle: str) -> list[str]:
    """Ama/fakat gibi baglaclar duygu yonunu degistirebildigi icin ayri parca yapilir."""
    parcalar = [cumle.strip()]
    for baglac in BAGLAC_BOLME:
        yeni: list[str] = []
        kalip = re.compile(rf"\s+\b({baglac})\b\s+", flags=re.IGNORECASE)
        for parca in parcalar:
            bolunen = kalip.split(parca)
            if len(bolunen) == 1:
                yeni.append(parca)
                continue
            if bolunen[0].strip():
                yeni.append(bolunen[0].strip())
            for i in range(1, len(bolunen), 2):
                kalan = bolunen[i + 1].strip() if i + 1 < len(bolunen) else ""
                yeni.append(f"{bolunen[i].strip()} {kalan}".strip())
        parcalar = yeni
    return parcalar


def uzun_parcayi_konudan_bol(parca: str, max_uzunluk: int = 260) -> list[str]:
    """Cok uzun parcalarda konu baslangiclarini yakalayarak daha okunur parcalar uretir."""
    if len(parca) <= max_uzunluk:
        return [parca]
    kalip = "|".join(re.escape(konu) for konu in KONU_BASLANGICLARI)
    adaylar = re.split(rf"(?i)(?:,\s+|\s+)(?=({kalip})\b)", parca)
    adaylar = [a.strip(" ,") for a in adaylar if a and a.strip(" ,")]
    return adaylar if len(adaylar) > 1 else [parca]


def gecerli_parca_mi(parca: str) -> bool:
    """Bos, sadece noktalama veya cok kisa parcalar analize alinmaz."""
    deger = parca.strip(" .,!?:;\"'")
    if len(deger) < 5:
        return False
    return bool(re.search(r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]", deger))


def yorumu_parcala(metin: object) -> list[str]:
    temiz = yuzeysel_temizle(metin)
    sonuc: list[str] = []
    for cumle in cumlelere_bol(temiz):
        for parca in zit_baglactan_bol(cumle):
            for alt in uzun_parcayi_konudan_bol(parca):
                alt = re.sub(r"\s+", " ", alt).strip()
                if gecerli_parca_mi(alt):
                    sonuc.append(alt)
    return sonuc


def main() -> None:
    parser = argparse.ArgumentParser(description="Otel yorumlarini kontrollu parcalara ayirir.")
    parser.add_argument("--input", type=Path, default=GIRDI_DOSYASI)
    parser.add_argument("--output-dir", type=Path, default=CIKTI_KLASORU)
    args = parser.parse_args()

    yorumlar = pd.read_csv(args.input, encoding="utf-8-sig")
    yorumlar = yorumlar[yorumlar["otel_adi"].isin(PILOT_OTELLER)].copy()
    yorumlar = yorumlar.sort_values(["otel_adi", "global_yorum_id"], kind="stable")

    satirlar = []
    for _, yorum in yorumlar.iterrows():
        for sira, parca in enumerate(yorumu_parcala(yorum["yorum_metni"]), start=1):
            satirlar.append(
                {
                    "global_yorum_id": yorum["global_yorum_id"],
                    "otel_adi": yorum["otel_adi"],
                    "parca_id": sira,
                    "parca_metni": parca,
                    "yorum_metni": yorum["yorum_metni"],
                }
            )

    cikti = pd.DataFrame(satirlar)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cikti.to_csv(args.output_dir / "01_yorum_parcalari.csv", index=False, encoding="utf-8-sig")
    cikti.to_excel(args.output_dir / "01_yorum_parcalari.xlsx", index=False)
    print(f"Yorum sayisi: {yorumlar['global_yorum_id'].nunique()}")
    print(f"Parca sayisi: {len(cikti)}")


if __name__ == "__main__":
    main()
