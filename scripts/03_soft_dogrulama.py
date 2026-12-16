from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


PROJE_KLASORU = Path(__file__).resolve().parents[1]
GIRDI_LLM = PROJE_KLASORU / "outputs" / "calisma" / "02_llm_ham_eslesme.csv"
GIRDI_KATALOG = PROJE_KLASORU / "data" / "girdi" / "aktif_somut_vaatler_final.xlsx"
CIKTI_KLASORU = PROJE_KLASORU / "outputs" / "calisma"


def katalog_oku(path: Path) -> pd.DataFrame:
    katalog = pd.read_excel(path, sheet_name="01_KATALOG_TEMIZ")
    gerekli = ["otel_adi", "vaat_id", "ust_vaat_id", "llm_girdisi"]
    katalog = katalog[gerekli].fillna("").astype(str)
    return katalog[katalog["vaat_id"].str.strip().ne("")]


def ham_kodlari_oku(ham_cevap: object) -> list[str]:
    try:
        veri = json.loads(str(ham_cevap or "").strip())
    except json.JSONDecodeError:
        return []
    if isinstance(veri, dict):
        kodlar = veri.get("eslesen_vaat_kodlari", [])
        if isinstance(kodlar, str):
            return [kodlar.strip()] if kodlar.strip() else []
        if isinstance(kodlar, list):
            return [str(kod).strip() for kod in kodlar if str(kod).strip()]
    return []


def soft_dogrula(kodlar: list[str], gecerli_kodlar: set[str], ust_kod: dict[str, str]) -> tuple[list[str], list[str]]:
    """Sadece katalog disi kodu siler ve GEN/DETAY cakismasini temizler."""
    gecersiz = []
    temiz = []
    for kod in kodlar:
        if kod in gecerli_kodlar and kod not in temiz:
            temiz.append(kod)
        elif kod and kod != "Diger":
            gecersiz.append(kod)

    detay_ustleri = {ust_kod.get(kod, "") for kod in temiz if ust_kod.get(kod, "")}
    sonuc = []
    for kod in temiz:
        if kod in detay_ustleri:
            continue
        if kod not in sonuc:
            sonuc.append(kod)
    return sonuc[:2], gecersiz


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM ham cevaplarini minimal katalog dogrulamasindan gecirir.")
    parser.add_argument("--input", type=Path, default=GIRDI_LLM)
    parser.add_argument("--catalog", type=Path, default=GIRDI_KATALOG)
    args = parser.parse_args()

    llm = pd.read_csv(args.input, encoding="utf-8-sig")
    katalog = katalog_oku(args.catalog)
    gecerli_kodlar = set(katalog["vaat_id"])
    ust_kod = dict(zip(katalog["vaat_id"], katalog["ust_vaat_id"]))
    metin = dict(zip(katalog["vaat_id"], katalog["llm_girdisi"]))

    satirlar = []
    for row in llm.to_dict("records"):
        ham_kodlar = ham_kodlari_oku(row.get("ham_cevap", ""))
        kodlar, gecersiz = soft_dogrula(ham_kodlar, gecerli_kodlar, ust_kod)
        yeni = dict(row)
        yeni["eslesen_vaat_kodlari"] = ", ".join(kodlar)
        yeni["eslesen_vaat_metinleri"] = " | ".join(f"{kod}: {metin.get(kod, '')}" for kod in kodlar)
        yeni["katalog_disi_kodlar"] = ", ".join(gecersiz)
        satirlar.append(yeni)

    cikti = pd.DataFrame(satirlar)
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)
    cikti.to_csv(CIKTI_KLASORU / "03_soft_dogrulanmis_eslesme.csv", index=False, encoding="utf-8-sig")
    cikti.to_excel(CIKTI_KLASORU / "03_soft_dogrulanmis_eslesme.xlsx", index=False)
    print(f"Soft dogrulama tamamlandi. Satir: {len(cikti)}")


if __name__ == "__main__":
    main()
