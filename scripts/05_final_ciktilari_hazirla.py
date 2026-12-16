from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CALISMA_DIR = PROJECT_ROOT / "outputs" / "calisma"
FINAL_DIR = PROJECT_ROOT / "outputs" / "final"

SEGMENTS_FILE = CALISMA_DIR / "01_yorum_parcalari.csv"
SOFT_MATCH_FILE = CALISMA_DIR / "03_soft_dogrulanmis_eslesme.csv"
SENTIMENT_FILE = CALISMA_DIR / "04_duygu_karar.csv"

PILOT_HOTELS = [
    "Rixos Premium Belek - The Land of Legends Access",
    "Lujo Hotel Bodrum",
    "Sealife Family Resort",
    "Club Med Palmiye",
    "Seaden Quality Resort & Spa",
]


def find_catalog_file() -> Path:
    """Final vaat katalogunu bulur."""
    candidates = [
        PROJECT_ROOT / "data" / "girdi" / "aktif_somut_vaatler_final.xlsx",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise SystemExit("HATA: Final vaat katalogu bulunamadi.")


def read_required_files() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pipeline'in ana girdilerini okur."""
    missing = [p for p in [SEGMENTS_FILE, SOFT_MATCH_FILE, SENTIMENT_FILE] if not p.exists()]
    if missing:
        raise SystemExit("HATA: Eksik dosya var:\n" + "\n".join(str(p) for p in missing))

    segments = pd.read_csv(SEGMENTS_FILE, encoding="utf-8-sig")
    matches = pd.read_csv(SOFT_MATCH_FILE, encoding="utf-8-sig")
    sentiment = pd.read_csv(SENTIMENT_FILE, encoding="utf-8-sig")
    catalog = pd.read_excel(find_catalog_file(), sheet_name="01_KATALOG_TEMIZ")
    return segments, matches, sentiment, catalog


def normalize_key_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Birlesme icin id kolonlarini sabit tipe cevirir."""
    out = df.copy()
    out["global_yorum_id"] = out["global_yorum_id"].astype(int)
    out["parca_id"] = out["parca_id"].astype(int)
    out["otel_adi"] = out["otel_adi"].astype(str)
    return out


def explode_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Virgulle tutulan vaat kodlarini uzun formata cevirir."""
    rows: list[dict[str, object]] = []
    for row in df.to_dict("records"):
        codes_text = "" if pd.isna(row.get("eslesen_vaat_kodlari")) else str(row.get("eslesen_vaat_kodlari"))
        codes = [code.strip() for code in codes_text.split(",") if code.strip()]
        for code in codes:
            new_row = dict(row)
            new_row["vaat_id"] = code
            rows.append(new_row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def build_clean_outputs() -> dict[str, pd.DataFrame]:
    segments, matches, sentiment, catalog = read_required_files()
    segments = normalize_key_columns(segments)
    matches = normalize_key_columns(matches)
    sentiment = normalize_key_columns(sentiment)

    catalog_cols = [
        "otel_adi",
        "vaat_id",
        "ust_vaat_id",
        "kategori",
        "seviye",
        "llm_girdisi",
        "kanit_metni",
        "final_hesaba_katilim",
    ]
    catalog = catalog[catalog_cols].copy()
    for col in catalog_cols:
        catalog[col] = catalog[col].fillna("").astype(str).str.strip()

    parca_bazli = sentiment.merge(
        segments[["global_yorum_id", "otel_adi", "parca_id", "yorum_metni"]],
        on=["global_yorum_id", "otel_adi", "parca_id"],
        how="left",
    )
    parca_bazli = parca_bazli[
        [
            "otel_adi",
            "global_yorum_id",
            "parca_id",
            "yorum_metni",
            "parca_metni",
            "eslesen_vaat_kodlari",
            "eslesen_vaat_metinleri",
            "duygu",
            "duygu_guven",
            "karar",
        ]
    ].copy()

    eslesme_sade = explode_codes(parca_bazli)
    eslesme_sade = eslesme_sade.merge(
        catalog,
        on=["otel_adi", "vaat_id"],
        how="left",
    )
    eslesme_sade = eslesme_sade.rename(columns={"llm_girdisi": "vaat_metni"})
    eslesme_sade = eslesme_sade[
        [
            "otel_adi",
            "global_yorum_id",
            "parca_id",
            "yorum_metni",
            "parca_metni",
            "vaat_id",
            "vaat_metni",
            "kategori",
            "seviye",
            "final_hesaba_katilim",
            "duygu",
            "duygu_guven",
            "karar",
        ]
    ].copy()

    otel_yorum_sayisi = (
        segments[["otel_adi", "global_yorum_id"]]
        .drop_duplicates()
        .groupby("otel_adi")
        .size()
        .rename("ham_yorum_sayisi")
    )
    otel_parca_sayisi = segments.groupby("otel_adi").size().rename("parca_sayisi")
    otel_eslesen_parca_sayisi = (
        parca_bazli[["otel_adi", "global_yorum_id", "parca_id"]]
        .drop_duplicates()
        .groupby("otel_adi")
        .size()
        .rename("eslesen_parca_sayisi")
    )
    otel_eslesme_sayisi = eslesme_sade.groupby("otel_adi").size().rename("vaat_eslesme_satiri")
    otel_vaat_sayisi = catalog.groupby("otel_adi")["vaat_id"].nunique().rename("katalog_vaat_sayisi")
    otel_eslesen_vaat = eslesme_sade.groupby("otel_adi")["vaat_id"].nunique().rename("eslesen_farkli_vaat_sayisi")
    karar_pivot = (
        eslesme_sade.pivot_table(index="otel_adi", columns="karar", values="vaat_id", aggfunc="count", fill_value=0)
        .rename_axis(columns=None)
    )

    otel_ozet = pd.concat(
        [
            otel_yorum_sayisi,
            otel_parca_sayisi,
            otel_eslesen_parca_sayisi,
            otel_eslesme_sayisi,
            otel_vaat_sayisi,
            otel_eslesen_vaat,
            karar_pivot,
        ],
        axis=1,
    ).fillna(0)
    otel_ozet = otel_ozet.reset_index()
    for col in otel_ozet.columns:
        if col != "otel_adi":
            otel_ozet[col] = otel_ozet[col].astype(int)

    vaat_ozet = (
        eslesme_sade.pivot_table(
            index=["otel_adi", "vaat_id", "vaat_metni", "kategori", "seviye", "final_hesaba_katilim"],
            columns="karar",
            values="parca_metni",
            aggfunc="count",
            fill_value=0,
        )
        .rename_axis(columns=None)
        .reset_index()
    )
    for col in ["UYUMLU", "UYUMSUZ", "BELIRSIZ"]:
        if col not in vaat_ozet.columns:
            vaat_ozet[col] = 0
    vaat_ozet["toplam_eslesme"] = vaat_ozet[["UYUMLU", "UYUMSUZ", "BELIRSIZ"]].sum(axis=1)
    vaat_ozet = vaat_ozet.sort_values(["otel_adi", "vaat_id"]).reset_index(drop=True)

    kategori_ozet = build_category_summary(eslesme_sade)
    manuel = make_manual_sample(eslesme_sade)

    return {
        "01_eslesmeler_sade": eslesme_sade,
        "02_parca_bazli_sonuc": parca_bazli,
        "03_otel_ozet": otel_ozet,
        "04_vaat_ozet": vaat_ozet,
        "05_manuel_kontrol_orneklem_soft_150": manuel,
        "07_kategori_ozet": kategori_ozet,
    }


def build_category_summary(eslesme_sade: pd.DataFrame) -> pd.DataFrame:
    """Kategori bazli iki ozet uretir: GEN dahil ve sadece final/ozel."""
    frames = [
        category_summary_one_mode(eslesme_sade, "genel_kategori", include_gen=True),
        category_summary_one_mode(eslesme_sade, "ozel_final_vaat", include_gen=False),
    ]
    return pd.concat(frames, ignore_index=True).sort_values(["ozet_turu", "otel_adi", "kategori"]).reset_index(drop=True)


def category_summary_one_mode(eslesme_sade: pd.DataFrame, mode: str, include_gen: bool) -> pd.DataFrame:
    """Tek bir kategori ozet modunu hesaplar."""
    df = eslesme_sade.copy()
    if not include_gen:
        df = df[df["final_hesaba_katilim"].astype(str).str.casefold().str.strip().eq("evet")].copy()
    if df.empty:
        return pd.DataFrame(
            columns=[
                "ozet_turu",
                "otel_adi",
                "kategori",
                "aktif_vaat_sayisi",
                "eslesen_farkli_vaat_sayisi",
                "UYUMLU",
                "UYUMSUZ",
                "BELIRSIZ",
                "toplam_eslesme",
                "uyum_orani_yuzde",
            ]
        )

    count_table = (
        df.pivot_table(index=["otel_adi", "kategori"], columns="karar", values="vaat_id", aggfunc="count", fill_value=0)
        .rename_axis(columns=None)
        .reset_index()
    )
    for col in ["UYUMLU", "UYUMSUZ", "BELIRSIZ"]:
        if col not in count_table.columns:
            count_table[col] = 0

    promise_counts = (
        df.groupby(["otel_adi", "kategori"])["vaat_id"]
        .nunique()
        .rename("eslesen_farkli_vaat_sayisi")
        .reset_index()
    )
    active_counts = (
        df[["otel_adi", "kategori", "vaat_id"]]
        .drop_duplicates()
        .groupby(["otel_adi", "kategori"])
        .size()
        .rename("aktif_vaat_sayisi")
        .reset_index()
    )

    out = count_table.merge(promise_counts, on=["otel_adi", "kategori"], how="left")
    out = out.merge(active_counts, on=["otel_adi", "kategori"], how="left")
    out["toplam_eslesme"] = out[["UYUMLU", "UYUMSUZ", "BELIRSIZ"]].sum(axis=1)
    out["uyum_orani_yuzde"] = (out["UYUMLU"] / out["toplam_eslesme"].replace(0, pd.NA) * 100).fillna(0).round(1)
    out.insert(0, "ozet_turu", mode)
    out = out[
        [
            "ozet_turu",
            "otel_adi",
            "kategori",
            "aktif_vaat_sayisi",
            "eslesen_farkli_vaat_sayisi",
            "UYUMLU",
            "UYUMSUZ",
            "BELIRSIZ",
            "toplam_eslesme",
            "uyum_orani_yuzde",
        ]
    ].copy()
    return out.sort_values(["otel_adi", "kategori"]).reset_index(drop=True)


def make_manual_sample(eslesme_sade: pd.DataFrame, max_rows: int = 150) -> pd.DataFrame:
    """Otel, seviye ve karar dagilimini koruyan manuel kontrol orneklemi uretir."""
    df = eslesme_sade.copy()
    df["orneklem_grubu"] = df["otel_adi"] + " | " + df["seviye"] + " | " + df["karar"]
    sampled_parts = []
    for _, group in df.groupby("orneklem_grubu", sort=True):
        sampled_parts.append(group.sample(n=min(4, len(group)), random_state=42))
    sample = pd.concat(sampled_parts, ignore_index=True) if sampled_parts else df.head(0)
    if len(sample) < max_rows:
        remaining = df.drop(sample.index, errors="ignore")
        extra = remaining.sample(n=min(max_rows - len(sample), len(remaining)), random_state=7)
        sample = pd.concat([sample, extra], ignore_index=True)
    if len(sample) > max_rows:
        sample = sample.sample(n=max_rows, random_state=11).reset_index(drop=True)

    sample = sample[
        [
            "otel_adi",
            "global_yorum_id",
            "parca_id",
            "yorum_metni",
            "parca_metni",
            "vaat_id",
            "vaat_metni",
            "kategori",
            "seviye",
            "duygu",
            "karar",
        ]
    ].copy()
    sample["manuel_eslesme_dogru_mu"] = ""
    sample["manuel_duygu_dogru_mu"] = ""
    sample["manuel_not"] = ""
    return sample.sort_values(["otel_adi", "global_yorum_id", "parca_id", "vaat_id"]).reset_index(drop=True)


def save_outputs(outputs: dict[str, pd.DataFrame]) -> None:
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in outputs.items():
        csv_path = FINAL_DIR / f"{name}.csv"
        xlsx_path = FINAL_DIR / f"{name}.xlsx"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        df.to_excel(xlsx_path, index=False)

    summary_path = FINAL_DIR / "00_final_akisi_oku.txt"
    summary_path.write_text(
        "\n".join(
            [
                "FINAL CIKTI AKISI",
                "",
                "Ana karar: Soft validation + BERTurk duygu analizi kullanildi.",
                "LLM tekrar calistirilmadi; mevcut ham LLM cevaplari minimal katalog temizliginden gecirildi.",
                "",
                "01_eslesmeler_sade: Her satir bir yorum parcasi - vaat eslesmesidir.",
                "02_parca_bazli_sonuc: Her satir bir yorum parcasidir; coklu vaatler ayni satirda tutulur.",
                "03_otel_ozet: Otel bazli sayisal ozet.",
                "04_vaat_ozet: Vaat bazli uyum/uyumsuzluk/belirsiz sayilari.",
                "05_manuel_kontrol_orneklem_soft_150: Manuel kontrol icin secilen orneklem.",
                "",
                "Kritik not: Bu sistem kusursuz otomatik karar sistemi degildir; LLM destekli aday eslestirme ve BERTurk duygu analizi prototipidir.",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    outputs = build_clean_outputs()
    save_outputs(outputs)

    print("Final ciktilar hazirlandi.")
    print(f"Klasor: {FINAL_DIR}")
    for name, df in outputs.items():
        print(f"{name}: {len(df)} satir")


if __name__ == "__main__":
    main()
