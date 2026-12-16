from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = PROJECT_ROOT / "outputs" / "final"
WEB_DIR = PROJECT_ROOT / "web_sunum"
DATA_FILE = WEB_DIR / "data.json"
PRESENTATION_SOURCE = FINAL_DIR / "06_sunum_ornekleri_secilecek.xlsx"


def read_csv(name: str) -> pd.DataFrame:
    path = FINAL_DIR / name
    if not path.exists():
        raise SystemExit(f"HATA: Dosya bulunamadi: {path}")
    return pd.read_csv(path, encoding="utf-8-sig").fillna("")


def compact_eslesmeler(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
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
        "duygu_guven",
        "karar",
    ]
    return df[cols].copy()


def build_presentation_candidates(eslesmeler: pd.DataFrame) -> pd.DataFrame:
    """Sunumda gostermek icin elle secilecek aday satirlari hazirlar."""
    df = compact_eslesmeler(eslesmeler).copy()
    df["duygu_guven"] = pd.to_numeric(df["duygu_guven"], errors="coerce").fillna(0)
    df["parca_uzunluk"] = df["parca_metni"].astype(str).str.len()
    df = df[
        (df["duygu_guven"] >= 0.80)
        & (df["parca_uzunluk"].between(25, 260))
        & (df["karar"].isin(["UYUMLU", "UYUMSUZ"]))
    ].copy()

    pieces = []
    for _, group in df.groupby(["otel_adi", "karar"], sort=True):
        pieces.append(group.sort_values("duygu_guven", ascending=False).head(8))
    out = pd.concat(pieces, ignore_index=True) if pieces else df.head(0)
    out = out.sort_values(["otel_adi", "karar", "global_yorum_id", "parca_id"]).reset_index(drop=True)
    out.insert(0, "sunumda_goster", "")
    out.insert(1, "secim_notu", "")
    return out


def read_presentation_examples(eslesmeler: pd.DataFrame) -> list[dict[str, object]]:
    """Evet isaretlenen sunum orneklerini okur; dosya yoksa aday dosya olusturur."""
    if not PRESENTATION_SOURCE.exists():
        candidates = build_presentation_candidates(eslesmeler)
        candidates.to_excel(PRESENTATION_SOURCE, index=False)
        return []

    selected = pd.read_excel(PRESENTATION_SOURCE).fillna("")
    if "sunumda_goster" not in selected.columns:
        selected.insert(0, "sunumda_goster", "")
    selected = selected[selected["sunumda_goster"].astype(str).str.casefold().str.strip().eq("evet")].copy()
    return selected.to_dict("records")


def main() -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    eslesmeler = read_csv("01_eslesmeler_sade.csv")

    data = {
        "otelOzet": read_csv("03_otel_ozet.csv").to_dict("records"),
        "vaatOzet": read_csv("04_vaat_ozet.csv").to_dict("records"),
        "kategoriOzet": read_csv("07_kategori_ozet.csv").to_dict("records"),
        "eslesmeler": compact_eslesmeler(eslesmeler).to_dict("records"),
        "manuel": read_csv("05_manuel_kontrol_orneklem_soft_150.csv").to_dict("records"),
        "sunumOrnekleri": read_presentation_examples(eslesmeler),
    }

    DATA_FILE.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"Web verisi hazirlandi: {DATA_FILE}")


if __name__ == "__main__":
    main()
