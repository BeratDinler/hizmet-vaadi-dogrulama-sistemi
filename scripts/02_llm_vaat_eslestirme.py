from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd


PROJE_KLASORU = Path(__file__).resolve().parents[1]
GIRDI_PARCA = PROJE_KLASORU / "outputs" / "calisma" / "01_yorum_parcalari.csv"
GIRDI_KATALOG = PROJE_KLASORU / "data" / "girdi" / "aktif_somut_vaatler_final.xlsx"
CIKTI_KLASORU = PROJE_KLASORU / "outputs" / "calisma"

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
VARSAYILAN_MODEL = "qwen2.5:7b-instruct"

SISTEM_PROMPTU = """Sen bir otel yorum-vaat eslestirme motorusun.
Sadece verilen TEK yorum parcasini analiz et. Parcalama yapma.

Kurallar:
1. Cikti yalnizca JSON object olmali: {"eslesen_vaat_kodlari":["KOD"]}.
2. Katalogda olmayan kod yazma.
3. Hicbir vaatle iliski yoksa bos liste dondur: {"eslesen_vaat_kodlari":[]}
4. Genel ifade varsa ilgili GEN kodunu sec.
5. Ozel ad, tesis adi, aktivite adi veya ayirt edici ozellik varsa DETAY kodunu sec.
6. DETAY secildi ise onun ust GEN kodunu ayrica ekleme.
7. Bir parca en fazla 2 kod alabilir."""

KULLANICI_PROMPTU = """KATALOG:
{katalog}

YORUM_PARCASI:
{parca}"""


def katalog_oku(path: Path) -> pd.DataFrame:
    katalog = pd.read_excel(path, sheet_name="01_KATALOG_TEMIZ")
    gerekli = ["otel_adi", "vaat_id", "ust_vaat_id", "seviye", "llm_girdisi"]
    eksik = [kolon for kolon in gerekli if kolon not in katalog.columns]
    if eksik:
        raise SystemExit(f"HATA: Katalog eksik kolonlar: {eksik}")
    katalog = katalog[gerekli].fillna("").astype(str)
    return katalog[katalog["vaat_id"].str.strip().ne("")]


def katalogu_prompta_cevir(katalog: pd.DataFrame, otel_adi: str) -> str:
    otel_katalogu = katalog[katalog["otel_adi"].eq(otel_adi)]
    satirlar = []
    for _, row in otel_katalogu.iterrows():
        if row["seviye"].upper() == "GEN":
            satirlar.append(f"{row['vaat_id']}: [GEN] {row['llm_girdisi']}")
        else:
            satirlar.append(f"{row['vaat_id']}: [DETAY -> {row['ust_vaat_id']}] {row['llm_girdisi']}")
    return "\n".join(satirlar)


def ollama_cagir(model: str, prompt: str, timeout: int) -> str:
    # Yerel Ollama API'sine tek yorum parcasi gonderilir.
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SISTEM_PROMPTU},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.05,
            "top_p": 0.9,
            "top_k": 20,
            "repeat_penalty": 1.1,
            "num_ctx": 8192,
            "num_predict": 512,
        },
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
        return str(data.get("message", {}).get("content", "")).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Yorum parcalarini LLM ile vaat kodlarina eslestirir.")
    parser.add_argument("--input", type=Path, default=GIRDI_PARCA)
    parser.add_argument("--catalog", type=Path, default=GIRDI_KATALOG)
    parser.add_argument("--model", default=VARSAYILAN_MODEL)
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    parcalar = pd.read_csv(args.input, encoding="utf-8-sig")
    if args.limit > 0:
        parcalar = parcalar.head(args.limit).copy()
    katalog = katalog_oku(args.catalog)

    satirlar = []
    for sira, row in enumerate(parcalar.to_dict("records"), start=1):
        katalog_metni = katalogu_prompta_cevir(katalog, row["otel_adi"])
        prompt = KULLANICI_PROMPTU.format(katalog=katalog_metni, parca=row["parca_metni"])
        try:
            ham_cevap = ollama_cagir(args.model, prompt, args.timeout)
        except Exception as hata:
            ham_cevap = json.dumps({"hata": str(hata)}, ensure_ascii=False)
        satir = dict(row)
        satir["ham_cevap"] = ham_cevap
        satirlar.append(satir)
        if sira % 25 == 0:
            print(f"Islenen parca: {sira}/{len(parcalar)}")
        time.sleep(args.sleep)

    cikti = pd.DataFrame(satirlar)
    CIKTI_KLASORU.mkdir(parents=True, exist_ok=True)
    cikti.to_csv(CIKTI_KLASORU / "02_llm_ham_eslesme.csv", index=False, encoding="utf-8-sig")
    cikti.to_excel(CIKTI_KLASORU / "02_llm_ham_eslesme.xlsx", index=False)
    print(f"LLM ham eslesme tamamlandi. Satir: {len(cikti)}")


if __name__ == "__main__":
    main()
