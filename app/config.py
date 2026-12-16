"""Ortam degiskenlerinden okunan servis ayarlari.

Tum ayarlar `OTEL_` onekiyle ortam degiskeni olarak verilebilir; verilmezse
batch pipeline ile ayni varsayilanlar kullanilir.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJE_KLASORU = Path(__file__).resolve().parents[1]


def _env(name: str, default: str) -> str:
    return os.environ.get(f"OTEL_{name}", default)


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").strip().lower() in {"1", "true", "evet", "yes"}


@dataclass(frozen=True)
class Settings:
    # Veri / model yollari
    catalog_path: Path = field(
        default_factory=lambda: Path(_env("CATALOG_PATH", str(PROJE_KLASORU / "data" / "girdi" / "aktif_somut_vaatler_final.xlsx")))
    )
    model_dir: Path = field(
        default_factory=lambda: Path(
            _env(
                "BERTURK_MODEL_DIR",
                str(PROJE_KLASORU / "outputs" / "models" / "bertturk_duygu_clean_like_dataset" / "final_model"),
            )
        )
    )

    # Ollama (02_llm_vaat_eslestirme.py ile ayni varsayilanlar)
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/"))
    ollama_model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen2.5:7b-instruct"))
    ollama_timeout_s: float = field(default_factory=lambda: float(_env("OLLAMA_TIMEOUT", "60")))
    ollama_keep_alive: str = field(default_factory=lambda: _env("OLLAMA_KEEP_ALIVE", "10m"))

    # BERTurk cihaz secimi: auto | cuda | cpu
    device: str = field(default_factory=lambda: _env("DEVICE", "auto").strip().lower())
    # auto modunda CUDA'nin secilmesi icin gereken minimum bos VRAM (MB)
    min_free_vram_mb: int = field(default_factory=lambda: int(_env("MIN_FREE_VRAM_MB", "1500")))
    cuda_fp16: bool = field(default_factory=lambda: _env_bool("CUDA_FP16", True))
    max_length: int = field(default_factory=lambda: int(_env("MAX_LENGTH", "128")))
    batch_size: int = field(default_factory=lambda: int(_env("BATCH_SIZE", "16")))

    # Istek sinirlari
    max_review_chars: int = field(default_factory=lambda: int(_env("MAX_REVIEW_CHARS", "5000")))
    max_segments: int = field(default_factory=lambda: int(_env("MAX_SEGMENTS", "40")))
    # True ise BERTurk modeli yokken /api/analyze 503 doner; False ise duygu alanlari bos gelir.
    strict_sentiment: bool = field(default_factory=lambda: _env_bool("STRICT_SENTIMENT", False))

    # True ise Ollama ve BERTurk yerine kayitli ornek cevaplar kullanilir (app/demo.py).
    demo: bool = field(default_factory=lambda: _env_bool("DEMO", False))


def get_settings() -> Settings:
    return Settings()
