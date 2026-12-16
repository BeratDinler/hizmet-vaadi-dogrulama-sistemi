"""Batch scriptlerini (01-04) degistirmeden modul olarak yukler.

Script adlari rakamla basladigi icin normal `import` ile alinamaz; importlib ile
dosya yolundan yuklenir. Boylece canli servis batch pipeline ile ayni mantigi
(parcalama, prompt, JSON parse, soft dogrulama, duygu temizligi, karar) kullanir.
"""
from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from types import ModuleType

SCRIPTS_KLASORU = Path(__file__).resolve().parents[1] / "scripts"


def _yukle(dosya_adi: str, modul_adi: str) -> ModuleType:
    yol = SCRIPTS_KLASORU / dosya_adi
    spec = importlib.util.spec_from_file_location(modul_adi, yol)
    if spec is None or spec.loader is None:
        raise ImportError(f"Script yuklenemedi: {yol}")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


@lru_cache(maxsize=None)
def parcalama() -> ModuleType:
    """01_yorum_parcalama.py (yalnizca pandas gerektirir)."""
    return _yukle("01_yorum_parcalama.py", "legacy_01_parcalama")


@lru_cache(maxsize=None)
def parcalama_canli() -> ModuleType:
    """Canli servis icin 01'in duzeltilmis kopyasi (diskteki dosya degismez).

    01'deki `uzun_parcayi_konudan_bol`, lookahead icinde *yakalayan* grup kullandigi icin
    `re.split` konu kelimesini ayri bir eleman olarak da donduruyor ve "havuz" gibi
    tek kelimelik sahte parcalar uretiyor. Ayri bir modul kopyasinda grup yakalamayan
    hale getirilir; `yorumu_parcala` modul globalini cagirdigi icin duzeltme devreye girer.
    """
    import re

    modul = _yukle("01_yorum_parcalama.py", "legacy_01_parcalama_canli")

    def uzun_parcayi_konudan_bol(parca: str, max_uzunluk: int = 260) -> list[str]:
        if len(parca) <= max_uzunluk:
            return [parca]
        kalip = "|".join(re.escape(konu) for konu in modul.KONU_BASLANGICLARI)
        adaylar = re.split(rf"(?i)(?:,\s+|\s+)(?=(?:{kalip})\b)", parca)
        adaylar = [a.strip(" ,") for a in adaylar if a and a.strip(" ,")]
        return adaylar if len(adaylar) > 1 else [parca]

    modul.uzun_parcayi_konudan_bol = uzun_parcayi_konudan_bol
    return modul


@lru_cache(maxsize=None)
def llm_eslestirme() -> ModuleType:
    """02_llm_vaat_eslestirme.py (prompt metinleri ve katalog->prompt donusumu)."""
    return _yukle("02_llm_vaat_eslestirme.py", "legacy_02_llm")


@lru_cache(maxsize=None)
def soft_dogrulama() -> ModuleType:
    """03_soft_dogrulama.py (JSON parse + whitelist + GEN/DETAY temizligi)."""
    return _yukle("03_soft_dogrulama.py", "legacy_03_soft")


@lru_cache(maxsize=None)
def duygu_karar() -> ModuleType:
    """04_bertturk_duygu_karar.py (torch + transformers gerektirir; tembel yuklenir)."""
    return _yukle("04_bertturk_duygu_karar.py", "legacy_04_duygu")
