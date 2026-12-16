"""API istek/cevap semalari (Pydantic v2)."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class AnalyzeRequest(BaseModel):
    hotel_id: str = Field(..., min_length=1, max_length=20, examples=["RIX"])
    review_text: str = Field(
        ...,
        min_length=1,
        examples=["Yemekler cok guzeldi ama havuz cok kalabalikti. Rixy Kids cocuk kulubu harikaydi."],
    )

    @field_validator("review_text")
    @classmethod
    def bos_olmasin(cls, deger: str) -> str:
        if not deger.strip():
            raise ValueError("review_text bos olamaz")
        return deger


class Vaat(BaseModel):
    vaat_id: str
    vaat_metni: str
    kategori: str
    seviye: str
    ust_vaat_id: Optional[str] = None


class Segment(BaseModel):
    parca_id: int
    parca_metni: str
    llm_ham_cevap: str
    json_gecerli: bool
    llm_ham_kodlar: list[str]
    eslesen_vaatler: list[Vaat]
    katalog_disi_kodlar: list[str] = Field(description="Whitelist'ten gecemeyen (halusinasyon) kodlar")
    duygu: Optional[str] = None
    duygu_guven: Optional[float] = None
    karar: str = Field(description="UYUMLU | UYUMSUZ | BELIRSIZ | ESLESME_YOK | DUYGU_YOK")
    llm_sure_sn: float


class Sureler(BaseModel):
    parcalama: float
    llm: float
    duygu: float
    toplam: float


class ModelBilgisi(BaseModel):
    llm: str
    duygu: Optional[str] = None
    duygu_cihazi: str


class AnalyzeResponse(BaseModel):
    hotel_id: str
    otel_adi: str
    parca_sayisi: int
    eslesen_parca_sayisi: int
    vaat_eslesme_sayisi: int
    halusinasyon_kod_sayisi: int
    karar_ozeti: dict[str, int]
    segmentler: list[Segment]
    modeller: ModelBilgisi
    sure_sn: Sureler
    uyarilar: list[str]
    demo_modu: bool = False


class Hotel(BaseModel):
    hotel_id: str
    otel_adi: str
    vaat_sayisi: int
    detay_vaat_sayisi: int
    gen_vaat_sayisi: int
    kategoriler: list[str]


class HotelsResponse(BaseModel):
    otel_sayisi: int
    oteller: list[Hotel]


class ErrorBody(BaseModel):
    kod: str
    mesaj: str


class ErrorResponse(BaseModel):
    hata: ErrorBody
