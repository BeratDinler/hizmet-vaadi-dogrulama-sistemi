"""FastAPI canli cikarim uygulamasi.

Calistirma (proje kok klasorunden):
    uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import legacy
from .config import Settings, get_settings
from .pipeline_service import DuyguModeli, OllamaClient, PipelineService, ServiceError, VaatKatalogu
from .schemas import AnalyzeRequest, AnalyzeResponse, ErrorResponse, HotelsResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("hizmet_vaadi")

STATIC_DIR = Path(__file__).resolve().parent / "static"


def servis_olustur(settings: Settings) -> PipelineService:
    """Katalogu ve BERTurk'u bir kez yukleyip servis nesnesini kurar."""
    katalog = VaatKatalogu.excelden(settings.catalog_path)
    if settings.demo:
        from .demo import DemoDuygu, DemoOllama, kayitlari_oku

        kayitlar = kayitlari_oku()
        legacy.duygu_karar()  # duygu temizligi ve karar fonksiyonlari; ilk istegi yavaslatmasin
        log.warning("DEMO MODU: Ollama ve BERTurk yerine kayıtlı örnek cevaplar kullanılıyor.")
        return PipelineService(
            settings=settings,
            katalog=katalog,
            ollama=DemoOllama(kayitlar, katalog, settings.ollama_model),
            duygu=DemoDuygu(kayitlar),
            demo_modu=True,
        )
    duygu = DuyguModeli(settings)
    duygu.yukle()
    return PipelineService(settings=settings, katalog=katalog, ollama=OllamaClient(settings), duygu=duygu)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Testler kendi servisini enjekte edebilir; yoksa gercek servis kurulur.
    if getattr(app.state, "service", None) is None:
        app.state.service = servis_olustur(get_settings())
    saglik = app.state.service.ollama.saglik()
    if not saglik["ulasilabilir"]:
        log.warning("Ollama şu an ulaşılamıyor; /api/analyze 503 dönecek. (%s)", saglik["hata"])
    elif not saglik["model_mevcut"]:
        log.warning("Ollama'da '%s' modeli yok.", saglik["model"])
    yield


app = FastAPI(
    title="Hizmet Vaadi Doğrulama Sistemi API",
    version="1.0.0",
    description="Yerel Qwen2.5-7B (Ollama) ile vaat eşleştirme + fine-tune BERTurk ile duygu kararı.",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _hata(status: int, kod: str, mesaj: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"hata": {"kod": kod, "mesaj": mesaj}})


@app.exception_handler(ServiceError)
async def servis_hatasi(_: Request, exc: ServiceError):
    return _hata(exc.status_code, exc.kod, exc.mesaj)


@app.exception_handler(RequestValidationError)
async def dogrulama_hatasi(_: Request, exc: RequestValidationError):
    ilk = exc.errors()[0] if exc.errors() else {}
    alan = ".".join(str(p) for p in ilk.get("loc", []) if p != "body")
    return _hata(422, "GECERSIZ_ISTEK", f"{alan}: {ilk.get('msg', 'geçersiz değer')}")


@app.exception_handler(Exception)
async def beklenmeyen_hata(_: Request, exc: Exception):
    log.exception("Beklenmeyen hata")
    return _hata(500, "BEKLENMEYEN_HATA", f"{type(exc).__name__}: {exc}")


def _servis(request: Request) -> PipelineService:
    return request.app.state.service


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/health")
def health(request: Request):
    servis = _servis(request)
    ollama = servis.ollama.saglik()
    berturk = servis.duygu.durum()
    tam = ollama["ulasilabilir"] and ollama["model_mevcut"] and berturk["yuklu"]
    return {
        "durum": "ok" if tam else "kisitli",
        "servis": "calisiyor",
        "demo_modu": servis.demo_modu,
        "ollama": ollama,
        "berturk": berturk,
        "katalog": {"otel_sayisi": len(servis.katalog.oteller()), "vaat_sayisi": int(len(servis.katalog.df))},
    }


@app.get("/api/hotels", response_model=HotelsResponse)
def hotels(request: Request):
    oteller = _servis(request).katalog.oteller()
    return {"otel_sayisi": len(oteller), "oteller": oteller}


@app.post(
    "/api/analyze",
    response_model=AnalyzeResponse,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def analyze(payload: AnalyzeRequest, request: Request):
    servis = _servis(request)
    if len(payload.review_text) > servis.settings.max_review_chars:
        raise ServiceError(
            f"review_text en fazla {servis.settings.max_review_chars} karakter olabilir.",
            status_code=422,
            kod="GECERSIZ_ISTEK",
        )
    # Senkron endpoint: FastAPI bunu thread pool'da calistirir, event loop bloklanmaz.
    return servis.analiz_et(payload.hotel_id, payload.review_text)
