"""
web/app.py — FastAPI Web Arayüzü (Controller Katmanı)

Bu modül yalnızca HTTP yönlendirme (routing) sorumluluğunu taşır.
Tüm iş mantığı (model yükleme, galeri, tahmin) ReIdentificationService'e
delege edilmiştir.

# SRP : Bu dosya yalnızca HTTP isteği karşılama ve yanıt verme işini yapar.
# DIP : Somut model detaylarına değil, ReIdentificationService arayüzüne
#        bağımlıdır; servis değişse app.py dokunulmaz.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse

import core.config as cfg
from web.services import ReIdentificationService

# ---------------------------------------------------------------------------
# Uygulama fabrikası
# ---------------------------------------------------------------------------

app = FastAPI(title="Caretta Caretta Kimlik Tanımlama")

# DIP: app.py somut servis implementasyonuna değil, bu arayüze bağımlıdır.
_service = ReIdentificationService()


# ---------------------------------------------------------------------------
# Yaşam döngüsü olayları (Lifecycle events)
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event() -> None:
    """
    Uygulama başlangıcında model ve galeriyi yükler.

    # SRP: Yükleme adımları ilgili servise delege edilir; app.py
    #      bu adımların nasıl gerçekleştiğini bilmez.
    """
    _service.load(cfg.CHECKPOINTS_PATH / "best_model.pth")
    _service.build_gallery(cfg.DATA_PATH / "processed")
    print(f"Model ve gallery hazır. {_service.gallery_size} birey yüklendi.")


# ---------------------------------------------------------------------------
# HTTP Uç Noktaları (Endpoints)
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root() -> str:
    """Ana sayfayı döndürür."""
    with open(Path(__file__).parent / "index.html", encoding="utf-8") as f:
        return f.read()


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    """
    Yüklenen görüntü için en benzer 3 kaplumbağayı döndürür.

    # SRP: Bu endpoint yalnızca dosyayı okur ve servise iletir.
    #      Cosine similarity, embedding hesaplama vb. detayları bilmez.
    """
    contents = await file.read()
    results = _service.predict(contents, top_k=3)
    best_match = results[0]["turtle_id"] if results else None
    return {"results": results, "best_match": best_match}
