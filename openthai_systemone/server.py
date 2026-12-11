"""FastAPI server exposing the TypeSafe-compatible endpoint:

    POST /v1/systemone  {"state": ..., "model": "...", "questions": {...}[, "images": [...]]}  ->  {"model", "answers", "usage"}

Run:  OPENTHAI_SYSTEMONE_MODEL=iapp/OpenThai-SystemOne uvicorn openthai_systemone.server:app --port 8000
"""
from __future__ import annotations

import base64
import os
import threading

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from .client import SystemOneClient
from .types import ImageInput, SystemOneRequest, SystemOneResponse

app = FastAPI(title="OpenThai-SystemOne", version="1.0.0")
app.add_middleware(  # browser playgrounds call the endpoint directly; restrict with OPENTHAI_SYSTEMONE_CORS if needed
    CORSMiddleware, allow_origins=[o for o in os.environ.get("OPENTHAI_SYSTEMONE_CORS", "*").split(",") if o],
    allow_methods=["*"], allow_headers=["*"],
)


_CLIENT = None
_CLIENT_LOCK = threading.Lock()


def get_client() -> SystemOneClient:
    """One model per process. Guarded: two first requests arriving together used to build two models at once, and
    concurrent loads interfere through torch's global default dtype (seen as a BFloat16/Float mismatch on image requests)."""
    global _CLIENT
    if _CLIENT is None:
        with _CLIENT_LOCK:
            if _CLIENT is None:
                path = os.environ.get("OPENTHAI_SYSTEMONE_MODEL", "iapp/OpenThai-SystemOne")
                _CLIENT = SystemOneClient(path, model_name=os.environ.get("OPENTHAI_SYSTEMONE_NAME"))
    return _CLIENT


get_client.cache_clear = lambda: globals().__setitem__("_CLIENT", None)  # tests reset the client between models


@app.on_event("startup")
def _warm():
    if os.environ.get("OPENTHAI_SYSTEMONE_LAZY") != "1":
        get_client()


@app.get("/healthz")
def healthz():
    return {"ok": True}


def _image_source(im: ImageInput):
    """What a caller may send: base64 / a data URI, or an http(s) URL. Never a file path: it would open a file on the server."""
    if im.data is not None:
        payload = im.data.partition(",")[2] if im.data.startswith("data:") else im.data
        try:
            return base64.b64decode("".join(payload.split()), validate=True)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"image {im.id!r}: 'data' must be base64 or a data URI")
    if im.url is not None and im.url.startswith(("http://", "https://")):
        return im.url
    raise HTTPException(status_code=400, detail=f"image {im.id!r}: send 'data' (base64 or a data URI) or an http(s) 'url'; 'path' works in the Python client only")


@app.post("/v1/systemone", response_model=SystemOneResponse)
def system_one(req: SystemOneRequest):
    try:
        n = req.permutations if req.permutations else (8 if req.order_invariant else (1 if req.order_invariant is False else None))
        client = get_client()
        images = None
        if req.images:
            if not client.vision:
                raise HTTPException(status_code=400, detail="this endpoint serves the text-only model; images and point questions need openthai-systemone-vision")
            images = [{"id": im.id, "image": _image_source(im), "role": im.role, "detail": im.detail} for im in req.images]
        resp = client.system_one(req.state, req.questions, permutations=n, images=images, point_refine=req.point_refine)
    except ValidationError as e:  # pragma: no cover
        raise HTTPException(status_code=422, detail=e.errors())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    resp.model = req.model or resp.model
    return resp
