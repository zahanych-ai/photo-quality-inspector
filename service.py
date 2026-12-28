"""The inspector as a small web service on this computer only.

    python service.py                                       listens on 127.0.0.1:18810
    curl -F "picture=@part.jpg" http://127.0.0.1:18810/inspect
    curl -F "picture=@part.jpg" "http://127.0.0.1:18810/inspect?answer=picture" -o marked.png

The answer is JSON (product, verdict, score, limit, place of the strongest point, map as a PNG in base64)
or, with answer=picture, the photo with the suspicious places marked.
"""
import offline  # noqa: F401
import argparse
import base64
import os
import threading
import time
from contextlib import asynccontextmanager

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "100000000")  # a small file can unpack to a huge picture; read before cv2 is loaded
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile

from data import read_picture, to_tensor
from inspector import FINAL, Checker

LARGEST = 20 * 1024 * 1024  # bytes of one picture


def mark(photo, heat, verdict):
    """The photo with the map drawn over it. photo: RGB; the map is only drawn where it says "defect" more likely than not."""
    h, w = photo.shape[:2]
    big = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR).astype(np.float32)
    strength = np.clip((big - 0.3) / 0.7, 0, 1)[..., None] * 0.55
    out = (out * (1 - strength) + np.array([30, 30, 230], np.float32) * strength).astype(np.uint8)
    if verdict != "good":
        edges, _ = cv2.findContours((big > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, edges, -1, (30, 30, 230), 2)
    return out


class Limited:
    """Counts the bytes of a request while they come in and refuses it at the limit, before the rest is taken in or stored."""

    def __init__(self, app, largest):
        self.app, self.largest = app, largest

    async def __call__(self, scope, receive, send):
        taken = 0

        async def counted():
            nonlocal taken
            message = await receive()
            taken += len(message.get("body", b""))
            if taken > self.largest:
                raise HTTPException(413, "the picture is larger than 20 MB")
            return message

        await self.app(scope, counted if scope["type"] == "http" else receive, send)


def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def make_app(model=FINAL, engine=None, checker=None):
    state, one = {"checker": checker}, threading.Lock()

    @asynccontextmanager
    async def life(app):
        state["checker"] = state["checker"] or Checker(model, engine)
        yield

    app = FastAPI(title="Inspector", lifespan=life)
    app.add_middleware(Limited, largest=LARGEST + 10_000)  # the form around the picture needs some bytes too

    @app.get("/health")
    def health():
        return {"ready": True, "engine": state["checker"].engine, "products": sorted(state["checker"].limits)}

    @app.post("/inspect")
    def inspect(picture: UploadFile = File(...), answer: str = Query("json", pattern="^(json|picture)$")):
        c, raw = state["checker"], picture.file.read(LARGEST + 1)
        if len(raw) > LARGEST:
            raise HTTPException(413, "the picture is larger than 20 MB")
        t0 = time.perf_counter()
        try:
            photo = read_picture(raw, c.cfg["height"], c.cfg["width"])
        except (ValueError, cv2.error) as e:
            raise HTTPException(422, str(e) if isinstance(e, ValueError) else "this file is not a picture that can be read") from None
        with one:  # one picture at a time on the card
            r = c.look([to_tensor(photo)])[0]
        heat = r.pop("map")
        if answer == "picture":
            return Response(png(mark(photo, heat, r["verdict"])), media_type="image/png", headers={"X-Verdict": r["verdict"]})
        return r | {"map_png": base64.b64encode(png(np.round(heat * 255).astype(np.uint8))).decode(),
                    "milliseconds": round((time.perf_counter() - t0) * 1000, 1)}

    return app


def main():
    import uvicorn
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--port", type=int, default=18810)
    a.add_argument("--engine", choices=("card", "processor", "onnx"))
    a.add_argument("--model", default=FINAL)
    a = a.parse_args()
    uvicorn.run(make_app(a.model, a.engine), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
