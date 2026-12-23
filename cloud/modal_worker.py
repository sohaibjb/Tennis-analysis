"""Private Modal control API and on-demand tennis worker."""
import os
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
VOLUME = "tennis-analysis-models"
app = modal.App("tennis-analysis")
models = modal.Volume.from_name(VOLUME)
jobs = modal.Dict.from_name("tennis-analysis-progress", create_if_missing=True)
api_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi==0.168.4")
use_gpu = os.getenv("TENNIS_WORKER_DEVICE") == "L4"
worker_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install("torch==2.7.1", "torchvision==0.22.1", "ultralytics==8.4.177",
                 "opencv-python==4.12.0.88", "numpy==2.2.6", "lap==0.5.13", "pyyaml", "httpx")
    .env({"YOLO_AUTOINSTALL": "false", "OPENCV_FFMPEG_CAPTURE_OPTIONS": "protocol_whitelist;file"})
    .add_local_python_source("tennis", "main", "cloud.web_analysis")
    .add_local_file(ROOT / "config.yaml", "/root/config.yaml")
)


def state(stage, progress, status="processing"):
    return {"status": status, "stage": stage, "progress": progress, "updated": time.time()}


@app.function(image=worker_image, gpu="L4" if use_gpu else None, volumes={"/models": models}, timeout=1800,
              env={"TENNIS_DEVICE": "cuda:0" if use_gpu else "cpu"},
              max_containers=1, min_containers=0, scaledown_window=10, retries=0)
def process(job_id: str, urls: dict):
    import json
    import tempfile

    import httpx
    from cloud.web_analysis import MAX_BYTES, InvalidClip, analyze

    def update(label, percent):
        jobs[job_id] = state(label, percent)

    try:
        update("Reading video", 2)
        with tempfile.TemporaryDirectory() as directory, httpx.Client(timeout=120) as client:
            source = Path(directory) / "source.mp4"
            output = Path(directory) / "annotated.mp4"
            with client.stream("GET", urls["source"]) as response, source.open("wb") as video:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    if video.tell() + len(chunk) > MAX_BYTES:
                        raise InvalidClip("Choose an MP4 under 250 MB.")
                    video.write(chunk)
            with source.open("rb") as video:
                if video.read(12)[4:8] != b"ftyp":
                    raise InvalidClip("Choose a valid MP4 recording.")
            result = analyze(source, output, Path("/models"), update, device=os.environ["TENNIS_DEVICE"])
            update("Saving results", 96)
            headers = {"Content-Type": "video/mp4", "Content-Length": str(output.stat().st_size)}
            with output.open("rb") as video:
                client.put(urls["video"], content=video, headers=headers).raise_for_status()
            client.put(urls["data"], content=json.dumps(result, allow_nan=False).encode(),
                       headers={"Content-Type": "application/json"}).raise_for_status()
        jobs[job_id] = state("Ready", 100, "ready")
    except InvalidClip as exc:
        jobs[job_id] = state(str(exc), 0, "failed")
    except Exception as exc:
        # HTTP errors include delegated URLs. Never send them to a client or logs.
        jobs[job_id] = state("Processing failed. Check the clip or the Modal logs.", 0, "failed")
        raise RuntimeError(f"Analysis {job_id} failed ({type(exc).__name__})") from None


def make_api(store, worker):
    from uuid import UUID
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    class Job(BaseModel):
        id: UUID
        source: str
        video: str
        data: str

    @api.post("/jobs")
    def submit(job: Job):
        key = str(job.id)
        # Retry of an interrupted response must not start a second billed run.
        if store.put(key, state("Waiting for an analysis worker", 0, "queued"), skip_if_exists=True):
            try:
                worker.spawn(key, {"source": job.source, "video": job.video, "data": job.data})
            except Exception:
                store[key] = state("Could not start the analysis worker.", 0, "failed")
        return store[key]

    @api.get("/jobs/{job_id}")
    def status(job_id: UUID):
        current = store.get(str(job_id))
        if current is None:
            raise HTTPException(404, "Job not found")
        if current["status"] in ("queued", "processing") and time.time() - current["updated"] > 1800:
            return state("The worker timed out. Try a shorter clip.", 0, "failed")
        return current

    return api


@app.function(image=api_image)
@modal.asgi_app(requires_proxy_auth=True)
def api():
    return make_api(jobs, process)
