"""Run the existing tennis pipeline with browser-ready video and a compact timeline."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from main import Annotator, TennisPipeline, VideoSource, build_models
from tennis.analysis import FAR, NEAR

MAX_SECONDS = 300
MAX_BYTES = 250 * 1024 ** 2


class InvalidClip(ValueError):
    """A user-correctable error, safe to show on the page."""


def analyze(source: Path, output: Path, weights: Path, progress, device="cpu"):
    """Use a fresh tracker per job. Write H.264 directly, without an intermediate AVI."""
    src = VideoSource(str(source))
    try:
        if not (320 <= src.width <= 1920 and 180 <= src.height <= 1080 and
                1 <= src.fps <= 60 and 0 < src.total <= MAX_SECONDS * src.fps + 1):
            raise InvalidClip("Use a landscape MP4 up to 5 minutes, 1080p and 60 fps.")
        if src.width < src.height:
            raise InvalidClip("Use a landscape clip with both baselines visible.")
        cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
        for model in cfg["models"].values():
            model["weights"] = str(weights / Path(model["weights"]).name)
        players = cfg["models"]["players"]
        # The CLI keeps the public player model at the repository root.
        fallback = weights / "yolo26s.pt"
        if weights == ROOT / "weights":
            fallback = ROOT / "yolo26s.pt"
        players["fallback_weights"] = str(fallback)
        for role, model in cfg["models"].items():
            if not Path(model["weights"]).is_file() and not (role == "players" and fallback.is_file()):
                raise RuntimeError(f"Missing weights for {role}")
        progress("Loading models", 5)
        models = build_models(cfg, device)
        draw = {**cfg["draw"], "mini_court": False, "stats": False, "keypoints": False}
        pipe = TennisPipeline(*models, cfg, src.fps, Annotator(src.width, src.height, draw))
        return encode(src, pipe, output, progress)
    finally:
        src.release()


def encode(src, pipe, output, progress):
    cmd = [os.environ.get("FFMPEG_BINARY", "ffmpeg"), "-nostdin", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{src.width}x{src.height}",
           "-r", str(src.fps), "-i", "pipe:0", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-c:v", "libx264", "-threads", "3", "-preset", "veryfast", "-crf", "22",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-y", str(output)]
    samples = []
    # Sample at up to 10 Hz, keeping long clips small enough for the status response.
    stride = max(1, math.ceil(src.fps / 10))

    def xy(point):
        return [round(float(x), 2) for x in point] if point is not None else None

    def write(records):
        for r in records:
            encoder.stdin.write(r.annotated.tobytes())
            if r.idx % stride == 0 or r.idx == src.total - 1:
                samples.append({
                    "t": round(r.t, 3),
                    "positions": [xy(r.player_court.get(s)) for s in (NEAR, FAR)],
                    "ball": xy(r.ball.court) if r.ball is not None else None,
                    "speed": [round(float(r.speed_kmh[s]), 2) for s in (NEAR, FAR)],
                    "distance": [round(float(r.distance_m[s]), 2) for s in (NEAR, FAR)],
                })

    last = 0.0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        try:
            for i, (frame, t) in enumerate(src):
                if i > MAX_SECONDS * src.fps or frame.shape[:2] != (src.height, src.width):
                    raise InvalidClip("Use a clip under 5 minutes with a fixed resolution.")
                write(pipe.process(frame, t))
                now = time.monotonic()
                if now - last >= 2:
                    progress("Tracking players and ball", min(92, 8 + int(84 * (i + 1) / src.total)))
                    last = now
            write(pipe.flush())
            progress("Finishing video", 94)
        finally:
            encoder.stdin.close()
    if encoder.returncode or not samples or pipe.idx < src.total - 2:
        raise InvalidClip("The video could not be processed fully. Try another MP4.")
    if not any(any(s["positions"]) for s in samples):
        raise InvalidClip("No players could be mapped. Try a wider view of the court.")
    result = {"summary": pipe.summary(), "samples": samples}
    json.dumps(result, allow_nan=False)
    return result


if __name__ == "__main__":
    # Recreate the public example locally, without connecting to either cloud service.
    from tennis.detectors import resolve_device
    folder = ROOT / "web/public/demo"
    folder.mkdir(parents=True, exist_ok=True)
    data = analyze(ROOT / "input_videos/vid1.mp4", folder / "rally.mp4", ROOT / "weights",
                   lambda label, n: print(label, n, flush=True), resolve_device("auto"))
    (folder / "rally.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(data["summary"])
