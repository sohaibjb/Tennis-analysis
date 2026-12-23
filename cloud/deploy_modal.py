"""Validate the local models, upload only these files to a private volume and deploy."""
import argparse
import hashlib
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import modal

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cloud.modal_worker import ROOT, VOLUME


def upload_model(volume, path: Path, replace: bool):
    remote = "/" + path.name
    for attempt in range(3):
        try:
            if not replace:
                existing = next((entry for entry in volume.listdir("/")
                                 if entry.path.lstrip("/") == path.name), None)
                if existing:
                    if existing.size == path.stat().st_size:
                        digest = hashlib.sha256()
                        for chunk in volume.read_file(remote):
                            digest.update(chunk)
                        with path.open("rb") as local:
                            if digest.digest() == hashlib.file_digest(local, "sha256").digest():
                                print(f"Verified existing {path.name}", flush=True)
                                return
                    raise SystemExit(f"Different model already exists at {remote}. "
                                     "Use --replace to overwrite the deployed models.")
            print(f"Uploading {path.name} (attempt {attempt + 1}/3)", flush=True)
            with volume.batch_upload(force=replace) as upload:
                upload.put_file(path, remote)
            print(f"Uploaded {path.name}", flush=True)
            return
        except (modal.exception.ConnectionError, socket.gaierror) as exc:
            if attempt == 2:
                raise SystemExit(f"Modal connection failed while uploading {path.name}: {exc}. "
                                 "Check your network and rerun python -m cloud.deploy_modal to resume.") from None
            delay = 3 * (attempt + 1)
            print(f"Connection interrupted ({exc}). Retrying in {delay}s.", flush=True)
            time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify local files only, no network")
    parser.add_argument("--replace", action="store_true", help="replace previously uploaded models")
    parser.add_argument("--code-only", action="store_true", help="reuse the existing Modal volume")
    parser.add_argument("--gpu", action="store_true", help="request an NVIDIA L4 instead of CPU processing")
    args = parser.parse_args()
    player = ROOT / "weights/players_yolo26.pt"
    files = [player if player.exists() else ROOT / "weights/yolo26s.pt",
             ROOT / "weights/ball_yolo26.pt", ROOT / "weights/keypoints_resnet50.pth"]
    if not args.code_only:
        for path in files:
            if not path.is_file() or path.stat().st_size < 1024:
                raise SystemExit(f"Missing model: {path}")
            print(f"{path.name}  {path.stat().st_size / 1e6:.1f} MB")
    if args.check:
        return
    if not args.code_only:
        volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
        for path in files:
            upload_model(volume, path, args.replace)
    device = "L4" if args.gpu else "cpu"
    print(f"Deploying the Modal worker on {device}...", flush=True)
    result = subprocess.run([sys.executable, "-m", "modal", "deploy", "-m", "cloud.modal_worker"], cwd=ROOT,
                            env={**os.environ, "TENNIS_WORKER_DEVICE": device})
    if result.returncode:
        raise SystemExit("Worker deployment failed. After fixing the error above, "
                         "rerun python -m cloud.deploy_modal --code-only to deploy on CPU with the uploaded models.")


if __name__ == "__main__":
    main()
