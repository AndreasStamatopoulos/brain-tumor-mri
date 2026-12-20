"""SDF pipe client. Keeps SciPy outside the PyTorch training process."""
import atexit
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent


class SDFClient:
    def __init__(self):
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "sdf_worker.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=ROOT,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        line = self.process.stdout.readline()
        try:
            self.environment = json.loads(line)
            if self.environment.get("ready") is not True:
                raise ValueError("Missing worker handshake.")
        except (ValueError, UnicodeDecodeError) as exc:
            self.close()
            raise RuntimeError("SDF worker could not start. Check its error above and install "
                               "requirements-extra.txt in the same Python environment.") from exc

    def compute(self, masks):
        masks = np.asarray(masks)
        if masks.ndim != 4 or masks.shape[1] != 1 or not np.isin(masks, (0, 1)).all():
            raise ValueError("SDF requires binary B,1,H,W masks after augmentation.")
        batch, _, height, width = masks.shape
        if not (0 < batch <= 256 and 0 < height <= 1024 and 0 < width <= 1024):
            raise ValueError("Invalid SDF geometry.")
        try:
            self.process.stdin.write(struct.pack("<III", batch, height, width))
            self.process.stdin.write(masks.astype(np.uint8, copy=False).tobytes())
            self.process.stdin.flush()
            count, data = batch * height * width * 4, bytearray()
            while len(data) < count:
                part = self.process.stdout.read(count - len(data))
                if not part:
                    raise EOFError("SDF worker stopped.")
                data.extend(part)
        except (OSError, EOFError) as exc:
            raise RuntimeError("SDF worker failed; no training with a missing distance term is allowed.") from exc
        result = np.frombuffer(data, dtype="<f4").reshape(batch, 1, height, width).copy()
        if not np.isfinite(result).all():
            raise RuntimeError("Non-finite SDF map received.")
        return result

    def close(self):
        process = getattr(self, "process", None)
        if process is None:
            return
        if process.poll() is None:
            try:
                process.stdin.write(struct.pack("<III", 0, 0, 0))
                process.stdin.flush()
                process.stdin.close()
                process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
                process.wait()
        for stream in (process.stdin, process.stdout):
            if stream and not stream.closed:
                stream.close()
        self.process = None


_client = None


def get_client():
    global _client
    if _client is None:
        _client = SDFClient()
    return _client


def close_client():
    global _client
    if _client is not None:
        _client.close()
        _client = None


atexit.register(close_client)
