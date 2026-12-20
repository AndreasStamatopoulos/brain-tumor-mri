"""Persistent CPU-only SciPy worker; no torch/Matplotlib imports.

Private binary pipe protocol: request uint32(B,H,W), then BHW uint8 masks;
response BHW little-endian float32 normalized signed distances. B=0 quits.
"""
import json
import struct
import sys
import numpy as np
import scipy
from sdf_maps import batch_sdf


def read_exact(stream, count):
    chunks = bytearray()
    while len(chunks) < count:
        part = stream.read(count - len(chunks))
        if not part:
            raise EOFError("SDF input pipe closed.")
        chunks.extend(part)
    return bytes(chunks)


def main():
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    sink.write((json.dumps({"ready": True, "scipy": scipy.__version__,
                            "numpy": np.__version__}) + "\n").encode())
    sink.flush()
    while True:
        try:
            header = read_exact(source, 12)
        except EOFError:
            return
        batch, height, width = struct.unpack("<III", header)
        if batch == 0:
            return
        if not (0 < batch <= 256 and 0 < height <= 1024 and 0 < width <= 1024):
            raise ValueError("Invalid SDF request geometry.")
        mask = np.frombuffer(read_exact(source, batch * height * width), dtype=np.uint8)
        result = batch_sdf(mask.reshape(batch, 1, height, width))
        sink.write(result.astype("<f4", copy=False).tobytes())
        sink.flush()


if __name__ == "__main__":
    main()
