#!/usr/bin/env python3
"""Pack the G2P-EN neural weights (Kyubyong/g2p) into a flat float32 file.

Input:  ref/g2p-en/g2p/g2p_en/checkpoint20.npz
Output: Sources/TinyAligner/Resources/g2p_weights.bin

Layout: float32 little-endian arrays concatenated in TENSOR_NAMES order.
Shapes (see G2PModel.swift):
  enc_emb   (29, 256)
  enc_w_ih  (768, 256)   enc_w_hh (768, 256)
  enc_b_ih  (768,)       enc_b_hh (768,)
  dec_emb   (74, 256)
  dec_w_ih  (768, 256)   dec_w_hh (768, 256)
  dec_b_ih  (768,)       dec_b_hh (768,)
  fc_w      (74, 256)
  fc_b      (74,)

Requirements: numpy.
Run from TinyAligner/:  python3 tools/build_g2p_weights.py
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "ref/g2p-en/g2p/g2p_en/checkpoint20.npz"
OUT = ROOT / "Sources/TinyAligner/Resources/g2p_weights.bin"

TENSOR_NAMES = [
    "enc_emb",
    "enc_w_ih", "enc_w_hh", "enc_b_ih", "enc_b_hh",
    "dec_emb",
    "dec_w_ih", "dec_w_hh", "dec_b_ih", "dec_b_hh",
    "fc_w", "fc_b",
]


def main():
    data = np.load(str(SRC))
    parts = []
    for name in TENSOR_NAMES:
        arr = np.ascontiguousarray(data[name], dtype="<f4")
        print(f"{name:10s} {arr.shape} {arr.nbytes} bytes")
        parts.append(arr.tobytes())
    OUT.write_bytes(b"".join(parts))
    print("saved", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
