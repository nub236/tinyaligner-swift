#!/usr/bin/env python3
"""Build Sources/TinyAligner/Resources/lexicon_en.json from the reference lexicon.

Keeps the phone vocabulary (258 entries) and only English CMUdict entries
(uppercased keys) to shrink the bundled resource from 10.5 MB to ~5 MB.
Run from TinyAligner/:  python3 tools/build_lexicon.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "ref/browser/public/lexicon.json"
OUT = ROOT / "Sources/TinyAligner/Resources/lexicon_en.json"

d = json.loads(SRC.read_text(encoding="utf-8"))
eng = {k.upper(): v for k, v in d["lexicon"].items() if re.fullmatch(r"[A-Za-z'\-]+", k)}
out = {"lexicon": eng, "phone2idx": d["phone2idx"], "idx2phone": d["idx2phone"]}
OUT.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
print(f"wrote {OUT}: {len(eng)} words, {OUT.stat().st_size / 1e6:.1f} MB")
