#!/usr/bin/env python3
"""Serve the original TinyAligner web UI, connected to the local Swift engine.

Run from TinyAligner/:  python3 web/server.py [port]
Then open http://127.0.0.1:8765 in a browser.

GET /... serves the built Svelte UI from web/dist.
POST /align expects JSON {filename, audio (base64), text}, runs
.build/release/ta-check on a temporary audio file, and returns its JSON.
"""
import base64
import json
import mimetypes
import os
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = Path(__file__).resolve().parent / "dist"
BIN = ROOT / ".build/release/ta-check"


def ensure_binary():
    if not BIN.exists():
        subprocess.run(["swift", "build", "-c", "release"], cwd=str(ROOT), check=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args), flush=True)

    def send_json(self, status, obj):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            path = "/index.html"
        target = (DIST / path.lstrip("/")).resolve()
        if not str(target).startswith(str(DIST.resolve())) or not target.is_file():
            if path != "/index.html" and "." in Path(path).name:
                self.send_error(404)
                return
            target = DIST / "index.html"
            if not target.is_file():
                self.send_error(404, "UI not built. Run: cd web && npm install && npm run build")
                return
        data = target.read_bytes()
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if target.suffix == ".js":
            ctype = "text/javascript"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/align":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length))
            text = req.get("text", "")
            filename = os.path.basename(req.get("filename", "audio.wav")) or "audio.wav"
            suffix = Path(filename).suffix or ".wav"
            audio_bytes = base64.b64decode(req.get("audio", ""))
            if not text.strip():
                self.send_json(400, {"error": "Transcript is empty."})
                return
            ensure_binary()
            with tempfile.TemporaryDirectory() as tmp:
                audio_path = os.path.join(tmp, "audio" + suffix)
                text_path = os.path.join(tmp, "text.txt")
                with open(audio_path, "wb") as f:
                    f.write(audio_bytes)
                with open(text_path, "w", encoding="utf-8") as f:
                    f.write(text)
                proc = subprocess.run([str(BIN), audio_path, text_path],
                                      capture_output=True, timeout=300)
                if proc.returncode != 0:
                    err = proc.stderr.decode("utf-8", "replace").strip()
                    self.send_json(500, {"error": err or "ta-check failed"})
                    return
                self.send_json(200, json.loads(proc.stdout.decode("utf-8")))
        except subprocess.TimeoutExpired:
            self.send_json(500, {"error": "Alignment timed out."})
        except Exception as e:
            self.send_json(500, {"error": str(e)})


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    ensure_binary()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"TinyAligner web UI: http://127.0.0.1:{port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
