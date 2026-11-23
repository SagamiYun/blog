#!/usr/bin/env python3
"""Generate 1200x630 Kenosis dark-mode static/og-default.png dynamically from config.toml.

Default `--mode auto` rasterizes an anti-aliased HTML/SVG card with local headless
Chromium (Path B) and falls back to a 100% pure-Python stdlib PNG synthesizer (Path A)
when Chromium is unavailable. Zero hardcoded domains, names, or third-party pip deps.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import tomllib
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
W, H = 1200, 630

FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10001", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "01010", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10001", "10101", "11011", "10001"),
    "X": ("10001", "01010", "00100", "00100", "00100", "01010", "10001"),
    "Y": ("10001", "01010", "00100", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "[": ("01110", "01000", "01000", "01000", "01000", "01000", "01110"),
    "]": ("01110", "00010", "00010", "00010", "00010", "00010", "01110"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _cdp_screenshot(chrome: str, html_path: Path, out_path: Path) -> bool:
    """Capture exact 1200x630 viewport screenshot via Chromium CDP without chrome-bar offset."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    with tempfile.TemporaryDirectory() as udir:
        proc = subprocess.Popen(
            [
                chrome,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--remote-debugging-port={port}",
                f"--user-data-dir={udir}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            ws_url = None
            for _ in range(60):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as r:
                        targets = json.loads(r.read().decode("utf-8"))
                    for t in targets:
                        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                    if ws_url:
                        break
                except Exception:
                    time.sleep(0.15)
            if not ws_url:
                return False

            u = urllib.parse.urlparse(ws_url)
            s = socket.create_connection((u.hostname, u.port), timeout=15)
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            req = (
                f"GET {u.path} HTTP/1.1\r\n"
                f"Host: {u.hostname}:{u.port}\r\n"
                f"Upgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            )
            s.sendall(req.encode("ascii"))
            hdr = b""
            while b"\r\n\r\n" not in hdr:
                hdr += s.recv(4096)

            def ws_send(obj: dict) -> None:
                payload = json.dumps(obj).encode("utf-8")
                mask = os.urandom(4)
                frame = bytearray([0x81])
                n = len(payload)
                if n < 126:
                    frame.append(0x80 | n)
                elif n < 65536:
                    frame.append(0x80 | 126)
                    frame.extend(struct.pack(">H", n))
                else:
                    frame.append(0x80 | 127)
                    frame.extend(struct.pack(">Q", n))
                frame.extend(mask)
                frame.extend(bytes(b ^ mask[i & 3] for i, b in enumerate(payload)))
                s.sendall(frame)

            rbuf = bytearray()

            def recv_exact(n: int) -> bytes:
                while len(rbuf) < n:
                    chunk = s.recv(65536)
                    if not chunk:
                        raise EOFError("CDP socket closed")
                    rbuf.extend(chunk)
                out = bytes(rbuf[:n])
                del rbuf[:n]
                return out

            def ws_recv() -> dict:
                while True:
                    b0, b1 = recv_exact(2)
                    opcode = b0 & 0x0F
                    ln = b1 & 0x7F
                    if ln == 126:
                        ln = struct.unpack(">H", recv_exact(2))[0]
                    elif ln == 127:
                        ln = struct.unpack(">Q", recv_exact(8))[0]
                    data = recv_exact(ln)
                    if opcode == 0x8:
                        raise EOFError("WS closed")
                    if opcode == 0x1:
                        return json.loads(data.decode("utf-8"))

            def call(mid: int, method: str, params: dict | None = None) -> dict:
                ws_send({"id": mid, "method": method, "params": params or {}})
                while True:
                    msg = ws_recv()
                    if msg.get("id") == mid:
                        return msg

            call(1, "Page.enable")
            call(2, "Emulation.setDeviceMetricsOverride", {"width": W, "height": H, "deviceScaleFactor": 1, "mobile": False})
            call(3, "Page.navigate", {"url": f"file://{html_path}"})
            time.sleep(0.5)
            res = call(4, "Page.captureScreenshot", {"format": "png", "clip": {"x": 0, "y": 0, "width": W, "height": H, "scale": 1}})
            b64 = res.get("result", {}).get("data")
            s.close()
            if not b64:
                return False
            out_path.write_bytes(base64.b64decode(b64))
            return True
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def render_chromium(out_path: Path, title: str, subtitle: str, host: str) -> bool:
    chrome = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("google-chrome-stable")
    if not chrome:
        return False
    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {W}px;
    height: {H}px;
    overflow: hidden;
    background: #050505;
    color: #f0f0f0;
    font-family: 'JetBrains Mono', 'DejaVu Sans Mono', 'Liberation Mono', monospace;
  }}
  .canvas {{
    position: relative;
    width: {W}px;
    height: {H}px;
    background-color: #050505;
    background-image:
      radial-gradient(ellipse 760px 360px at 50% -40px, rgba(167, 139, 250, 0.16), rgba(5, 5, 5, 0) 70%),
      radial-gradient(circle at 1px 1px, rgba(255, 255, 255, 0.045) 1px, transparent 0);
    background-size: 100% 100%, 32px 32px;
    padding: 44px;
    display: flex;
  }}
  .frame {{
    position: relative;
    flex: 1;
    border: 1px solid #222222;
    border-left: 4px solid #a78bfa;
    border-radius: 10px;
    background: rgba(13, 13, 13, 0.78);
    padding: 58px 68px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 0 60px rgba(167, 139, 250, 0.06);
  }}
  .eyebrow {{
    font-size: 19px;
    letter-spacing: 0.16em;
    color: #a78bfa;
    font-weight: 600;
    text-transform: uppercase;
  }}
  .center {{
    display: flex;
    flex-direction: column;
    gap: 24px;
  }}
  .title {{
    font-family: 'Space Grotesk', 'Inter', 'DejaVu Sans', sans-serif;
    font-size: 68px;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.08;
    color: #ffffff;
    text-shadow: 0 0 32px rgba(167, 139, 250, 0.18);
  }}
  .subtitle {{
    font-size: 25px;
    line-height: 1.5;
    color: #a0a0a8;
    max-width: 920px;
  }}
  .footer {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-top: 24px;
    border-top: 1px solid #1d1d22;
    font-size: 20px;
    letter-spacing: 0.08em;
    color: #888890;
  }}
  .host {{
    color: #e4e4ec;
    font-weight: 600;
  }}
  .pill {{
    color: #a78bfa;
    border: 1px solid rgba(167, 139, 250, 0.35);
    background: rgba(167, 139, 250, 0.08);
    padding: 6px 14px;
    border-radius: 6px;
    font-size: 16px;
    letter-spacing: 0.12em;
  }}
</style>
</head>
<body>
  <div class="canvas">
    <div class="frame">
      <div class="eyebrow">[ // TECHNICAL NOTES &amp; PREPRINTS ]</div>
      <div class="center">
        <div class="title">{html.escape(title)}</div>
        <div class="subtitle">{html.escape(subtitle)}</div>
      </div>
      <div class="footer">
        <div class="host">{html.escape(host)}</div>
        <div class="pill">ML SYSTEMS · NUMERICS · INFRA</div>
      </div>
    </div>
  </div>
</body>
</html>
"""
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "og.html"
        html_path.write_text(html_doc, encoding="utf-8")
        return _cdp_screenshot(chrome, html_path, out_path)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def render_stdlib(out_path: Path, title: str, subtitle: str, host: str) -> None:
    buf = bytearray(W * H * 3)
    for y in range(H):
        row_off = y * W * 3
        for x in range(W):
            dx = (x - W / 2.0) / 480.0
            dy = (y + 30.0) / 280.0
            glow = max(0.0, 1.0 - (dx * dx + dy * dy)) * 0.14
            r = int(5 + glow * (167 - 5))
            g = int(5 + glow * (139 - 5))
            b = int(5 + glow * (250 - 5))
            if (x % 32 == 0) and (y % 32 == 0):
                r, g, b = min(255, r + 14), min(255, g + 14), min(255, b + 16)
            idx = row_off + x * 3
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b

    def fill_rect(x0: int, y0: int, x1: int, y1: int, col: tuple[int, int, int]) -> None:
        r, g, b = col
        for yy in range(max(0, y0), min(H, y1)):
            off = yy * W * 3
            for xx in range(max(0, x0), min(W, x1)):
                i = off + xx * 3
                buf[i], buf[i + 1], buf[i + 2] = r, g, b

    def draw_text(x0: int, y0: int, text: str, scale: int, col: tuple[int, int, int]) -> None:
        x = x0
        for ch in text.upper():
            glyph = FONT_5X7.get(ch, FONT_5X7[" "])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        fill_rect(x + gx * scale, y0 + gy * scale, x + (gx + 1) * scale, y0 + (gy + 1) * scale, col)
            x += 6 * scale

    fill_rect(44, 44, W - 44, 45, (34, 34, 34))
    fill_rect(44, H - 45, W - 44, H - 44, (34, 34, 34))
    fill_rect(W - 45, 44, W - 44, H - 44, (34, 34, 34))
    fill_rect(44, 44, 48, H - 44, (167, 139, 250))

    draw_text(96, 102, "[ // TECHNICAL NOTES & PREPRINTS ]", 3, (167, 139, 250))
    ascii_title = "".join(c if c.upper() in FONT_5X7 else " " for c in title).strip()
    draw_text(96, 224, ascii_title[:24], 7, (240, 240, 240))
    draw_text(96, 330, subtitle[:44], 3, (150, 150, 160))
    draw_text(96, 518, host, 4, (224, 224, 232))

    raw = bytearray()
    stride = W * 3
    for y in range(H):
        raw.append(0)
        raw.extend(buf[y * stride : (y + 1) * stride])
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=9))
        + _png_chunk(b"IEND", b"")
    )
    out_path.write_bytes(png)


def verify_png_dims(path: Path) -> tuple[int, int]:
    b = path.read_bytes()
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"Invalid PNG header in {path}")
    w, h = struct.unpack(">II", b[16:24])
    if (w, h) != (W, H):
        raise RuntimeError(f"Expected {W}x{H}, got {w}x{h}")
    return w, h


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["auto", "chromium", "stdlib"], default="auto")
    args = ap.parse_args()

    cfg = tomllib.loads((REPO_ROOT / "config.toml").read_text(encoding="utf-8"))
    title = str(cfg["title"])
    subtitle = "Pre-registered ML systems notes, optimizer numerics research, and edge AI infrastructure."
    host = urllib.parse.urlparse(str(cfg["base_url"])).netloc
    out_path = REPO_ROOT / "static/og-default.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    used = "stdlib"
    if args.mode in ("auto", "chromium"):
        if render_chromium(out_path, title, subtitle, host):
            used = "chromium"
        elif args.mode == "chromium":
            raise RuntimeError("Chromium rasterization failed")
        else:
            render_stdlib(out_path, title, subtitle, host)
    else:
        render_stdlib(out_path, title, subtitle, host)

    w, h = verify_png_dims(out_path)
    print(f"Generated {out_path} via {used}: {w}x{h}, {out_path.stat().st_size} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
