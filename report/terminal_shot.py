"""Turn a captured command output into a terminal-like PNG (for the report).

python report/terminal_shot.py report/evidence/12_dvc_exp_show.txt report/figures/dvc_exp_show.png

The text is rendered in a fixed-width font by headless Microsoft Edge (or Chrome).
"""

from __future__ import annotations

import html
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge",
    "google-chrome",
    "chromium",
]


def find_browser() -> str:
    for b in BROWSERS:
        if Path(b).exists() or shutil.which(b):
            return b
    raise SystemExit("No Edge/Chrome found for the screenshot")


def render(text: str, out: Path, title: str = "") -> None:
    lines = text.rstrip("\n").splitlines()
    cols = max(len(line) for line in lines)
    char_w, line_h, pad = 7.3, 16, 18
    width = int(cols * char_w + 2 * pad + 8)
    height = int(len(lines) * line_h + 2 * pad + (30 if title else 0) + 6)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;background:#1e1e1e;}}
.bar{{background:#323233;color:#cccccc;font:12px 'Segoe UI',sans-serif;padding:7px {pad}px;}}
pre{{margin:0;padding:{pad}px;color:#d4d4d4;white-space:pre;
font:12.2px/{line_h}px Consolas,'DejaVu Sans Mono',monospace;}}
</style></head><body>{f'<div class="bar">{html.escape(title)}</div>' if title else ""}
<pre>{html.escape(chr(10).join(lines))}</pre></body></html>"""
    # The Edge launcher can return before the page is rendered: keep the page until the PNG exists
    tmp = Path(tempfile.mkdtemp(prefix="terminal_shot_"))
    page_path = tmp / "page.html"
    page_path.write_text(page, encoding="utf-8")
    out = out.resolve()
    out.unlink(missing_ok=True)
    subprocess.run(
        [
            find_browser(),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            "--no-first-run",
            f"--user-data-dir={(tmp / 'profile').as_posix()}",
            f"--window-size={width},{height}",
            f"--screenshot={out.as_posix()}",
            page_path.as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    for _ in range(60):
        if out.exists() and out.stat().st_size > 0:
            break
        time.sleep(0.5)
    else:
        raise SystemExit(f"screenshot not written: {out}")
    time.sleep(1)
    shutil.rmtree(tmp, ignore_errors=True)
    print("wrote", out, f"({width}x{height})")


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    title = sys.argv[3] if len(sys.argv) > 3 else ""
    dst.parent.mkdir(parents=True, exist_ok=True)
    render(src.read_text(encoding="utf-8"), dst, title)
