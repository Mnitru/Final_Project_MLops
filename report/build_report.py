"""Print report/report.html to report/report.pdf with headless Microsoft Edge (or Chrome).

python report/build_report.py

The figures are the files of report/figures/ (python report/make_figures.py, terminal_shot.py,
mlflow_screenshots.py) and the outputs of the evaluate stage in reports/evaluate/ (dvc pull).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from terminal_shot import find_browser

HERE = Path(__file__).resolve().parent


def main() -> None:
    src, out = HERE / "report.html", HERE / "report.pdf"
    out.unlink(missing_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="report_pdf_"))
    subprocess.run(
        [
            find_browser(),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-pdf-header-footer",
            "--allow-file-access-from-files",
            f"--user-data-dir={(tmp / 'profile').as_posix()}",
            f"--print-to-pdf={out.as_posix()}",
            src.as_uri(),
        ],
        check=True,
        capture_output=True,
        timeout=180,
    )
    for _ in range(120):
        if out.exists() and out.stat().st_size > 0:
            break
        time.sleep(0.5)
    else:
        raise SystemExit("PDF not written")
    time.sleep(1)
    shutil.rmtree(tmp, ignore_errors=True)
    print("wrote", out, f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
