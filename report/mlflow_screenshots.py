"""Screenshots of the MLflow UI for the report (needs the server of scripts/start_mlflow.*).

Uses Playwright with the installed Microsoft Edge (no browser download):
    pip install playwright==1.58.0
    python report/mlflow_screenshots.py

Writes report/figures/mlflow_*.png. Run ids are read from the DVC outputs (run_info.json), so the
screenshots always show the runs of the current commit.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import quote

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
BASE = "http://127.0.0.1:5000"
EXPERIMENT_ID = "1"
NO_SIDEBAR = {"x": 200, "y": 0, "width": 1500, "height": 860}


def run_id(model: str) -> str:
    return json.loads((ROOT / "models" / model / "run_info.json").read_text())["mlflow_run_id"]


def runs_url(search: str, order_by: str) -> str:
    return (
        f"{BASE}/#/experiments/{EXPERIMENT_ID}/runs?workflowType=machine_learning"
        f"&searchFilter={quote(search)}&orderByKey={quote(order_by)}&orderByAsc=false"
        "&startTime=ALL&lifecycleFilter=Active&modelVersionFilter=All+Runs&datasetsFilter=W10%3D"
    )


def close_assistant(page: Page) -> None:
    """Close the MLflow Assistant side panel if it is open (it opens on a fresh profile)."""
    close = page.get_by_role("button", name="Close", exact=True)
    if close.count():
        close.first.click()
        page.wait_for_timeout(600)


def set_columns(page: Page, uncheck: list[str], check: list[str]) -> None:
    page.get_by_role("button", name="Columns", exact=True).click()
    page.wait_for_timeout(800)
    search = page.get_by_placeholder("Search columns")
    for name, wanted in [(n, False) for n in uncheck] + [(n, True) for n in check]:
        search.fill(name)
        page.wait_for_timeout(400)
        # The selector is a tree; a node's class says whether its checkbox is checked
        title = page.locator(
            ".du-bois-light-tree-title", has_text=re.compile(rf"^{re.escape(name)}$")
        )
        node = page.locator(".du-bois-light-tree-treenode", has=title).first
        if not node.count():
            print("column not found:", name)
            continue
        checked = "checkbox-checked" in (node.get_attribute("class") or "")
        if checked != wanted:
            node.locator(".du-bois-light-tree-checkbox").click()
            page.wait_for_timeout(300)
    page.keyboard.press("Escape")
    page.wait_for_timeout(800)


def shot(page: Page, name: str, clip: dict | None = None) -> None:
    path = OUT / name
    page.screenshot(path=str(path), clip=clip)
    print("wrote", path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1700, "height": 860}, device_scale_factor=1.25)
        # Start with the assistant panel closed and the model-training (not GenAI) view
        page.add_init_script(
            "localStorage.setItem('mlflow.assistant.panelOpen_v1', 'false');"
            "localStorage.setItem('mlflow.assistant.fab.autoOpenedOnFirstLoad_v1', 'true');"
        )

        # 1. Runs of the Logistic Regression, best selection score first, with lineage tags
        page.goto(runs_url("attributes.run_name = 'logreg'", "metrics.`cv_accuracy`"))
        page.wait_for_timeout(4000)
        close_assistant(page)
        set_columns(
            page,
            uncheck=["Dataset", "Source", "Models"],
            check=[
                "cv_accuracy",
                "accuracy",
                "model.C",
                "features.ngram_max",
                "preprocess.normalizer",
                "dvc_exp_name",
                "git_commit",
                "git_dirty",
                "data_raw_md5",
            ],
        )
        shot(page, "mlflow_runs_logreg.png", clip={"x": 0, "y": 0, "width": 1700, "height": 680})

        # 2. One run: overview with parameters, metrics and lineage tags
        page.goto(
            f"{BASE}/#/experiments/{EXPERIMENT_ID}/runs/{run_id('logreg')}?workflowType=machine_learning"
        )
        page.wait_for_timeout(4000)
        close_assistant(page)
        shot(page, "mlflow_run_logreg.png", clip=NO_SIDEBAR)

        # 3. Its artifacts: the confusion matrix
        page.goto(
            f"{BASE}/#/experiments/{EXPERIMENT_ID}/runs/{run_id('logreg')}/artifacts/"
            "plots/confusion_matrix.png"
        )
        page.wait_for_timeout(4000)
        close_assistant(page)
        shot(page, "mlflow_artifacts_logreg.png", clip=NO_SIDEBAR)

        # 4. The LSTM run: per-epoch metrics
        page.goto(f"{BASE}/#/experiments/{EXPERIMENT_ID}/runs/{run_id('lstm')}/model-metrics")
        page.wait_for_timeout(5000)
        close_assistant(page)
        page.get_by_placeholder("Search metric charts").fill("epoch_")
        page.wait_for_timeout(2500)
        shot(page, "mlflow_lstm_epochs.png", clip=NO_SIDEBAR)

        browser.close()


if __name__ == "__main__":
    main()
