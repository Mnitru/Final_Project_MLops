# BBC news classification: a reproducible MLOps chain

Classify BBC news articles into 5 categories (business, entertainment, politics, sport, tech)
with TF-IDF + Logistic Regression, TF-IDF + Naive Bayes, a bidirectional LSTM and a fine-tuned
DistilBERT, and make every result reproducible and traceable:

| Tool | Role here |
|---|---|
| **Git** | code, configuration, `dvc.lock`, metrics; tags `data-v1`, `data-v2`, `baseline`, `final` |
| **Hydra** (`conf/`) | every parameter, one file per model, CLI overrides, `--multirun`; resolved config saved next to each output (`.hydra/`) |
| **DVC** | data versions, pipeline `dvc.yaml`, cache + remote for data and models, experiments (`dvc exp`) |
| **MLflow** | one run per training: parameters, metrics, per-epoch curves, plots, model; tags link the run to its Git commit and data hash |
| **Pandera** | schema of the raw data, checked by the first stage (`validate`) |

The report, [`report/report.pdf`](report/report.pdf), explains the design, the experiments and the results.

## Results (data v2, 532 test articles)

| Model | Final configuration | Selection score | Test accuracy | Macro F1 |
|---|---|---|---|---|
| DistilBERT | 512 tokens, 3 epochs, lr 5e-5 | – | **98.50 %** | 98.48 % |
| TF-IDF + Logistic Regression | unigrams, C = 32 | CV 97.80 % | 98.12 % | 98.10 % |
| TF-IDF + Naive Bayes | unigrams, alpha = 0.05 | CV 97.24 % | 96.80 % | 96.67 % |
| BiLSTM | 128/128, max pooling, 400 tokens | val 97.50 % | 95.49 % | 95.27 % |

Hyperparameters are chosen on 5-fold cross-validation (TF-IDF models) or on a validation split
(LSTM), never on the test set. DistilBERT and the Logistic Regression are not significantly
different (McNemar p = 0.73); both beat the LSTM. Quality gate: best accuracy >= 0.95, passed.

## Run it in 4 steps

Tested on Windows 11 with Python 3.12. The commands are the same on Linux/macOS except the
activation of the virtual environment.

### 1. Clone and install

```bash
git clone <repository URL> bbc-news-mlops   # or unzip the delivered bbc-news-mlops.zip
cd bbc-news-mlops
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # direct dependencies, exact versions
```

A CPU is enough for everything except retraining BERT. On Windows and macOS,
`requirements.txt` installs the CPU build of PyTorch; on Linux, PyPI's default build bundles
CUDA (several GB), so for a CPU-only machine install
`pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` first.
`requirements-lock.txt` is the full `pip freeze` of the machine that produced the results
(CUDA build of PyTorch); for a GPU, install the CUDA build afterwards, e.g.
`pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132`.

### 2. Start MLflow (or use the fallback)

```bash
# Windows PowerShell                       # Linux / macOS
.\scripts\start_mlflow.ps1                 bash scripts/start_mlflow.sh
```

The server listens on <http://127.0.0.1:5000> and keeps its runs outside the repository
(`~/mlflow-bbc`). With Docker: `docker compose up -d` (provided as an alternative, not tested on
the development machine, which has no Docker).

**No server?** Nothing to do: when `http://127.0.0.1:5000` does not answer within 2 s, every
run is logged to a local SQLite file `mlflow.db` instead (tag `tracking_fallback=true`).
Browse it with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

### 3. Get the data and models (`dvc pull`)

The DVC remote is a plain folder, delivered as `dvc-storage-bbc.zip`. Unzip it anywhere and
declare it **locally** (the path is machine-specific, so it goes to `.dvc/config.local`, which
Git ignores):

```bash
dvc remote add -d --local storage C:/path/to/dvc-storage-bbc
dvc pull
```

The remote holds both data versions and every pipeline output, **except the BERT weights**
(255 MB, see below): its predictions, metrics and plots are in the remote, so the pipeline and
the report are complete without them.

### 4. Reproduce (`dvc repro`)

```bash
dvc status           # "Data and pipelines are up to date": the pulled outputs match the code
dvc repro            # nothing to do; change a parameter in conf/ and only its stages rerun
dvc repro -f         # rerun every stage except the frozen BERT stage (about 6 minutes)
dvc metrics diff     # compare with the committed metrics: only the training times change
```

On a clean clone, `dvc repro -f` took 6 minutes with a GPU and gave the committed accuracies to
the last digit (`report/evidence/18_clean_clone_repro.txt`). On a CPU the LSTM takes about
3 minutes instead of 1 and its scores can differ slightly (other floating-point kernels). The hashes in
`dvc.lock` change after a forced rerun even when the results do not: each model folder records
its new MLflow run id, and Hydra writes the absolute path of the checkout into
`.hydra/hydra.yaml` (see the report, chapter 7).

## What is where

```
conf/                      Hydra configuration (all parameters)
  config.yaml              seed, paths, split, cross-validation, MLflow, evaluate, quality gate
  preprocess/default.yaml  cleaning and normalisation (lemma | stem | none)
  features/tfidf.yaml      n-grams and TF-IDF
  model/*.yaml             logreg, naive_bayes, lstm, bert
src/                       one script per stage (validate, prepare, features, train, evaluate,
                           quality_gate) + the bbc package (text, schema, models, lstm, bert, tracking)
dvc.yaml / dvc.lock        the pipeline and the hashes of its last run
data/raw/*.dvc             pointer to the raw data version (the data itself is in DVC)
metrics/                   metrics of the last run (JSON, in Git)
models/ plots/ reports/    pipeline outputs (in DVC)
scripts/                   MLflow server, data v2, broken-data demo, experiment grid, trace_run.py
tests/                     pytest (text cleaning, schema, tracking, config, LSTM)
report/                    report (HTML source, PDF), figures, scripts and command evidence
legacy/                    the two inherited scripts, unchanged, for reference
```

## Pipeline

```
data/raw/bbc-text.csv.dvc -> validate -> prepare -> features -> train@logreg ------\
                                           |                 -> train@naive_bayes --> evaluate -> quality_gate
                                           |-------------------> train@lstm -------/
                                           \-------------------> train_bert (frozen)/
```

Each stage lists in `dvc.yaml` its code, its inputs and the Hydra keys it reads (`params`), so
changing a value reruns only the stages that use it. `dvc dag` draws the graph.

- `validate` stops the pipeline if the raw data breaks the Pandera schema (unknown label, empty
  text, missing value): try `python scripts/break_data.py` then `dvc repro` (the script says how
  to restore the data afterwards).
- `quality_gate` fails if the best accuracy is below `quality_gate.min_accuracy` (0.95).
- **BERT** is a separate stage, run once and then frozen (`frozen: true` in `dvc.yaml`): about
  3 minutes on an RTX 4060 (70 s of training), about 45 minutes on an 8-thread CPU. Its weights
  are logged to MLflow and kept in `artifacts/bert`, not in Git nor in the DVC remote. To
  retrain it: `dvc unfreeze train_bert && dvc repro train_bert`.

## Data versions

| Git tag | Data | Articles |
|---|---|---|
| `data-v1` | original `bbc-text.csv` | 2,225 (99 duplicated texts) |
| `data-v2` | duplicated texts removed (`scripts/make_data_v2.py`) | 2,126 |

```bash
git checkout baseline && dvc checkout    # data v1 and the results of the baseline on it
git checkout main && dvc checkout        # back to data v2
dvc metrics diff baseline b562ae2        # same code, data v1 -> v2
```

## Experiments

```bash
dvc exp run -n logreg-C8 -S conf/model/logreg.yaml:C=8    # one experiment
bash scripts/run_experiments.sh                           # the grid of the report (round1, round2)
dvc exp show --only-changed                               # compare them (also in the MLflow UI)
python src/train.py -m model=naive_bayes model.alpha=0.01,0.1,1   # Hydra multirun, outside DVC
```

DVC stores experiments as Git refs (`refs/exps/...`), which `git clone` does not copy: they are
in the zipped repository, and from a Git server they are fetched with
`dvc exp pull origin --all-commits`.

## From an MLflow run back to its code and data

Every run carries the tags `git_commit`, `git_dirty`, `data_raw_md5`, `data_processed_md5` and,
for DVC experiments, `dvc_exp_name` and `dvc_exp_baseline`.

```bash
python scripts/trace_run.py <run_id>   # compares the run with the current checkout
git checkout <git_commit>              # or, for an experiment: git checkout <dvc_exp_baseline>
                                       #                         dvc exp apply <dvc_exp_name>
dvc checkout                           # the data and models of that state
```

## Report

```bash
python report/make_figures.py          # data, experiment and accuracy figures (needs dvc pull)
python report/terminal_shot.py ...     # command captures -> PNG (headless Edge or Chrome)
python report/mlflow_screenshots.py    # MLflow UI captures (needs the server and playwright)
python report/build_report.py          # report/report.html -> report/report.pdf
```

Raw captures of every command quoted in the report are in `report/evidence/`.

## Development

```bash
pytest                                 # unit tests
ruff check . && ruff format --check .
```
