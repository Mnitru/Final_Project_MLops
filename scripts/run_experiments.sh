#!/usr/bin/env bash
# Experiment grid, run with `dvc exp run` one at a time from the committed state (HEAD).
# Each run changes only the parameters given with -S, so DVC reruns only the stages that
# read them; results are then compared with `dvc exp show` and in the MLflow UI.
# Choose on the model-selection scores (cv_accuracy for TF-IDF models, val_accuracy for the
# LSTM), not on the test accuracy.
#
#   bash scripts/run_experiments.sh 2>&1 | tee report/evidence/11_experiments.log
#   bash scripts/run_experiments.sh round2     # only the second round
set -uo pipefail

reset_workspace() {
  # Back to the committed parameters and outputs before the next experiment
  git checkout -- conf dvc.lock metrics reports/validation.json
  dvc checkout -q
}

exp() {
  local name=$1; shift
  echo "=== experiment $name: $*"
  reset_workspace
  dvc exp run -n "$name" "$@" || echo "!!! experiment $name failed"
}

round1() {
  # Logistic regression: inverse regularisation strength C (baseline C=2)
  exp logreg-C0.5  -S conf/model/logreg.yaml:C=0.5
  exp logreg-C8    -S conf/model/logreg.yaml:C=8
  exp logreg-C32   -S conf/model/logreg.yaml:C=32
  exp logreg-C128  -S conf/model/logreg.yaml:C=128

  # Multinomial Naive Bayes: additive smoothing alpha (baseline alpha=1.0)
  exp nb-alpha0.003 -S conf/model/naive_bayes.yaml:alpha=0.003
  exp nb-alpha0.01 -S conf/model/naive_bayes.yaml:alpha=0.01
  exp nb-alpha0.05 -S conf/model/naive_bayes.yaml:alpha=0.05
  exp nb-alpha0.3  -S conf/model/naive_bayes.yaml:alpha=0.3

  # LSTM: 2 x 2 grid on hidden_size and max_len (baseline hidden_size=128, max_len=400)
  exp lstm-h64-len400  -S conf/model/lstm.yaml:hidden_size=64
  exp lstm-h128-len200 -S conf/model/lstm.yaml:max_len=200
  exp lstm-h64-len200  -S conf/model/lstm.yaml:hidden_size=64 -S conf/model/lstm.yaml:max_len=200

  # Preprocessing (baseline: lemmatisation) -> prepare and every later stage rerun
  exp prep-stem -S conf/preprocess/default.yaml:normalizer=stem
  exp prep-none -S conf/preprocess/default.yaml:normalizer=none

  # Features (baseline: unigrams + bigrams) -> features and the TF-IDF models rerun
  exp feat-unigrams -S conf/features/tfidf.yaml:ngram_max=1
}

round2() {
  # Second round, from the results of the first one (chosen on CV / validation scores):
  # C=32 and alpha=0.05 (one-standard-error rule), then the same with unigrams, which had the
  # best CV score of the feature experiments; and the LSTM at the size of the original script.
  exp best-bigrams  -S conf/model/logreg.yaml:C=32 -S conf/model/naive_bayes.yaml:alpha=0.05
  exp best-unigrams -S conf/model/logreg.yaml:C=32 -S conf/model/naive_bayes.yaml:alpha=0.05 \
                    -S conf/features/tfidf.yaml:ngram_max=1
  exp lstm-reference-size -S conf/model/lstm.yaml:embedding_dim=256 \
                          -S conf/model/lstm.yaml:hidden_size=300 -S conf/model/lstm.yaml:max_len=768
}

case "${1:-all}" in
  round1) round1 ;;
  round2) round2 ;;
  *) round1; round2 ;;
esac

reset_workspace
dvc exp show --no-pager
