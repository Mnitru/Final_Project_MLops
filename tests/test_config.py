"""The Hydra configuration composes for every model, and the values the stages need are there."""

import pytest
from hydra import compose, initialize_config_dir

from bbc.models import build_classifier


@pytest.fixture
def compose_cfg(root):
    def _compose(overrides=()):
        with initialize_config_dir(config_dir=str(root / "conf"), version_base=None):
            return compose(config_name="config", overrides=list(overrides))

    return _compose


@pytest.mark.parametrize("model", ["logreg", "naive_bayes", "lstm", "bert"])
def test_every_model_config_composes(compose_cfg, model):
    cfg = compose_cfg([f"model={model}"])
    assert cfg.model.name == model
    assert cfg.seed == 42
    assert cfg.data.test_size == 0.25


def test_command_line_override(compose_cfg):
    cfg = compose_cfg(["model=logreg", "model.C=8", "preprocess.normalizer=stem"])
    assert cfg.model.C == 8
    assert cfg.preprocess.normalizer == "stem"


@pytest.mark.parametrize("model", ["logreg", "naive_bayes"])
def test_sklearn_models_are_built_from_config(compose_cfg, model):
    cfg = compose_cfg([f"model={model}"])
    clf = build_classifier(cfg.model, cfg.seed)
    assert hasattr(clf, "fit") and hasattr(clf, "predict")


def test_unknown_estimator_is_rejected(compose_cfg):
    cfg = compose_cfg(["model=logreg", "model.estimator=svm"])
    with pytest.raises(ValueError):
        build_classifier(cfg.model, 0)
