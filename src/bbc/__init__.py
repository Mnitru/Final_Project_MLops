"""Reusable code of the BBC news classification chain.

The scripts in src/ (validate, prepare, features, train, evaluate, quality_gate) are the DVC
stages; they read their parameters from conf/ with Hydra and import this package.
"""

__version__ = "1.0.0"
