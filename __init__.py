"""
mu2e-tranad: CRV DQM anomaly detection

A modular pipeline for CRV detector anomaly detection using multiple statistical
and machine learning approaches (Z-Score, PCA, TranAD).

Subpackages:
  reading/    - Fetch a DQM source from the DQM MCP server, drop static columns,
                load and validate the CSV (dqm_mcp, export_from_dqm, filter_from_dqm,
                ingestion)
  training/   - Feature selection and scaling, TranAD input preparation, the Z-Score,
                PCA and TranAD models, and the frozen model bundle (preprocessing,
                tranad_prep, models, tranad_model, bundle)
  analysis/   - Diagnostics and plots of the results (diagnostics, visualization)

run_pipeline.py runs reading -> training -> reports -> analysis (see README.md).
"""

# Resolved from the installed package's metadata, itself derived from the nearest
# git tag by setuptools_scm at build time (see pyproject.toml). There is no
# version literal to keep in step with the tags: releasing is `git tag`.
try:
    from importlib.metadata import version as _dist_version

    __version__ = _dist_version("mu2e-tranad")
except Exception:  # not pip-installed -- e.g. imported from a checkout via PYTHONPATH
    __version__ = "unknown (not installed as a package)"

__author__ = "Sophie"

from . import reading, training, analysis

__all__ = ["reading", "training", "analysis"]
