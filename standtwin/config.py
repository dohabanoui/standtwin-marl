"""Chargement de la configuration et chemins du projet."""
from __future__ import annotations

import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def path(*parts: str) -> str:
    return os.path.join(ROOT, *parts)


def load_config(cfg_path: str | None = None) -> dict:
    cfg_path = cfg_path or path("configs", "default.yaml")
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    # Optional output redirection (see set_output): environment variables are used so that the choice also
    # reaches the training sub-processes and the evaluation workers.
    out, models = os.environ.get("STANDTWIN_OUT"), os.environ.get("STANDTWIN_MODELS")
    if out:
        cfg["paths"]["results"] = out
        cfg["paths"]["models"] = os.path.join(out, "models")
    if models:
        cfg["paths"]["models"] = models
    for k, v in cfg["paths"].items():
        if not os.path.isabs(v):
            cfg["paths"][k] = path(v)
    return cfg


def add_output_args(parser):
    """Command-line options shared by all scripts that read or write results."""
    parser.add_argument("--out", default=None,
                        help="output directory (default: results/, which holds the published results). Use a new "
                             "directory, e.g. --out replication, for a clean reproduction.")
    parser.add_argument("--models", default=None,
                        help="directory of the trained policies (default: <out>/models). Use --models results/models "
                             "to evaluate the published policies without retraining.")


def set_output(args) -> None:
    """Applies --out / --models before the configuration is loaded."""
    if args.out:
        os.environ["STANDTWIN_OUT"] = args.out
    if args.models:
        os.environ["STANDTWIN_MODELS"] = args.models
