"""Resolve explicitly paired UI model artifacts for each forecast horizon."""

import re
from pathlib import Path

from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CATALOG_PATH = PROJECT_ROOT / "configs/modeling/ui_runs.yaml"


def configured_run(horizon: int, kind: str = "point") -> Path | None:
    """Return the configured local point/quantile run when its artifacts exist."""
    if kind not in {"point", "quantile"}:
        raise ValueError("Model kind must be point or quantile")
    if not CATALOG_PATH.is_file():
        return None
    catalog = OmegaConf.to_container(OmegaConf.load(CATALOG_PATH), resolve=True)
    runs = catalog.get("runs") if isinstance(catalog, dict) else None
    if not isinstance(runs, dict):
        raise TypeError("UI model catalog must contain a runs mapping")
    entry = runs.get(horizon)
    relative = entry.get(kind) if isinstance(entry, dict) else None
    if not isinstance(relative, str):
        return None
    path = PROJECT_ROOT / relative
    return path if (path / "model.joblib").is_file() else None


def run_horizon(run: Path) -> int:
    """Read the training horizon from its feature dataset name; legacy runs use h1."""
    config = OmegaConf.load(run / ".hydra/config.yaml")
    source = str(OmegaConf.select(config, "data.input_path", default=""))
    match = re.search(r"_h([123])_", Path(source).name)
    return int(match.group(1)) if match else 1
