"""Serve the map and read prediction data directly from training runs."""

import argparse
import json
import math
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import polars as pl
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "train"


def available_runs():
    return {
        str(p.parent.relative_to(RUNS)): p
        for p in sorted(RUNS.glob("*/*/predictions.parquet"), reverse=True)
        if not p.is_symlink() and p.resolve().is_relative_to(RUNS.resolve())
    }


def read_run(path):
    frame = pl.read_parquet(path)
    if not {"nuts_id", "year"}.issubset(frame.columns):
        raise ValueError("Predictions need nuts_id and year columns")
    config_path = path.parent / ".hydra" / "config.yaml"
    model = "Unknown model"
    if config_path.exists():
        config = OmegaConf.load(config_path)
        model = str(OmegaConf.select(config, "model._target_", default=model)).rsplit(
            ".", 1
        )[-1]
    case_column = next(
        (c for c in ("predicted_cases", "prediction") if c in frame.columns), None
    )
    rows = []
    seen = set()
    for row in frame.to_dicts():
        key = (row["nuts_id"], row["year"])
        if key in seen:
            raise ValueError("Duplicate region/year in training output")
        seen.add(key)
        result = {
            "nuts_id": row["nuts_id"],
            "year": row["year"],
            "partition": row.get("partition"),
        }
        for name, column in (
            ("target", "target"),
            ("risk_score", "risk_score"),
            ("predicted_cases", case_column),
        ):
            value = row.get(column) if column else None
            if value is not None:
                value = float(value)
                if (
                    not math.isfinite(value)
                    or (name != "predicted_cases" and value < 0)
                    or (name == "risk_score" and value > 1)
                ):
                    raise ValueError(f"Invalid {name} in training output")
            result[name] = value
        rows.append(result)
    return {"model": model, "rows": rows}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT / "frontend"), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        if not url.path.startswith("/api/"):
            return super().do_GET()
        try:
            runs = available_runs()
            if url.path == "/api/runs":
                result = {"runs": list(runs)}
            elif url.path == "/api/run":
                run_id = parse_qs(url.query).get("id", [""])[0]
                if run_id not in runs:
                    self.send_error(404, "Training run not found")
                    return
                result = read_run(runs[run_id])
            else:
                self.send_error(404)
                return
            body = json.dumps(result, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (ValueError, OSError, pl.exceptions.PolarsError) as error:
            self.send_error(422, str(error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=4173)
    args = parser.parse_args()
    print(f"Map: http://127.0.0.1:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
