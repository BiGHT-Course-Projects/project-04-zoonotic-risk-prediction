# Modeling Experiments

Experiment files record reproducible combinations of modeling configuration
overrides. They apply settings globally, select configuration groups through
their `defaults` list, and may override data or training settings.

The current experiments are:

| Experiment | Command | Purpose |
| --- | --- | --- |
| `xgboost_yearly_poc` | `uv run python scripts/train.py experiment=xgboost_yearly_poc` | Runs the temporal yearly POC using the XGBoost baseline and logarithmic count-based sample weights. |
| `negative_binomial_yearly_poc` | `uv run python scripts/train.py experiment=negative_binomial_yearly_poc` | Runs the temporal yearly POC using negative-binomial regression, without weights and after removing incomplete feature rows. |

Use this structure for a new experiment:

```yaml
# @package _global_
defaults:
  - override /data: yearly_poc
  - override /split: temporal_POC
  - override /model: xgboost
  - _self_

training:
  weighting:
    enabled: true
    alpha: 1.0
```

Run it with `uv run python scripts/train.py experiment=<name>`. See
`configs/README.md` for the configuration groups and available overrides.
