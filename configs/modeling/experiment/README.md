# Experiments

Add named experiment configurations here to record reproducible combinations
of configuration overrides. An experiment should apply settings at the global
level, for example:

```yaml
# @package _global_
defaults:
  - override /model: random_forest
  - _self_

training:
  max_epochs: 100
```
