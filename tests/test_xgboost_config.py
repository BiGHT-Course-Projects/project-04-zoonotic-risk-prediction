from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf
from xgboost import XGBRegressor


def test_xgboost_model_config_instantiates() -> None:
    config_path = (
        Path(__file__).parents[1] / "configs" / "modeling" / "model" / "xgboost.yaml"
    )

    model = instantiate(OmegaConf.load(config_path))

    assert isinstance(model, XGBRegressor)
    assert model.objective == "reg:squarederror"


def test_quantile_model_config_instantiates() -> None:
    config_path = (
        Path(__file__).parents[1]
        / "configs"
        / "modeling"
        / "model"
        / "xgboost_quantile.yaml"
    )
    model = instantiate(OmegaConf.load(config_path))

    assert isinstance(model, XGBRegressor)
    assert model.objective == "reg:quantileerror"
    assert list(model.get_params()["quantile_alpha"]) == [0.05, 0.5, 0.95]
