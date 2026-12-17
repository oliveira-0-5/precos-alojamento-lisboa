"""Models that predict the log of the nightly price."""

from lightgbm import LGBMRegressor

from lisbon_pricing.config import SEED

# Reasonable starting values, not tuned.
LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
}


def make_lightgbm(**changes: object) -> LGBMRegressor:
    params = LGBM_PARAMS | changes
    return LGBMRegressor(**params, random_state=SEED, deterministic=True, verbose=-1)
