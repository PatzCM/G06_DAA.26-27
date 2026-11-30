"""
pipeline/model_zoo.py — Declarative registry of base models used by the ensemble.

Every entry is a zero-argument factory, so a *fresh* model is created inside every CV fold.
"""
from typing import Callable, Dict, NamedTuple
from models.ordinal_model import CumulativeOrdinalLGB, CumulativeOrdinalXGB, CumulativeOrdinalLinear
from models.hierarchical import GatedHierarchicalModel
from models.lightgbm_model import LightGBMModel, LightGBMOrdinalRegressor
from models.xgboost_model import XGBoostModel


class ModelSpec(NamedTuple):
    factory: Callable
    kind: str            # "proba" (16-class probabilities) or "reg" (continuous bracket score)
    in_ensemble: bool    # averaged into the final probability ensemble?
    weight: float = 1.0  # relative weight in the probability average


SLOW = dict(num_boost_round=400, learning_rate=0.025)   # tuned: +0.3-0.4 pts vs lr 0.05 / 200


def _hier(binary_factory: Callable, rerank: bool = False) -> Callable:
    return lambda: GatedHierarchicalModel(binary_factory, group_rerank=rerank)


MODEL_ZOO: Dict[str, ModelSpec] = {
    # --- ordinal (cumulative-link) views: the core of the ensemble -------------------------
    "ord_flat_s1": ModelSpec(lambda: CumulativeOrdinalLGB(seed=2026, **SLOW), "proba", True),
    "ord_flat_s2": ModelSpec(lambda: CumulativeOrdinalLGB(seed=77, feature_fraction=0.25, **SLOW), "proba", True),
    "ord_flat_l7": ModelSpec(lambda: CumulativeOrdinalLGB(num_boost_round=600, learning_rate=0.03, num_leaves=7,
                                                          seed=13), "proba", True),
    "ord_hier_s1": ModelSpec(_hier(lambda n_classes: CumulativeOrdinalLGB(seed=2026, n_classes=n_classes, **SLOW)),
                             "proba", True),
    "ord_hier_s2": ModelSpec(_hier(lambda n_classes: CumulativeOrdinalLGB(seed=91, feature_fraction=0.25,
                                                                          n_classes=n_classes, **SLOW)), "proba", True),
    "ord_hier_xgb": ModelSpec(_hier(lambda n_classes: CumulativeOrdinalXGB(num_boost_round=200, n_classes=n_classes)),
                              "proba", True),
    # linear cumulative-logit view: weight 1.5 vs six GBDT members at 1.0 -> 20% share of the blend
    "ord_linear": ModelSpec(lambda: CumulativeOrdinalLinear(C=0.01), "proba", True, 1.5),
    # --- continuous ordinal regression: candidate Gaussian prior for the decision layer -------
    "reg_lgb": ModelSpec(lambda: LightGBMOrdinalRegressor(num_boost_round=700), "reg", False),
    # --- softmax baselines (diagnostics only; they *hurt* the ordinal ensemble) ---------------
    "softmax_lgb": ModelSpec(lambda: LightGBMModel(num_boost_round=310), "proba", False),
    "softmax_xgb": ModelSpec(lambda: XGBoostModel(num_boost_round=350), "proba", False),
    "softmax_hier": ModelSpec(_hier(lambda n_classes: LightGBMModel(num_boost_round=300, n_classes=n_classes),
                                    rerank=True), "proba", False),
}

PROFILES = {
    # default competition profile (~12-15 min on 2 CPU cores)
    "full": ["ord_flat_s1", "ord_flat_s2", "ord_flat_l7", "ord_hier_s1", "ord_hier_s2", "ord_hier_xgb",
             "ord_linear", "reg_lgb"],
    # quick smoke test (~3 min)
    "fast": ["ord_hier_xgb", "reg_lgb"],
    # everything incl. softmax diagnostics
    "all": list(MODEL_ZOO),
}
