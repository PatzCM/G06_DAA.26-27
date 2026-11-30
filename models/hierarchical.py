"""
models/hierarchical.py — Gate-aware hierarchical topology.

The INS routing makes the elder module (PC1*/HA1*) applicable *iff* AGE_RANGE >= 9 (verified:
0 exceptions in 10,962 training rows).  Level 1 of the hierarchy is therefore a deterministic
gate, and level 2 consists of two specialists:
    young specialist : brackets 0..8   (9 classes)
    elder specialist : brackets 9..15  (7 classes)
Each specialist re-ranks the categorical codes by its *own* group-specific mean target (fit on
the training fold only), so answers are ordered by age *within* the relevant population, and
spends its whole capacity on the fine-grained distinctions inside the group.

The gate flag is computed at module level (any elder-module item not "Não aplicável"), so item
non-response cannot mis-route a respondent.  Categorical column names for re-ranking are passed
through DataFrame.attrs["cat_cols"] by ensemble/cv.py.
"""
from typing import Callable, Dict, List, Optional
import numpy as np
import pandas as pd
from .base import BaseModelWrapper
from config import cfg

GATE_COL = "MOD_ELDER"
SPLIT_AT = 9


class GroupTargetRanker:
    """Re-ranks integer-coded categorical columns by within-group mean target."""

    def __init__(self, cols: List[str], smoothing: float = 20.0):
        self.cols, self.smoothing = cols, smoothing
        self.maps: Dict[str, Dict[float, float]] = {}

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        y = pd.Series(np.asarray(y, float), index=X.index)
        prior = y.mean()
        for c in self.cols:
            st = y.groupby(X[c]).agg(["sum", "count"])
            sm = (st["sum"] + prior * self.smoothing) / (st["count"] + self.smoothing)
            self.maps[c] = sm.rank(method="dense").to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        new = {f"{c}_GRK": X[c].map(self.maps[c]).astype(float) for c in self.cols}
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


class GatedHierarchicalModel(BaseModelWrapper):
    def __init__(self, young_factory: Callable, elder_factory: Optional[Callable] = None,
                 group_rerank: bool = True, max_rerank_cols: int = 400):
        self.young_factory = young_factory
        self.elder_factory = elder_factory or young_factory
        self.group_rerank = group_rerank
        self.max_rerank_cols = max_rerank_cols
        self.models: Dict[str, BaseModelWrapper] = {}
        self.rankers: Dict[str, GroupTargetRanker] = {}
        self.prior_elder = 0.5

    def _gate(self, X: pd.DataFrame) -> np.ndarray:
        return X[GATE_COL].values.astype(int) if GATE_COL in X.columns else np.zeros(len(X), int)

    def fit(self, X_train: pd.DataFrame, y_train, eval_set=None):
        y = np.asarray(y_train)
        g = self._gate(X_train)
        self.prior_elder = g.mean()
        cats = list(X_train.attrs.get("cat_cols", []))[: self.max_rerank_cols]
        for name, mask, offset, factory in (("young", g == 0, 0, self.young_factory),
                                            ("elder", g == 1, SPLIT_AT, self.elder_factory)):
            Xg, yg = X_train[mask], y[mask] - offset
            if self.group_rerank and cats:
                self.rankers[name] = GroupTargetRanker(cats).fit(Xg, yg)
                Xg = self.rankers[name].transform(Xg)
            self.models[name] = factory(n_classes=int(yg.max()) + 1).fit(Xg, yg)
        return self

    def _sub(self, name, X):
        Xg = self.rankers[name].transform(X) if name in self.rankers else X
        return self.models[name].predict_proba(Xg)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        g = self._gate(X)
        P = np.zeros((len(X), cfg.N_CLASSES))
        Py, Pe = self._sub("young", X), self._sub("elder", X)
        P[:, :SPLIT_AT] = Py[:, :SPLIT_AT] * (1 - g)[:, None]
        P[:, SPLIT_AT:] = Pe * g[:, None]
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)
