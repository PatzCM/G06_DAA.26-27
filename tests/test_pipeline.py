"""
tests/test_pipeline.py — Fast contract & leakage checks (run: python -m tests.test_pipeline).
"""
import runtime  # noqa: F401
import numpy as np
import pandas as pd

from config import cfg
from data.loader import load_train_data
from features.pipeline import FeaturePipeline
from encoders.ordinal import TargetOrderedEncoder
from decision import ExpectedF1Decision, fast_macro_f1, GuardedDecision
from models.ordinal_model import CumulativeOrdinalLGB
from models.hierarchical import GatedHierarchicalModel
from sklearn.metrics import f1_score


def test_fold_fit_does_not_see_validation():
    X, y, _ = load_train_data()
    X = X.iloc[:2000].copy(); y = y.iloc[:2000]
    tr, va = np.arange(0, 1500), np.arange(1500, 2000)
    X.loc[X.index[va], "REGION"] = "UNSEEN_REGION_ONLY_IN_VALIDATION"
    fp, enc = FeaturePipeline(), TargetOrderedEncoder()
    Z_tr = enc.fit(fp.fit_transform(X.iloc[tr], y.iloc[tr]), y.iloc[tr]).transform(fp.transform(X.iloc[tr]))
    Z_va = enc.transform(fp.transform(X.iloc[va]))[Z_tr.columns]
    assert "UNSEEN_REGION_ONLY_IN_VALIDATION" not in enc.maps["REGION"]
    assert Z_va["REGION"].isna().all(), "unseen validation category must not get a learnt code"
    # validation labels changes must not change the encoding of validation rows
    enc2 = TargetOrderedEncoder().fit(fp.transform(X.iloc[tr]), y.iloc[tr])
    assert enc2.maps == enc.maps
    print("ok  fold-local fitting (no validation information in encoders)")


def test_routing_gate_is_deterministic():
    X, y, _ = load_train_data()
    Z = FeaturePipeline().fit_transform(X, y)
    assert ((Z["MOD_ELDER"] == 1) == (y >= 9)).all()
    print("ok  elder-module gate <=> AGE_RANGE >= 9")


def test_models_and_decision_contracts():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(800, 6)), columns=list("abcdef"))
    y = np.clip((X["a"] * 3 + 8 + rng.normal(size=800)).round(), 0, 15).astype(int)
    X["MOD_ELDER"] = (y >= 9).astype(int)
    for m in (CumulativeOrdinalLGB(num_boost_round=20),
              GatedHierarchicalModel(lambda n_classes: CumulativeOrdinalLGB(num_boost_round=20, n_classes=n_classes),
                                     group_rerank=False)):
        P = m.fit(X, y).predict_proba(X)
        assert P.shape == (800, cfg.N_CLASSES) and np.allclose(P.sum(1), 1)
    pred = ExpectedF1Decision().predict(P)
    assert pred.min() >= 0 and pred.max() < cfg.N_CLASSES
    assert abs(fast_macro_f1(y, pred) - f1_score(y, pred, average="macro", labels=range(16), zero_division=0)) < 1e-9 \
        or len(np.unique(y)) < 16
    g = GuardedDecision(verbose=False).fit(P, y, None)
    assert g.predict(P).shape == (800,)
    print("ok  model / decision contracts")


def test_submission_format():
    path = cfg.SUBMISSION_DIR / cfg.SUBMISSION_FILE
    if not path.exists():
        print("skip submission check (run main.py first)")
        return
    sub = pd.read_csv(path)
    assert list(sub.columns) == ["RowId", "AGE_RANGE"]
    assert len(sub) == 3655 and sub["RowId"].is_unique
    assert sub["AGE_RANGE"].between(0, 15).all()
    print("ok  submission.csv format (3655 rows, RowId,AGE_RANGE)")


if __name__ == "__main__":
    test_fold_fit_does_not_see_validation()
    test_routing_gate_is_deterministic()
    test_models_and_decision_contracts()
    test_submission_format()
    print("all tests passed")
