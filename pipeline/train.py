"""
pipeline/train.py — End-to-end: leak-free CV -> ordinal ensemble -> Macro-F1 decision -> submission.

Flow
----
1. Load raw train / test.
2. FoldCache: for each stratified fold, FeaturePipeline + TargetOrderedEncoder are fitted on the
   training part only and applied to the validation part and the test set.
3. Every base model in the profile is trained per fold -> out-of-fold (OOF) predictions for the
   train rows and fold-averaged predictions for the test rows.
4. Ensemble = arithmetic mean of the ordinal models' class probabilities.
5. GuardedDecision picks the Macro-F1 decision rule (argmax / label-free expected-F1 plug-in /
   ordinal-regression prior / class biases) by honest (parameter-free or cross-fitted) OOF score.
6. Diagnostics + submission.csv (RowId, AGE_RANGE).
"""
import json
import time
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from config import cfg
from data.loader import load_train_data, load_test_data
from data.feasibility import compute_feasible_mask
from ensemble.cv import FoldCache, run_oof
from decision import GuardedDecision, fast_macro_f1
from evaluation.metrics import print_classification_summary
from evaluation.diagnostics import analyze_bracket_confusion
from .model_zoo import MODEL_ZOO, PROFILES


def _artifact(name: str, split: str):
    return cfg.ARTIFACT_DIR / f"{split}_{name}.npy"


def run(profile: str = "full", models: Optional[List[str]] = None, reuse: bool = False,
        n_splits: int = cfg.N_SPLITS, output: Optional[str] = None) -> Dict[str, float]:
    t0 = time.time()
    cfg.ARTIFACT_DIR.mkdir(exist_ok=True)
    names = models or PROFILES[profile]

    print(">>> 1. Loading data")
    X, y, raw_train = load_train_data()
    X_test, raw_test = load_test_data()
    y_np = y.values

    oof: Dict[str, np.ndarray] = {}
    test: Dict[str, np.ndarray] = {}
    todo = [n for n in names if not (reuse and _artifact(n, "oof").exists() and _artifact(n, "test").exists())]
    for n in set(names) - set(todo):
        oof[n], test[n] = np.load(_artifact(n, "oof")), np.load(_artifact(n, "test"))
        print(f"[Reuse] {n}: OOF Macro F1 = {_score(y_np, oof[n], MODEL_ZOO[n].kind):.4f}")

    if todo:
        print(f">>> 2. Building leak-free fold matrices ({n_splits} stratified folds)")
        cache = FoldCache(X, y, X_test, n_splits=n_splits)
        print(">>> 3. Training base models out-of-fold")
        for n in todo:
            spec = MODEL_ZOO[n]
            o, t = run_oof(cache, spec.factory, n, n_outputs=cfg.N_CLASSES if spec.kind == "proba" else 1)
            oof[n], test[n] = o, t
            np.save(_artifact(n, "oof"), o); np.save(_artifact(n, "test"), t)
            print(f"    {n:14s} OOF Macro F1 = {_score(y_np, o, spec.kind):.4f}  [{time.time()-t0:.0f}s]")

    print(">>> 4. Ensembling ordinal probability models")
    members = [n for n in names if MODEL_ZOO[n].kind == "proba" and MODEL_ZOO[n].in_ensemble]
    if not members:
        members = [n for n in names if MODEL_ZOO[n].kind == "proba"]
    w = np.array([MODEL_ZOO[n].weight for n in members], dtype=float)
    w /= w.sum()
    P_oof = np.tensordot(w, np.stack([oof[n] for n in members]), axes=1)
    P_test = np.tensordot(w, np.stack([test[n] for n in members]), axes=1)
    regs = [n for n in names if MODEL_ZOO[n].kind == "reg"]
    r_oof = np.mean([oof[n][:, 0] for n in regs], axis=0) if regs else None
    r_test = np.mean([test[n][:, 0] for n in regs], axis=0) if regs else None
    print(f"    members: {dict(zip(members, np.round(w, 3)))}")
    print(f"    ensemble argmax OOF Macro F1 = {fast_macro_f1(y_np, P_oof.argmax(1)):.4f}")

    print(">>> 5. Macro-F1 decision layer (rules validated on honest OOF predictions)")
    mask_oof = compute_feasible_mask(raw_train)
    decision = GuardedDecision().fit(P_oof, y_np, r_oof, mask=mask_oof)
    oof_pred = decision.honest_oof_predict(P_oof, y_np, r_oof, mask=mask_oof)

    print(">>> 6. Validation report (stratified 5-fold OOF, decision cross-fitted)")
    print_classification_summary(y, oof_pred)
    analyze_bracket_confusion(y, oof_pred)

    print(">>> 7. Predicting test set and writing submission")
    mask_test = compute_feasible_mask(raw_test)
    test_pred = decision.predict(P_test, r_test, mask=mask_test)
    infeasible_cnt = int((~mask_test[np.arange(len(raw_test)), test_pred]).sum())
    if infeasible_cnt != 0:
        raise AssertionError(f"Found {infeasible_cnt} structurally infeasible test predictions!")
    print(f"[Feasibility] 100% verified: {infeasible_cnt} impossible bracket violations on test set.")

    sub = pd.DataFrame({"RowId": raw_test.index, "AGE_RANGE": test_pred.astype(int)})
    out_path = cfg.SUBMISSION_DIR / (output or cfg.SUBMISSION_FILE)
    sub.to_csv(out_path, index=False)
    print(f"[Done] {out_path}  rows={len(sub)}  total time {time.time()-t0:.0f}s")
    print("       test prediction distribution:", np.bincount(test_pred, minlength=cfg.N_CLASSES).tolist())

    report = {"oof_macro_f1_argmax": fast_macro_f1(y_np, P_oof.argmax(1)),
              "oof_macro_f1_final": fast_macro_f1(y_np, oof_pred), **decision.report,
              "members": members}
    (cfg.ARTIFACT_DIR / "cv_report.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def _score(y, out, kind):
    if kind == "reg":
        return fast_macro_f1(y, np.clip(np.rint(out[:, 0]), 0, cfg.N_CLASSES - 1).astype(int))
    return fast_macro_f1(y, out.argmax(1))
