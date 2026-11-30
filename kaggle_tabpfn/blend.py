"""
kaggle_tabpfn/blend.py — Alternate submission: 75% main ordinal ensemble + 25% ordinal TabPFN.

Run from the project root (after `python main.py` has filled ./artifacts):
    python -m kaggle_tabpfn.blend
Inputs : artifacts/test_<member>.npy          (main ensemble, written by main.py)
         kaggle_tabpfn/outputs/test_tabpfn.npy (written on Kaggle by tabpfn_kaggle.py)
Output : submissions/submission_tabpfn_blend.csv

Why it is only the *alternate* submission: cross-fitted over 25 repeated splits the blend gains
+0.0014 ± 0.0009 OOF Macro F1 (positive in 17/25), below the +0.005 bar we set for adopting a change.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import cfg                                  # noqa: E402
from data.loader import load_test_data                  # noqa: E402
from data.feasibility import compute_feasible_mask      # noqa: E402
from decision.expected_f1 import ExpectedF1Decision     # noqa: E402
from pipeline.model_zoo import MODEL_ZOO, PROFILES      # noqa: E402

TABPFN_SHARE = 0.25


def main():
    _, raw_test = load_test_data()
    mask = compute_feasible_mask(raw_test)
    members = [n for n in PROFILES["full"] if MODEL_ZOO[n].kind == "proba" and MODEL_ZOO[n].in_ensemble]
    w = np.array([MODEL_ZOO[n].weight for n in members], dtype=float)
    w /= w.sum()
    P = np.tensordot(w, np.stack([np.load(cfg.ARTIFACT_DIR / f"test_{n}.npy") for n in members]), axes=1)
    T = np.load(Path(__file__).resolve().parent / "outputs" / "test_tabpfn.npy")
    pred = ExpectedF1Decision().predict((1 - TABPFN_SHARE) * P + TABPFN_SHARE * T, mask=mask)
    assert not (~mask[np.arange(len(pred)), pred]).any(), "structurally infeasible prediction"
    out = cfg.BASE_DIR / "submissions" / "submission_tabpfn_blend.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame({"RowId": raw_test.index, "AGE_RANGE": pred.astype(int)}).to_csv(out, index=False)
    print(f"wrote {out}  rows={len(pred)}")


if __name__ == "__main__":
    main()
