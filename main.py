"""
main.py — Entry point.

    python main.py                 # full profile: CV report + submission.csv
    python main.py --profile fast  # quick smoke test
    python main.py --reuse         # reuse cached OOF/test predictions in ./artifacts
"""
import runtime  # noqa: F401  (must precede numpy/lightgbm imports: caps native thread pools)
import argparse
from pipeline.train import run


def parse_args():
    ap = argparse.ArgumentParser(description="INS 2019 AGE_RANGE — Macro-F1 ordinal ensemble")
    ap.add_argument("--profile", default="full", choices=["full", "fast", "all"])
    ap.add_argument("--models", default=None, help="comma separated subset of MODEL_ZOO names")
    ap.add_argument("--reuse", action="store_true", help="reuse cached OOF/test predictions")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--output", default=None, help="submission file name (default submission.csv)")
    return ap.parse_args()


if __name__ == "__main__":
    a = parse_args()
    run(profile=a.profile, models=a.models.split(",") if a.models else None, reuse=a.reuse,
        n_splits=a.folds, output=a.output)
