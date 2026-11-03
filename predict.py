"""
predict.py — Generate submission.csv, reusing cached OOF/test predictions in ./artifacts when present.
"""
import runtime  # noqa: F401
from pipeline.train import run

if __name__ == "__main__":
    run(profile="full", reuse=True)
