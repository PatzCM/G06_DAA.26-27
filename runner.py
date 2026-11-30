"""
runner.py — Validation-only run: leak-free stratified 5-fold CV report of the full architecture.
(Also writes submission.csv as a by-product.)  Equivalent to `python main.py`.
"""
import runtime  # noqa: F401
from pipeline.train import run


def run_training_pipeline(profile: str = "fast") -> float:
    """Convenience helper for automated evaluation scripts, returning honest OOF Macro F1."""
    report = run(profile=profile)
    return float(report["oof_macro_f1_final"])


if __name__ == "__main__":
    report = run(profile="full")
    print("\nCV summary:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in report.items()})
