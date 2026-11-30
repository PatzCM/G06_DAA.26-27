"""
config.py — Centralized configuration for the INS 2019 age-bracket competition.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List
import numpy as np


@dataclass
class ProjectConfig:
    # Directory paths
    BASE_DIR: Path = Path(__file__).resolve().parent
    DATASET_DIR: Path = BASE_DIR / "datasets"
    TRAIN_PATH: Path = DATASET_DIR / "dataset_train.csv"
    TEST_PATH: Path = DATASET_DIR / "dataset_test_X.csv"
    SUBMISSION_DIR: Path = BASE_DIR
    SUBMISSION_FILE: str = "submission.csv"
    ARTIFACT_DIR: Path = BASE_DIR / "artifacts"

    # Target and metadata columns
    TARGET_COL: str = "AGE_RANGE"
    N_CLASSES: int = 16
    ID_COLS: List[str] = field(default_factory=lambda: ["PID", "HHID", "COUNTRY", "PROXY"])

    # Validation strategy
    RANDOM_SEED: int = 2026
    N_SPLITS: int = 5
    TEST_SIZE: float = 0.2
    # Test predictions from one model refitted on 100% of train (True) or the 5-fold average (False)
    REFIT_FULL: bool = os.environ.get("REFIT_FULL", "1") == "1"

    # Compute: the container is CPU-quota limited, oversubscribing threads is very slow.
    N_JOBS: int = int(os.environ.get("N_JOBS", "2"))

    # Survey markers.
    # "Não aplicável" is *structural* (questionnaire routing, often age-gated) -> kept as a category.
    STRUCTURAL_NA: str = "Não aplicável"
    # These are genuine non-responses -> treated as missing values.
    NON_RESPONSE_MARKERS: List[str] = field(default_factory=lambda: [
        "Sem resposta", "Não sabe", "NR", "recusa", "Recusa", "-1",
    ])

    @property
    def MISSING_MARKERS(self) -> List[str]:
        return self.NON_RESPONSE_MARKERS

    # Exact INS 2019 / Eurostat EHIS age bracket bounds in years:
    # 0:15-17, 1:18-19, 2:20-24, 3:25-29, ..., 8:50-54, 9:55-59, 10:60-64, 11:65-69, ..., 15:85+
    BRACKET_MIN_AGE: np.ndarray = field(
        default_factory=lambda: np.array([15, 18, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85], dtype=float)
    )
    BRACKET_MAX_AGE: np.ndarray = field(
        default_factory=lambda: np.array([17, 19, 24, 29, 34, 39, 44, 49, 54, 59, 64, 69, 74, 79, 84, 105], dtype=float)
    )
    BRACKET_MID_AGE: np.ndarray = field(
        default_factory=lambda: np.array([16.2, 18.5, 22.0, 27.0, 32.0, 37.0, 42.0, 47.0, 52.0, 57.0, 62.0, 67.0, 72.0, 77.0, 82.0, 88.5], dtype=float)
    )

    @property
    def NULL_MARKERS(self) -> List[str]:  # backwards compatibility
        return [self.STRUCTURAL_NA] + self.NON_RESPONSE_MARKERS

    # Legacy model defaults (kept for the old runner scripts)
    XGB_LEARNING_RATE: float = 0.05
    XGB_MAX_DEPTH: int = 5
    XGB_N_ESTIMATORS: int = 1000
    XGB_SUBSAMPLE: float = 0.8
    XGB_COLSAMPLE: float = 0.7

    LGB_LEARNING_RATE: float = 0.05
    LGB_NUM_LEAVES: int = 31
    LGB_N_ESTIMATORS: int = 1000


# Global singleton instance
cfg = ProjectConfig()
