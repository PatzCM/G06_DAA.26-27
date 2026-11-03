"""
data/loader.py — Robust dataset loading with shape verification.
"""
from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
from config import cfg


def _extract_roster_and_drop_ids(raw_df: pd.DataFrame, drop_target: bool = False) -> pd.DataFrame:
    """
    Extracts household roster line number MEMBER_IDX = round(HHID - PID * 100)
    (1 = household reference person, 2 = spouse/2nd member, 3+ = child/other dependent)
    and drops raw sample identifiers so no raw ID ever enters a model.
    """
    df = raw_df.copy()
    if "HHID" in df.columns and "PID" in df.columns:
        member_idx = np.round(df["HHID"].values - df["PID"].values * 100.0).astype(int)
        df["MEMBER_IDX"] = np.clip(member_idx, 1, 10)

    drop_cols = [c for c in cfg.ID_COLS if c in df.columns]
    if drop_target and cfg.TARGET_COL in df.columns:
        drop_cols.append(cfg.TARGET_COL)

    return df.drop(columns=drop_cols)


def load_train_data(path: Optional[str] = None) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Loads raw training dataset and separates clues (X) and target (y).
    
    Returns:
        X: Feature matrix excluding target and ID columns, with MEMBER_IDX extracted.
        y: Target series (AGE_RANGE).
        raw_df: Original full dataframe (useful for row indices or raw metadata).
    """
    csv_path = path or cfg.TRAIN_PATH
    raw_df = pd.read_csv(csv_path)
    
    if cfg.TARGET_COL not in raw_df.columns:
        raise KeyError(f"Target column '{cfg.TARGET_COL}' not found in {csv_path}")
        
    y = raw_df[cfg.TARGET_COL].astype(int)
    X = _extract_roster_and_drop_ids(raw_df, drop_target=True)
    
    print(f"[DataLoader] Train loaded: {X.shape[0]} rows, {X.shape[1]} raw feature columns.")
    return X, y, raw_df


def load_test_data(path: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads raw test dataset without target column.
    
    Returns:
        X_test: Feature matrix excluding ID columns, with MEMBER_IDX extracted.
        raw_test_df: Original full test dataframe (retaining RowId index for submission).
    """
    csv_path = path or cfg.TEST_PATH
    raw_test_df = pd.read_csv(csv_path)
    X_test = _extract_roster_and_drop_ids(raw_test_df, drop_target=True)
    
    print(f"[DataLoader] Test loaded: {X_test.shape[0]} rows, {X_test.shape[1]} raw feature columns.")
    return X_test, raw_test_df

