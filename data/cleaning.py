"""
data/cleaning.py — Normalises survey strings and separates structural vs. random missingness.

* "Não aplicável" is produced by questionnaire routing (many modules are age-gated, e.g. the
  functional-limitation module PC/HA only exists for the oldest brackets, the reproductive-health
  module NT/IN20-28 only for younger women).  It is therefore *information*, not noise, and is
  kept as an explicit category.
* "Sem resposta", "Não sabe", "NR" ... are true non-responses -> NaN.
"""
from typing import List, Optional
import numpy as np
import pandas as pd
from config import cfg


def clean_survey_nulls(df: pd.DataFrame, custom_nulls: Optional[List[str]] = None,
                       keep_structural: bool = True) -> pd.DataFrame:
    """Strip whitespace and convert non-response markers into NaN."""
    df = df.copy()
    markers = list(custom_nulls or cfg.NON_RESPONSE_MARKERS)
    if not keep_structural:
        markers.append(cfg.STRUCTURAL_NA)
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in obj_cols:
        s = df[c].astype("object")
        mask = s.notna()
        s.loc[mask] = s.loc[mask].astype(str).str.strip()
        df[c] = s.where(~s.isin(markers), np.nan)
    return df


def non_response_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level counts of non-response vs. structural not-applicable answers (on raw data)."""
    obj = df.select_dtypes(include=["object", "string"])
    vals = obj.astype(str)
    out = pd.DataFrame(index=df.index)
    out["N_NOT_APPLICABLE"] = (vals == cfg.STRUCTURAL_NA).sum(axis=1)
    out["N_NO_ANSWER"] = vals.isin(cfg.NON_RESPONSE_MARKERS).sum(axis=1)
    out["N_DONT_KNOW"] = (vals == "Não sabe").sum(axis=1)
    return out
