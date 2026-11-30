"""
features/skip_logic.py — Survey questionnaire eligibility gates, non-response counts,
and Eurostat 16-64 household activity accounting features.
"""
import numpy as np
import pandas as pd
from .base import BaseTransformer
from config import cfg
from data.feasibility import compute_feasible_mask, EMPLOYED_STR, NON_EMPLOYED_STRS


class SkipLogicFeatureTransformer(BaseTransformer):
    """
    Extracts structural age-eligibility indicators BEFORE null cleaning:
    - Row-wise counts of 'Não aplicável' vs 'Sem resposta'/'Não sabe'/NaN
    - Exact 55+ personal care gate (PC1A) and <=55 female fertility gate (NT1)
    - Eurostat 16-64 household labor-force accounting algebra (HH_ACT, HH_INACT vs HHNBPERS)
    - Implied feasible bracket lower/upper bounds and feasible span
    """

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        new_cols = {}

        # 1. Row-wise missingness vs structural non-applicability counts
        obj_df = X.select_dtypes(include=["object", "string"])
        if obj_df.shape[1] > 0:
            vals = obj_df.values
            new_cols["CNT_NAO_APLICAVEL"] = (vals == "Não aplicável").sum(axis=1).astype(np.float32)
            sem_resp = np.isin(vals, cfg.MISSING_MARKERS) | pd.isna(obj_df).values
            new_cols["CNT_MISSING_RESP"] = sem_resp.sum(axis=1).astype(np.float32)

        # 2. Primary questionnaire age gates
        if "PC1A" in X.columns:
            older_55 = ((X["PC1A"].notna()) & (X["PC1A"] != "Não aplicável")).astype(np.float32)
            new_cols["GATE_55_PLUS"] = older_55
        if "NT1" in X.columns:
            repro_f = ((X["NT1"].notna()) & (X["NT1"] != "Não aplicável")).astype(np.float32)
            new_cols["GATE_FEMALE_LE55"] = repro_f
            if "PC1A" in X.columns and "SEX" in X.columns:
                new_cols["IS_EXACT_55_FEMALE"] = (
                    (older_55 == 1.0) & (repro_f == 1.0) & (X["SEX"] == "Mulher")
                ).astype(np.float32)

        # 3. Eurostat 16-64 household accounting algebra
        hh_tot_map = {">=7": 7.0, "6.0": 6.0, "5.0": 5.0, "4.0": 4.0, "3.0": 3.0, "2.0": 2.0, "1.0": 1.0}
        hh_kid_map = {">=3": 3.0, "2.0": 2.0, "1.0": 1.0, "0.0": 0.0}

        hh_tot = X["HHNBPERS_COD"].map(hh_tot_map).fillna(
            pd.to_numeric(X["HHNBPERS_COD"], errors="coerce")
        ) if "HHNBPERS_COD" in X.columns else pd.Series(np.nan, index=X.index)

        hh_kids = X["HHNBPERS_0_13_COD"].map(hh_kid_map).fillna(
            pd.to_numeric(X["HHNBPERS_0_13_COD"], errors="coerce")
        ) if "HHNBPERS_0_13_COD" in X.columns else pd.Series(0.0, index=X.index)

        hh_act = pd.to_numeric(X["HH_ACT"], errors="coerce") if "HH_ACT" in X.columns else pd.Series(0.0, index=X.index)
        hh_inact = pd.to_numeric(X["HH_INACT"], errors="coerce") if "HH_INACT" in X.columns else pd.Series(0.0, index=X.index)

        hh_16_64 = hh_act + hh_inact
        hh_14_plus = hh_tot - hh_kids
        hh_outside_16_64 = hh_14_plus - hh_16_64

        new_cols["HH_TOT_APPROX"] = hh_tot.astype(np.float32)
        new_cols["HH_KIDS_0_13_APPROX"] = hh_kids.astype(np.float32)
        new_cols["HH_14_PLUS_APPROX"] = hh_14_plus.astype(np.float32)
        new_cols["HH_16_64_TOTAL"] = hh_16_64.astype(np.float32)
        new_cols["HH_OUTSIDE_16_64"] = hh_outside_16_64.astype(np.float32)
        new_cols["HH_SHARE_16_64"] = (hh_16_64 / np.clip(hh_14_plus, 1.0, None)).astype(np.float32)
        new_cols["HH_ACT_RATIO"] = (hh_act / np.clip(hh_16_64, 1.0, None)).astype(np.float32)
        new_cols["HH_KIDS_RATIO"] = (hh_kids / np.clip(hh_tot, 1.0, None)).astype(np.float32)

        if "MAINSTAT" in X.columns:
            emp = (X["MAINSTAT"] == EMPLOYED_STR)
            non_emp = X["MAINSTAT"].isin(NON_EMPLOYED_STRS)
            self_out = ((hh_16_64 == 0) | (emp & (hh_act == 0)) | (non_emp & (hh_inact == 0))).astype(np.float32)
            new_cols["SELF_OUTSIDE_16_64"] = self_out
            # Remaining 16-64 members excluding self (if self is inside 16-64)
            new_cols["OTHERS_ACT_IF_EMP"] = np.where(emp, np.maximum(0.0, hh_act - 1.0), hh_act).astype(np.float32)
            new_cols["OTHERS_INACT_IF_NONEMP"] = np.where(non_emp, np.maximum(0.0, hh_inact - 1.0), hh_inact).astype(np.float32)

        # 4. Exact feasible bracket range features
        fmask = compute_feasible_mask(X)
        idx_grid = np.arange(cfg.N_CLASSES)[None, :]
        min_b = np.where(fmask, idx_grid, 99).min(axis=1)
        max_b = np.where(fmask, idx_grid, -1).max(axis=1)
        new_cols["FEASIBLE_MIN_BRACKET"] = min_b.astype(np.float32)
        new_cols["FEASIBLE_MAX_BRACKET"] = max_b.astype(np.float32)
        new_cols["FEASIBLE_MID_BRACKET"] = (0.5 * (min_b + max_b)).astype(np.float32)
        new_cols["FEASIBLE_SPAN"] = (max_b - min_b).astype(np.float32)
        new_cols["FEASIBLE_COUNT"] = fmask.sum(axis=1).astype(np.float32)

        return pd.concat([X, pd.DataFrame(new_cols, index=X.index)], axis=1)
