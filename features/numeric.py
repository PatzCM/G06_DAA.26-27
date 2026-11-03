"""
features/numeric.py — Recovers numbers hidden inside survey strings.

Handles:
  * plain numeric strings ("44.0", "2006.0")
  * censored top codes (">=7", ">= 25", "53 ou mais", "33 ou mais")
  * HHMM durations ("0200" -> 120 minutes) used by the physical-activity block (PE7, PE9)
  * YYYYMM / YYYY dates (PA1) -> months before the interview
  * interval codes ("1-7", "31-180", ">= 181") -> interval midpoint
and computes anthropometrics (height, weight, BMI).
"""
import re
from typing import Dict, List
import numpy as np
import pandas as pd
from .base import BaseTransformer

_NUM_RE = re.compile(r"^\s*(?:>=|>|<=|<)?\s*(-?\d+(?:[.,]\d+)?)\s*(?:ou mais|ou menos|\+)?\s*$")
_RANGE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*$")
_HHMM_RE = re.compile(r"^\d{4}$")


def parse_number(v) -> float:
    """Parse a single survey cell into a float (NaN when not numeric)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v)
    m = _NUM_RE.match(s)
    if m:
        return float(m.group(1).replace(",", "."))
    m = _RANGE_RE.match(s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2.0
    return np.nan


def parse_hhmm(v) -> float:
    s = str(v)
    if _HHMM_RE.match(s):
        return int(s[:2]) * 60 + int(s[2:])
    return np.nan


class NumericFeatureTransformer(BaseTransformer):
    """Detects (at fit time) which object columns are predominantly numeric and parses them."""

    HHMM_COLS = ("PE7", "PE9")
    DATE_COLS = ("PA1",)
    SKIP = ("BM1", "BM2")

    def __init__(self, threshold_numeric_ratio: float = 0.5, min_count: int = 30):
        self.threshold = threshold_numeric_ratio
        self.min_count = min_count
        self.numeric_cols: List[str] = []
        self.sex_stats_: Dict[str, tuple] = {}
        self.global_hw_stats_: tuple = (165.0, 10.0, 26.0, 4.5)

    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        self.numeric_cols = []
        for col in X.select_dtypes(include=["object", "string"]).columns:
            if col in self.SKIP or col in self.HHMM_COLS or col in self.DATE_COLS:
                continue
            s = X[col].dropna()
            s = s[s != "Não aplicável"]
            if len(s) < self.min_count:
                continue
            parsed = s.map(parse_number)
            if parsed.notna().mean() >= self.threshold:
                self.numeric_cols.append(col)

        if "BM1" in X.columns and "BM2" in X.columns:
            h = pd.to_numeric(X["BM1"], errors="coerce")
            w = pd.to_numeric(X["BM2"], errors="coerce")
            h = h.where((h > 100) & (h < 230))
            w = w.where((w > 25) & (w < 250))
            bmi = w / ((h / 100.0) ** 2)
            gh_m, gh_s = float(h.mean()), float(max(h.std(), 1e-4))
            gbmi_m, gbmi_s = float(bmi.mean()), float(max(bmi.std(), 1e-4))
            self.global_hw_stats_ = (gh_m, gh_s, gbmi_m, gbmi_s)
            self.sex_stats_ = {}
            if "SEX" in X.columns:
                for sx in X["SEX"].dropna().unique():
                    m = (X["SEX"] == sx)
                    hm, hs = float(h[m].mean()), float(max(h[m].std(), 1e-4))
                    bm, bs = float(bmi[m].mean()), float(max(bmi[m].std(), 1e-4))
                    self.sex_stats_[str(sx)] = (hm, hs, bm, bs)

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        new: Dict[str, pd.Series] = {}
        parsed_cache: Dict[str, pd.Series] = {}

        for col in self.numeric_cols:
            if col in X.columns:
                parsed_val = X[col].map(parse_number).astype(float)
                parsed_cache[col] = parsed_val
                new[f"{col}_NUM"] = parsed_val
        for col in self.HHMM_COLS:
            if col in X.columns:
                mins = X[col].map(parse_hhmm).astype(float)
                parsed_cache[col] = mins
                new[f"{col}_MIN"] = mins
                new[f"{col}_MINS"] = mins
        if "PA1" in X.columns:
            ref = X.get("REFYEAR", pd.Series(2019, index=X.index)).astype(float) * 12 + \
                X.get("REFMONTH", pd.Series(11, index=X.index)).astype(float)
            raw = X["PA1"].astype(str)
            yyyymm = pd.to_numeric(raw.where(raw.str.fullmatch(r"\d{6}")), errors="coerce")
            yyyy = pd.to_numeric(raw.where(raw.str.fullmatch(r"\d{4}")), errors="coerce")
            months = (yyyymm // 100) * 12 + (yyyymm % 100)
            months = months.fillna(yyyy * 12 + 6)
            m_ago = ref - months
            m_ago[raw == "Há mais de 1 ano"] = 18
            m_ago[raw == "Nunca"] = 999
            new["PA1_MONTHS_AGO"] = m_ago

        # Motherhood & Childbirth chronology
        in24 = parsed_cache.get("IN24", pd.Series(np.nan, index=X.index))
        ref_yr = pd.to_numeric(X.get("REFYEAR", 2019.0), errors="coerce").fillna(2019.0)
        child_age = (ref_yr - in24).astype(float)
        new["YOUNGEST_CHILD_AGE"] = child_age
        new["EST_MOTHER_AGE_FROM_CHILD"] = child_age + 30.0

        # Smoking chronology
        in45 = parsed_cache.get("IN45", pd.Series(np.nan, index=X.index))
        in47 = parsed_cache.get("IN47", pd.Series(np.nan, index=X.index))
        new["EX_SMOKER_DURATION"] = (in45 - in47).astype(float)
        if "SK2" in parsed_cache:
            new["SK2_LOG"] = np.log1p(np.maximum(0.0, parsed_cache["SK2"])).astype(float)

        # Migration chronology
        in2 = parsed_cache.get("IN2", pd.Series(np.nan, index=X.index))
        in3 = parsed_cache.get("IN3", pd.Series(np.nan, index=X.index))
        in4 = parsed_cache.get("IN4", pd.Series(np.nan, index=X.index))
        new["MIGRATION_SUM_IN2_IN3"] = (in2.fillna(0.0) + in3.fillna(0.0)).where(
            in2.notna() | in3.notna(), np.nan
        ).astype(float)

        # Physical lower bound on respondent's age in years
        min_age_arr = np.zeros(len(X), dtype=float)
        for s in [in2, in3, in4, in45, in47]:
            min_age_arr = np.maximum(min_age_arr, s.fillna(0.0).values.astype(float))
        min_age_arr = np.maximum(min_age_arr, (child_age.fillna(-99.0).values + 15.0).astype(float))
        new["MIN_IMPLIED_AGE_YRS"] = np.where(min_age_arr > 0, min_age_arr, np.nan).astype(float)

        # Anthropometrics & sex-standardized Z-scores
        if "BM1" in X.columns and "BM2" in X.columns:
            h = X["BM1"].map(parse_number).astype(float)
            w = X["BM2"].map(parse_number).astype(float)
            h = h.where((h > 100) & (h < 230))
            w = w.where((w > 25) & (w < 250))
            bmi = w / ((h / 100.0) ** 2)
            new["HEIGHT"] = h
            new["WEIGHT"] = w
            new["BMI"] = bmi
            new["WEIGHT_HEIGHT_RATIO"] = (w / h).astype(float)

            gh_m, gh_s, gbmi_m, gbmi_s = self.global_hw_stats_
            h_z = (h - gh_m) / gh_s
            bmi_z = (bmi - gbmi_m) / gbmi_s
            if "SEX" in X.columns and self.sex_stats_:
                h_z_vals = h_z.values.copy()
                bmi_z_vals = bmi_z.values.copy()
                sx_vals = X["SEX"].astype(str).values
                for sx, (hm, hs, bm, bs) in self.sex_stats_.items():
                    m = (sx_vals == sx)
                    h_z_vals[m] = (h.values[m] - hm) / hs
                    bmi_z_vals[m] = (bmi.values[m] - bm) / bs
                new["HEIGHT_Z_SEX"] = h_z_vals.astype(float)
                new["BMI_Z_SEX"] = bmi_z_vals.astype(float)
            else:
                new["HEIGHT_Z_SEX"] = h_z.astype(float)
                new["BMI_Z_SEX"] = bmi_z.astype(float)
            X = X.drop(columns=["BM1", "BM2"])

        # Out-of-pocket health expenditures (IN55, IN56, IN57, IN59)
        spend_cols = [c for c in ["IN55", "IN56", "IN57", "IN59"] if c in parsed_cache]
        if spend_cols:
            tot_spend = np.zeros(len(X), dtype=float)
            cnt_spend = np.zeros(len(X), dtype=float)
            for c in spend_cols:
                v = np.maximum(0.0, parsed_cache[c].fillna(0.0).values.astype(float))
                new[f"{c}_LOG"] = np.where(parsed_cache[c].notna(), np.log1p(v), np.nan).astype(float)
                tot_spend += v
                cnt_spend += parsed_cache[c].notna().values.astype(float)
            new["TOTAL_SPEND_LOG"] = np.log1p(tot_spend).astype(float)
            new["SPEND_CATEGORIES_CNT"] = cnt_spend

        # Physical activity weekly composite
        if "PE2" in parsed_cache and "PE6" in parsed_cache:
            new["ACTIVE_DAYS_SUM"] = (
                parsed_cache["PE2"].fillna(0.0)
                + parsed_cache.get("PE4", pd.Series(0.0, index=X.index)).fillna(0.0)
                + parsed_cache["PE6"].fillna(0.0)
                + parsed_cache.get("PE8", pd.Series(0.0, index=X.index)).fillna(0.0)
            ).astype(float)

        if new:
            X = pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
        return X
