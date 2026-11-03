"""
features/pipeline.py — Orchestrates cleaning + domain feature transformers sequentially.

All stateful steps learn their state in fit() only, so the pipeline is instantiated and fitted
inside every cross-validation fold (see ensemble/cv.py).
"""
from typing import List
import pandas as pd
from .base import BaseTransformer
from .skip_logic import SkipLogicFeatureTransformer
from .numeric import NumericFeatureTransformer
from .ordinal import OrdinalScaleTransformer
from .structural import SurveyRoutingTransformer
from .health import HealthFeatureTransformer
from .demographics import DemographicFeatureTransformer
from data.cleaning import clean_survey_nulls, non_response_counts


class FeaturePipeline(BaseTransformer):
    def __init__(self, transformers: List[BaseTransformer] = None):
        self.transformers = transformers or [
            SkipLogicFeatureTransformer(),
            NumericFeatureTransformer(),
            OrdinalScaleTransformer(),
            SurveyRoutingTransformer(),
            DemographicFeatureTransformer(),
            HealthFeatureTransformer(),
        ]

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        counts = non_response_counts(X)
        return pd.concat([clean_survey_nulls(X), counts], axis=1)

    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        X_curr = self._prepare(X)
        for t in self.transformers:
            X_curr = t.fit(X_curr, y).transform(X_curr)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_curr = self._prepare(X)
        for t in self.transformers:
            X_curr = t.transform(X_curr)
        return X_curr

    def fit_transform(self, X: pd.DataFrame, y: pd.Series = None) -> pd.DataFrame:
        X_curr = self._prepare(X)
        for t in self.transformers:
            X_curr = t.fit(X_curr, y).transform(X_curr)
        return X_curr
