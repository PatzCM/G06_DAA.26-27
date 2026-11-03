"""
features/ordinal.py — Maps ordered Portuguese survey scales to numeric ranks.

A column is mapped to a scale family when (almost) all of its non-missing, applicable answers
belong to that family's vocabulary.  Detection happens in fit() (train fold only).
"""
from typing import Dict, List
import numpy as np
import pandas as pd
from .base import BaseTransformer

SCALES: Dict[str, Dict[str, float]] = {
    "yes_no": {"Não": 0, "Sim": 1},
    "difficulty": {"Nenhuma dificuldade": 0, "Alguma dificuldade": 1, "Muita dificuldade": 2,
                   "Não consegue de todo": 3, "Não consegue": 3},
    "health": {"Muito bom": 0, "Bom": 1, "Razoável": 2, "Mau": 3, "Muito mau": 4},
    "limitation": {"Nada limitado": 0, "Limitado mas não severamente": 1, "Severamente limitado": 2},
    "phq": {"Nunca": 0, "Vários dias": 1, "Mais do que metade dos dias": 2, "Quase todos os dias": 3},
    "food_freq": {"Nunca": 0, "Menos de uma vez por semana": 1, "1 a 3 vezes por semana": 2,
                  "4 a 6 vezes por semana": 3, "Uma vez ou mais por dia": 4},
    "agreement": {"Totalmente em desacordo": 0, "Em desacordo": 1, "Mais ou menos em desacordo": 2,
                  "Nem de acordo nem em desacordo": 3, "Mais ou menos de acordo": 4,
                  "De acordo": 5, "Totalmente de acordo": 6},
    "pain": {"Nenhuma": 0, "Muito ligeira": 1, "Ligeira": 2, "Moderada": 3, "Intensa": 4,
             "Muito intensa": 5},
    "pain_interf": {"Nada": 0, "Um pouco": 1, "De forma moderada": 2, "Bastante": 3,
                    "De forma extrema": 4},
    # recency of preventive exams: larger = longer ago
    "recency": {"Nos últimos 12 meses": 0, "Há menos de 12 meses": 0, "Há menos de 6 meses": 0,
                "6 a menos de 12 meses": 0.5, "Entre 1 ano e menos de 2 anos": 1,
                "Entre 2 anos e menos de 3 anos": 2, "Entre 1 ano e menos de 3 anos": 1.5,
                "Entre 3 anos e menos de 5 anos": 3.5, "Entre 1 ano e menos de 5 anos": 2.5,
                "3 anos ou mais": 4, "5 anos ou mais": 6, "Entre 5 anos e menos de 10 anos": 7,
                "10 anos ou mais": 12, "Há 12 meses ou mais": 2, "Nunca": 20},
    "alcohol": {"Nunca consumiu, ou só ocasionalmente para provar": 0,
                "Não consumiu nos últimos 12 meses, por ter deixado de consumir álcool": 0.5,
                "Menos de uma vez por mês": 1, "Uma vez por mês": 2, "2 a 3 dias por mês": 3,
                "1 a 2 dias por semana": 4, "3 a 4 dias por semana": 5, "5 a 6 dias por semana": 6,
                "Todos os dias ou quase todos os dias": 7},
    "days": {"Em nenhum dos dias": 0, "1 dia": 1, "2 dias": 2, "3 dias": 3, "4 dias": 4},
    "drinks": {"0 bebidas por dia": 0, "1 bebida por dia": 1, "2 bebidas por dia": 2,
               "3 bebidas por dia": 3, "4 a 5 bebidas por dia": 4.5, "6 a 9 bebidas por dia": 7.5,
               "10 a 15 bebidas por dia": 12.5, "16 ou mais bebidas por dia": 16},
    "duration": {"10 a 29 minutos": 20, "30 a 59 minutos": 45, "1 hora a menos de 2 horas": 90,
                 "2 horas a menos de 3 horas": 150, "3 horas ou mais": 200},
    "social": {"Nenhuma": 0, "1 ou 2": 1, "3 a 5": 2, "6 ou mais": 3},
    "ease": {"Muito difícil": 0, "Difícil": 1, "Possível": 2, "Fácil": 3, "Muito fácil": 4},
    "smoking": {"Não fuma": 0, "Já fumou, mas atualmente não fuma": 1, "Fuma ocasionalmente": 2,
                "Fuma diariamente": 3},
    "income": {"1º quintil": 0, "2º quintil": 1, "3º quintil": 2, "4º quintil": 3, "5º quintil": 4},
    "education": {"Nenhum nível completado": 0, "Básico 1º e 2º ciclo": 1, "Básico 3º ciclo": 2,
                  "Secundário": 3, "Pós secundário": 4, "C.T.Superior Profissional": 5,
                  "Bacharelato ou licenciatura 1º ciclo": 6,
                  "Licenciatura pré-bolonha ou mestrado 2º ciclo": 7, "Doutoramento": 8},
    "urban": {"Áreas pouco povoadas": 0, "Áreas mediamente povoadas": 1, "Áreas densamente povoadas": 2},
    "years_band": {"Há menos de 10 anos": 0, "Entre 10 anos e menos de 20 anos": 1,
                   "20 anos ou mais": 2},
}

IGNORE_VALUES = {"Não aplicável"}


class OrdinalScaleTransformer(BaseTransformer):
    """Adds `<col>_ORD` numeric rank columns for every column matching a known ordered scale."""

    def __init__(self, min_coverage: float = 0.97):
        self.min_coverage = min_coverage
        self.col_scale: Dict[str, str] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        self.col_scale = {}
        for col in X.select_dtypes(include=["object", "string"]).columns:
            s = X[col].dropna()
            s = s[~s.isin(IGNORE_VALUES)]
            if len(s) == 0:
                continue
            best, best_cov = None, 0.0
            for name, vocab in SCALES.items():
                cov = s.isin(vocab.keys()).mean()
                if cov > best_cov:
                    best, best_cov = name, cov
            if best_cov >= self.min_coverage and s.nunique() >= 2:
                self.col_scale[col] = best
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        new = {}
        for col, scale in self.col_scale.items():
            if col in X.columns:
                new[f"{col}_ORD"] = X[col].map(SCALES[scale]).astype(float)
        if not new:
            return X.copy()
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
