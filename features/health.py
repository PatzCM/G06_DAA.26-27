"""
features/health.py — Aggregated health-status scores (chronic morbidity, functioning, mental
health, pain, medication and preventive care), all built from ordinal ranks.
"""
import numpy as np
import pandas as pd
from .base import BaseTransformer


def _sum(X, cols):
    cols = [c for c in cols if c in X.columns]
    if not cols:
        return pd.Series(np.nan, index=X.index)
    return X[cols].sum(axis=1, min_count=1)


class HealthFeatureTransformer(BaseTransformer):
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        new = {}
        cd = [c for c in X.columns if c.startswith("CD1") and c.endswith("_ORD")]
        new["CHRONIC_COUNT"] = _sum(X, cd)
        new["CHRONIC_DISEASE_COUNT"] = new["CHRONIC_COUNT"]
        cardio = [f"CD1{k}_ORD" for k in "ABCDEF"]  # asthma.. hypertension block
        new["CHRONIC_CARDIO_META"] = _sum(X, cardio)

        # Degenerative vs Atopic chronic morbidity
        deg_cols = [f"CD1{k}_ORD" for k in "BDEGHIJK" if f"CD1{k}_ORD" in X.columns]
        atopic_cols = [f"CD1{k}_ORD" for k in "AC" if f"CD1{k}_ORD" in X.columns]
        deg_sum = _sum(X, deg_cols).fillna(0.0)
        atopic_sum = _sum(X, atopic_cols).fillna(0.0)
        new["CD_DEG_MINUS_ATOPIC"] = (deg_sum - atopic_sum).astype(float)

        new["ACCIDENT_COUNT"] = _sum(X, ["AC1A_ORD", "AC1B_ORD", "AC1C_ORD"])
        pl = [c for c in X.columns if c.startswith(("PL", "IN8_", "IN9_")) and c.endswith("_ORD")]
        new["PHYS_DIFFICULTY"] = _sum(X, pl)
        new["SENSORY_DIFFICULTY"] = _sum(X, ["PL2_ORD", "PL4_ORD", "PL5_ORD"])
        new["MOBILITY_DIFFICULTY"] = _sum(X, ["PL6_ORD", "IN9_ORD", "PL7_ORD", "PL8_ORD"])
        new["ADL_DIFFICULTY"] = _sum(X, [c for c in X.columns if c.startswith(("PC1", "HA1")) and c.endswith("_ORD")])
        new["PHQ8"] = _sum(X, [c for c in X.columns if c.startswith("MH1") and c.endswith("_ORD")])
        new["PAIN_SCORE"] = _sum(X, ["PN1_ORD", "PN2_ORD"])
        new["MEDICATION_COUNT"] = _sum(X, ["MD1_ORD", "MD2_ORD", "IN63_ORD", "IN64_ORD", "IN65_ORD", "IN66_ORD"])
        new["HEALTH_BURDEN"] = (X.get("HS1_ORD", 0) + X.get("CD2_ORD", 0)) * (new["CHRONIC_COUNT"].fillna(0) + 1)
        new["GLOBAL_FRAILTY_INDEX"] = (new["PHYS_DIFFICULTY"].fillna(0) + 1.2 * new["ADL_DIFFICULTY"].fillna(0) + new["HEALTH_BURDEN"].fillna(0) * 0.1).astype(float)

        new["DIET_SCORE"] = _sum(X, ["DH1_ORD", "DH3_ORD", "IN68_ORD", "IN69_ORD", "IN70_ORD", "IN71_ORD"])
        new["DIET_YOUTH_VS_SENIOR"] = (X.get("DH6_ORD", pd.Series(1.0, index=X.index)).fillna(1.0) - X.get("DH1_ORD", pd.Series(3.0, index=X.index)).fillna(3.0)).astype(float)
        new["SCREENING_RECENCY"] = _sum(X, ["PA2_ORD", "PA3_ORD", "PA4_ORD", "PA5_ORD", "PA6_ORD"])
        new["VACCINE_FLU_RECENT"] = (X.get("PA1_MONTHS_AGO", pd.Series(999, index=X.index)) < 13).astype(int)

        # Dental markers (Braces -> Youth vs Dentures -> Elderly)
        if "IN16" in X.columns:
            new["DENTAL_ORTHODONTICS"] = (X["IN16"] == "Ortodontia").astype(float)
            new["DENTAL_PROSTHESIS"] = (X["IN16"] == "Fazer uma prótese dentária fixa ou removível").astype(float)

        # Sensory and physical aids
        if "PL1" in X.columns:
            new["WEARS_GLASSES"] = (X["PL1"] == "Sim").astype(float)
        if "PL3" in X.columns:
            new["WEARS_HEARING_AID"] = X["PL3"].isin(["Sim", "Surdo (surdez profunda)"]).astype(float)

        # Preventive cancer screening curves
        if "PA7_NAC" in X.columns:
            new["MAMMO_OLD_5YR_PLUS"] = (X["PA7_NAC"] == "5 anos ou mais").astype(float)
        if "PA8_NAC" in X.columns:
            new["PAP_OLD_5YR_PLUS"] = (X["PA8_NAC"] == "5 anos ou mais").astype(float)
            new["PAP_NEVER_FEMALE"] = (X["PA8_NAC"] == "Nunca").astype(float)
        if "PA5_NAC" in X.columns:
            screen_ever = ["Nos últimos 12 meses", "Entre 1 ano e menos de 2 anos", "Entre 2 anos e menos de 3 anos",
                           "Entre 3 anos e menos de 5 anos", "Entre 5 anos e menos de 10 anos", "10 anos ou mais"]
            new["CRC_SCREENED_EVER"] = X["PA5_NAC"].isin(screen_ever).astype(float)

        # Smoking & alcohol trajectories
        if "IN43" in X.columns:
            new["IS_EX_SMOKER"] = (X["IN43"] == "Já fumou, mas atualmente não fuma").astype(float)
            new["IS_CURR_SMOKER"] = X["IN43"].isin(["Fuma diariamente", "Fuma ocasionalmente"]).astype(float)
        if "AL1" in X.columns:
            al1_map = {
                "Todos os dias": 6.0, "5 a 6 dias por semana": 5.0, "3 a 4 dias por semana": 4.0,
                "1 a 2 dias por semana": 3.0, "2 a 3 dias por mês": 2.0, "Uma vez por mês": 1.0,
                "Menos de uma vez por mês": 0.5, "Já não bebe": 0.0, "Nunca bebeu": 0.0,
            }
            new["AL1_FREQ_ORD"] = X["AL1"].map(al1_map).astype(float)
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
