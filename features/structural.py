"""
features/structural.py — Questionnaire-routing ("skip pattern") features.

The INS questionnaire routes respondents through modules according to age / sex / status.
E.g. in the training data the functional-limitation module (PC1*, HA1*, IN15) is applicable
for 0% of brackets 0-8 and 100% of brackets 9-15, and the reproductive-health module (NT*, IN20-28)
is only applicable to younger women.  Those module flags are near-deterministic age signals.
"""
import pandas as pd
from .base import BaseTransformer

MODULE_PROBES = {
    "MOD_ELDER": "PC1A",          # functional limitations for older people
    "MOD_ELDER_HA": "HA1A",
    "MOD_REPRO": "NT1",           # women of reproductive age
    "MOD_PREGNANCY": "NT3",
    "MOD_CONTRACEPTION": "IN21",
    "MOD_EMPLOYED": "FT_PT",
    "MOD_SMOKER": "IN44",
    "MOD_EX_SMOKER": "IN45",
    "MOD_EVER_SMOKER": "IN47",
    "MOD_ALCOHOL_RECENT": "AL2",
    "MOD_INFORMAL_CARE": "IC2",
    "MOD_ABSENCE": "IN14",
    "MOD_MAMMO": "PA7_NAC",
    "MOD_IMMIGRANT": "IN2",
    "MOD_WALK_AID": "IN10",
}


ELDER_MODULE_COLS = ["PC1A", "PC1B", "PC1C", "PC1D", "PC1E", "IN15",
                     "HA1A", "HA1B", "HA1C", "HA1D", "HA1E", "HA1F", "HA1G"]


def _applicable(s: pd.Series) -> pd.Series:
    """A question was *asked* unless routing marked it "Não aplicável".  A non-response
    ("Sem resposta" -> NaN after cleaning) still means the respondent was routed into it."""
    return (s != "Não aplicável").astype(int)


class SurveyRoutingTransformer(BaseTransformer):
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        new = {}
        for name, col in MODULE_PROBES.items():
            if col in X.columns:
                new[name] = _applicable(X[col])
        elder_cols = [c for c in ELDER_MODULE_COLS if c in X.columns]
        if elder_cols:
            # module-level gate: robust to item non-response on any single question
            new["MOD_ELDER"] = (X[elder_cols] != "Não aplicável").any(axis=1).astype(int)
        if "MOD_ELDER" in new and "MOD_REPRO" in new:
            # 0 = neither, 1 = reproductive module, 2 = elder module (3 = both: boundary bracket)
            new["MOD_AGE_GATE"] = new["MOD_ELDER"] * 2 + new["MOD_REPRO"]
        if "SEX" in X.columns and "MOD_REPRO" in new:
            female = (X["SEX"] == "Mulher").astype(int)
            new["FEMALE"] = female
            # women outside the reproductive module are older than its upper age limit
            new["FEMALE_NO_REPRO"] = female * (1 - new["MOD_REPRO"])
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
