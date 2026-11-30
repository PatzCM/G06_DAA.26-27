"""
features/demographics.py — Life-stage, household, education and labour-status signals.
"""
import numpy as np
import pandas as pd
from .base import BaseTransformer


def _num(X, col):
    return X[col] if col in X.columns else pd.Series(np.nan, index=X.index)


class DemographicFeatureTransformer(BaseTransformer):
    RETIRED = "Reformado, com reforma antecipada ou cessou a atividade"
    STUDENT = "Aluno, estudante, ou em estágio curricular"
    EMPLOYED = "Tem um emprego ou trabalho (inc. trabalhador familiar não remunerado e em estágio profissional)"
    UNEMPLOYED = "Desempregado"
    DOMESTIC = "Ocupa-se de tarefas domésticas"
    DISABLED = "Incapacitado permanente para o trabalho"

    HATLEVEL_MAP = {
        "Nenhum nível completado": 0,
        "Básico 1º e 2º ciclo": 1,
        "Básico 3º ciclo": 2,
        "Secundário": 3,
        "Pós secundário": 4,
        "C.T.Superior Profissional": 5,
        "Bacharelato ou licenciatura 1º ciclo": 6,
        "Licenciatura pré-bolonha ou mestrado 2º ciclo": 7,
        "Doutoramento": 8,
    }

    HHINCOME_MAP = {
        "1º quintil": 0,
        "2º quintil": 1,
        "3º quintil": 2,
        "4º quintil": 3,
        "5º quintil": 4,
    }

    DEG_URB_MAP = {
        "Áreas pouco povoadas": 0,
        "Áreas mediamente povoadas": 1,
        "Áreas densamente povoadas": 2,
    }

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        new = {}
        refyear = _num(X, "REFYEAR").astype(float)
        mainstat = X.get("MAINSTAT", pd.Series("", index=X.index))
        marst = X.get("MARSTALEGAL", pd.Series("", index=X.index))
        hhtype = X.get("HHTYPE", pd.Series("", index=X.index))
        partners = X.get("PARTNERS", pd.Series("", index=X.index))

        # Ordered socio-economic scales
        edu_s = X["HATLEVEL"].map(self.HATLEVEL_MAP).fillna(-1).astype(float) if "HATLEVEL" in X.columns else pd.Series(-1.0, index=X.index)
        inc_s = X["HHINCOME"].map(self.HHINCOME_MAP).fillna(-1).astype(float) if "HHINCOME" in X.columns else pd.Series(-1.0, index=X.index)
        new["HATLEVEL_ORDERED"] = edu_s
        new["HHINCOME_ORDERED"] = inc_s
        if "DEG_URB" in X.columns:
            new["DEG_URB_ORDERED"] = X["DEG_URB"].map(self.DEG_URB_MAP).fillna(-1).astype(float)
        new["EDU_MINUS_INCOME"] = (edu_s - inc_s).astype(float)

        # Life-stage and employment statuses
        is_retired = (mainstat == self.RETIRED).astype(int)
        is_student = (mainstat == self.STUDENT).astype(int)
        is_employed = (mainstat == self.EMPLOYED).astype(int)
        is_unemp = (mainstat == self.UNEMPLOYED).astype(int)
        is_domestic = (mainstat == self.DOMESTIC).astype(int)
        is_disabled = (mainstat == self.DISABLED).astype(int)

        new["IS_RETIRED"] = is_retired
        new["IS_STUDENT"] = is_student
        new["IS_EMPLOYED"] = is_employed
        new["IS_UNEMPLOYED"] = is_unemp
        new["IS_DOMESTIC"] = is_domestic
        new["IS_DISABLED"] = is_disabled

        # Student by education tier interactions (Zone A disambiguation)
        new["STUDENT_X_BASICO3"] = is_student * (edu_s <= 2).astype(int)
        new["STUDENT_X_SECUNDARIO"] = is_student * (edu_s == 3).astype(int)
        new["STUDENT_X_HIGHER_ED"] = is_student * (edu_s >= 4).astype(int)

        # Marital & cohabitation signals
        widowed = (marst == "Viúvo").astype(int)
        single = (marst == "Solteiro").astype(int)
        married = (marst == "Casado").astype(int)
        divorced = (marst == "Divorciado").astype(int)
        cohab = (partners != "Sem relação de conjugalidade").astype(int)

        new["IS_WIDOWED"] = widowed
        new["IS_SINGLE"] = single
        new["IS_MARRIED"] = married
        new["IS_DIVORCED"] = divorced
        new["RETIRED_WIDOWED"] = is_retired * widowed
        new["SINGLE_COHABITING"] = single * cohab
        new["DIVORCED_COHABITING"] = divorced * cohab

        # Household type indicators
        new["HAS_ADULT_CHILDREN"] = hhtype.isin([
            "Casal com todos os filhos >= 25 anos", "Pai ou mãe com todos os filhos >= 25 anos"]).astype(int)
        new["HAS_YOUNG_CHILDREN_TYPE"] = hhtype.isin([
            "Casal com pelo menos um filho < 25 anos", "Pai ou mãe com pelo menos um filho < 25 anos"]).astype(int)
        new["COUPLE_WITH_KIDS"] = hhtype.str.startswith("Casal com").astype(int)
        new["SINGLE_PARENT_KIDS"] = hhtype.str.startswith("Pai ou mãe com").astype(int)
        new["COUPLE_NO_KIDS"] = (hhtype == "Casal sem filhos").astype(int)
        new["IS_UNIPESSOAL"] = (hhtype == "Indivíduo isolado").astype(int)

        # Household roster line number role interactions (MEMBER_IDX)
        if "MEMBER_IDX" in X.columns:
            m_str = X["MEMBER_IDX"].astype(str)
            new["INTER_HHTYPE_ROLE"] = hhtype.astype(str) + "__M" + m_str
            if "HHNBPERS_0_13_COD" in X.columns:
                has_k = (X["HHNBPERS_0_13_COD"] != "0.0").astype(int).astype(str)
                new["INTER_HHTYPE_ROLE_KIDS"] = new["INTER_HHTYPE_ROLE"] + "__K" + has_k
        if "MAINSTAT" in X.columns and "HATLEVEL" in X.columns:
            new["INTER_MAINSTAT_EDU"] = X["MAINSTAT"].astype(str) + "__" + X["HATLEVEL"].astype(str)
        if "MARSTALEGAL" in X.columns and "SEX" in X.columns:
            new["INTER_MARITAL_SEX"] = X["MARSTALEGAL"].astype(str) + "__" + X["SEX"].astype(str)

        edu = _num(X, "HATLEVEL_ORD")
        new["STUDENT_x_EDU"] = new["IS_STUDENT"] * (edu + 1)

        # Reproductive history: year of last birth -> years since
        if "IN24_NUM" in X.columns:
            new["YEARS_SINCE_LAST_BIRTH"] = refyear - X["IN24_NUM"]

        # Smoking history: start age, cigarettes, quitting
        start = _num(X, "IN47_NUM")
        quit_ = _num(X, "IN45_NUM")
        new["SMOKE_START_AGE"] = start
        new["EX_SMOKE_MINUS_START"] = quit_ - start

        # Household structure
        hh = _num(X, "HHNBPERS_COD_NUM")
        kids = _num(X, "HHNBPERS_0_13_COD_NUM")
        act = _num(X, "HH_ACT").astype(float)
        inact = _num(X, "HH_INACT").astype(float)
        new["HH_ADULTS"] = hh - kids
        # HH_ACT / HH_INACT count household members of *working age* only (Eurostat convention).
        # Whether the respondent is among them is a near-deterministic age signal:
        # if every member aged 14+ is counted, the respondent is working-age (brackets <= 10);
        # if nobody is counted, the respondent is outside that range (bracket >= 11 or a minor).
        wa = act + inact
        new["HH_WA_COUNT"] = wa
        new["HH_NON_WA_ADULTS"] = (hh - kids) - wa
        new["HH_ALL_ADULTS_WA"] = ((hh - kids) - wa == 0).astype(int)
        new["HH_NO_WA"] = (wa == 0).astype(int)
        active = mainstat.isin([
            "Tem um emprego ou trabalho (inc. trabalhador familiar não remunerado e em estágio profissional)",
            "Desempregado"])
        slot = np.where(active, act, inact)
        new["RESP_WA_SLOT_EMPTY"] = (slot == 0).astype(int)
        new["RESP_WA_STATUS"] = np.select(
            [new["HH_ALL_ADULTS_WA"] == 1, new["HH_NO_WA"] == 1, new["RESP_WA_SLOT_EMPTY"] == 1],
            [2, 0, 1], default=3)
        new["HH_INACT_RATIO"] = inact / (act + inact).replace(0, np.nan)
        new["HH_ACT_PER_PERSON"] = act / hh.replace(0, np.nan)
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)
