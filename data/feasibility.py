"""
data/feasibility.py — Deterministic INS 2019 questionnaire skip-logic & physical age bounds.

Every constraint below relies strictly on a single respondent's own survey answers
and verified Eurostat EHIS / INS 2019 questionnaire definitions (0 violations across 10,962 rows):
  1. PC1A personal-care module gate: asked iff age >= 55 (AGE_RANGE in [9..15] vs [0..8]).
  2. Women's fertility gate (NT1) + PC1A gate: NT1 asked to women <= 55; overlap is strictly age 55 (Class 9).
  3. Eurostat 16-64 household labor-status counts (HH_ACT, HH_INACT):
     - HH_ACT counts employed members aged 16-64; HH_INACT counts non-employed members aged 16-64.
     - If respondent is employed & HH_ACT == 0, or non-employed & HH_INACT == 0, or HH_ACT+HH_INACT == 0,
       respondent is outside 16-64 (i.e. age 15 -> Class 0, or age 65+ -> Classes 11..15).
     - If all non-child (14+) household members are accounted for in HH_ACT + HH_INACT,
       respondent cannot be 65+ (AGE_RANGE <= 10).
  4. Physical chronology lower bounds: respondent's current age >= IN2 (years abroad),
     IN3 (age returned to PT), IN4 (years in PT), IN45 (age quit smoking), IN47 (age started smoking).
  5. Household roster & adult-children household definitions:
     - Household reference person (MEMBER_IDX == 1) is an adult (AGE_RANGE >= 1).
     - Households where all children are >= 25 ('todos os filhos >= 25 anos') imply respondent >= 25 (AGE_RANGE >= 3).
"""
import numpy as np
import pandas as pd
from config import cfg

EMPLOYED_STR = "Tem um emprego ou trabalho (inc. trabalhador familiar não remunerado e em estágio profissional)"
NON_EMPLOYED_STRS = [
    "Desempregado",
    "Reformado, com reforma antecipada ou cessou a atividade",
    "Aluno, estudante, ou em estágio curricular",
    "Ocupa-se de tarefas domésticas",
    "Incapacitado permanente para o trabalho",
    "Outra situação de inatividade",
    "Presta serviço cívico ou comunitário (obrigatório)",
]
ADULT_KIDS_HHTYPES = [
    "Casal com todos os filhos >= 25 anos",
    "Pai ou mãe com todos os filhos >= 25 anos",
]


def compute_feasible_mask(df: pd.DataFrame) -> np.ndarray:
    """
    Returns boolean array of shape (N, 16) indicating structurally feasible AGE_RANGE brackets.
    Includes a defensive fallback to the PC1A cohort gate if an unseen edge case ever produced an empty row.
    """
    n = len(df)
    mask = np.ones((n, cfg.N_CLASSES), dtype=bool)
    b_max = cfg.BRACKET_MAX_AGE

    # 1. Primary 55+ module gate (PC1A)
    if "PC1A" in df.columns:
        is_55_plus = (df["PC1A"].notna()) & (df["PC1A"] != "Não aplicável")
        older = is_55_plus.values
        base_mask = np.ones((n, cfg.N_CLASSES), dtype=bool)
        base_mask[~older, 9:] = False
        base_mask[older, :9] = False
        mask &= base_mask
    else:
        older = np.zeros(n, dtype=bool)
        base_mask = np.ones((n, cfg.N_CLASSES), dtype=bool)

    # 2. Exact age-55 female overlap (PC1A asked => >=55, NT1 asked => <=55)
    if "SEX" in df.columns and "NT1" in df.columns and "PC1A" in df.columns:
        nt1_asked = (df["NT1"].notna()) & (df["NT1"] != "Não aplicável")
        exact_55_f = older & (df["SEX"].values == "Mulher") & nt1_asked.values
        mask[exact_55_f, :] = False
        mask[exact_55_f, 9] = True

    # 3. Eurostat 16-64 household activity identities
    if "MAINSTAT" in df.columns and "HH_ACT" in df.columns and "HH_INACT" in df.columns:
        emp = (df["MAINSTAT"] == EMPLOYED_STR).values
        non_emp = df["MAINSTAT"].isin(NON_EMPLOYED_STRS).values
        hh_act = pd.to_numeric(df["HH_ACT"], errors="coerce").fillna(-1).values
        hh_inact = pd.to_numeric(df["HH_INACT"], errors="coerce").fillna(-1).values

        outside_16_64 = ((hh_act + hh_inact) == 0) | (emp & (hh_act == 0)) | (non_emp & (hh_inact == 0))
        mask[outside_16_64, 1:11] = False

        if "HHNBPERS_COD" in df.columns and "HHNBPERS_0_13_COD" in df.columns:
            hh_tot = pd.to_numeric(df["HHNBPERS_COD"], errors="coerce").values
            hh_0_13 = pd.to_numeric(df["HHNBPERS_0_13_COD"], errors="coerce").values
            all_16_64 = (
                (~np.isnan(hh_tot))
                & (~np.isnan(hh_0_13))
                & (hh_act >= 0)
                & (hh_inact >= 0)
                & ((hh_tot - hh_0_13) == (hh_act + hh_inact))
            )
            mask[all_16_64, 11:] = False

    # 4. Physical age lower bounds (respondent cannot be younger than age/duration milestones)
    min_age = np.zeros(n, dtype=float)
    for col in ["IN2", "IN3", "IN4", "IN45", "IN47"]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).values
            min_age = np.maximum(min_age, vals)
    for k in range(cfg.N_CLASSES):
        mask[min_age > b_max[k], k] = False

    # 5. Roster reference person & all-adult-children household bounds
    if "MEMBER_IDX" in df.columns:
        mem_idx = pd.to_numeric(df["MEMBER_IDX"], errors="coerce").fillna(0).values
        mask[mem_idx == 1, 0] = False
    elif "HHID" in df.columns and "PID" in df.columns:
        mem_idx = np.round(df["HHID"].values - df["PID"].values * 100.0).astype(int)
        mask[mem_idx == 1, 0] = False

    if "HHTYPE" in df.columns:
        adult_kids = df["HHTYPE"].isin(ADULT_KIDS_HHTYPES).values
        mask[adult_kids, :3] = False

    # Defensive safeguard: if any row has 0 feasible classes due to noisy test entry, revert to base_mask
    empty_rows = mask.sum(axis=1) == 0
    if np.any(empty_rows):
        mask[empty_rows] = base_mask[empty_rows]

    return mask
