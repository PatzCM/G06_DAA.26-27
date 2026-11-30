"""
analysis/interpretable.py — Two interpretable age models split by the questionnaire's 55+ rule.

    python -m analysis.interpretable                 # socio-economic + health/lifestyle features
    python -m analysis.interpretable --health-only   # health/lifestyle features only
    python -m analysis.interpretable --skip-cv       # interpretation only (faster)

Why (professor's feedback at the checkpoint)
--------------------------------------------
The competition ensemble scores well because it reads the *questionnaire*: the 55+ module,
feasibility masks, "not applicable" counts, the 16-64 household arithmetic.  That raises the score
but does not characterise people.  Here the questionnaire rule is used ONLY to route each person
to one of two models; the models themselves only see characteristics of the person:

    gate = elder module answered (PC1*/HA1*/IN15)  ->  55+   (0 exceptions in 10,962 rows)
    model B ("young", 15-54): brackets 0..8      model A ("elder", 55+): brackets 9..15

Features (allow-list): health, chronic disease, functioning, health-care use, BMI, physical
activity, diet, tobacco, alcohol, social support + (unless --health-only) sex, education,
employment status, marital status, income, household type and size, region.
Excluded on purpose: the age-gated modules (PC*, HA*, IN10-15), reproductive module (NT*, IN20-28),
age-targeted screening (PA*), ages at events (IN2-4, IN45, IN47), the 16-64 household counts
(HH_ACT, HH_INACT), survey date, and every engineered routing/feasibility feature.

Two outputs
-----------
1. Score: per group a cumulative ordinal LightGBM (same family as the competition models),
   5-fold out-of-fold, combined by the gate into 16-class probabilities -> honest Macro F1.
2. Interpretation: per group a LightGBM regressor on age in years, explained with SHAP values
   (LightGBM's exact TreeSHAP, pred_contrib=True): each feature's contribution in YEARS.
   Fitted on all rows of the group (the honest accuracy is the CV in part 1).
"""
import runtime  # noqa: F401
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import cfg
from data.cleaning import clean_survey_nulls
from decision import ExpectedF1Decision, fast_macro_f1
from encoders.ordinal import TargetOrderedEncoder
from features.numeric import parse_hhmm, parse_number
from features.structural import ELDER_MODULE_COLS
from models.ordinal_model import CumulativeOrdinalLGB

SPLIT_AT = 9  # bracket 9 = 55-59
GROUPS = {"young": (0, SPLIT_AT), "elder": (SPLIT_AT, cfg.N_CLASSES)}
GROUP_NAMES = {"young": "Modelo B: 15-54 anos", "elder": "Modelo A: 55+ anos"}

SOCIO_COLS = ["SEX", "MARSTALEGAL", "PARTNERS", "HATLEVEL", "MAINSTAT", "FT_PT", "JOBSTAT_COD",
              "JOBISCO_COD", "LOCNACE_COD", "HHINCOME", "HHTYPE", "HHNBPERS_COD", "HHNBPERS_0_13_COD",
              "DEG_URB", "REGION", "BIRTHPLACE_COD", "CITIZEN_COD",
              # AW1/AW2: absence from work due to health; only asked to people who work, so it acts
              # as an employment-status proxy -> socio-economic, not health
              "AW1", "AW2_COD"]
HEALTH_PREFIXES = ("HS", "CD", "AC1", "AC2", "PL", "PN", "MH", "AM", "MD", "UN", "PE", "DH", "SK",
                   "AL", "SS", "IC", "HO")
HEALTH_IN = ["IN8", "IN9", "IN43", "IN44", "IN68", "IN69", "IN70", "IN71"]
HHMM_COLS = ("PE7", "PE9")
# always reported in shap_effects_*.csv (habits the report should discuss), even outside the top 15
KEY_FEATURES = ["IN43", "AL1", "BMI", "CHRONIC_COUNT", "HS1", "PE1", "DH1", "PL6"]

LABELS = {
    "SEX": "Sexo", "MARSTALEGAL": "Estado civil", "PARTNERS": "Vive em casal", "HATLEVEL": "Escolaridade",
    "MAINSTAT": "Situação profissional", "FT_PT": "Tempo completo/parcial", "JOBSTAT_COD": "Tipo de contrato",
    "JOBISCO_COD": "Profissão", "LOCNACE_COD": "Setor de atividade", "HHINCOME": "Rendimento (quintil)",
    "HHTYPE": "Tipo de agregado", "HHNBPERS_COD": "Nº pessoas no agregado",
    "HHNBPERS_0_13_COD": "Nº crianças 0-13 no agregado", "DEG_URB": "Grau de urbanização", "REGION": "Região",
    "BIRTHPLACE_COD": "Naturalidade", "CITIZEN_COD": "Nacionalidade",
    "HS1": "Saúde autoavaliada", "HS2": "Problema de saúde prolongado", "HS3": "Limitação nas atividades",
    "CD1E": "Hipertensão", "CD1J": "Diabetes", "CD1K": "Alergia", "CD1O": "Depressão",
    "CHRONIC_COUNT": "Nº de doenças crónicas", "BMI": "IMC", "HEIGHT": "Altura", "WEIGHT": "Peso",
    "PL6": "Dificuldade em andar", "IN43": "Hábito tabágico", "IN44": "Tipo de tabaco",
    "AL1": "Frequência de consumo de álcool", "DH1": "Consumo de fruta", "PE1": "Esforço físico no trabalho",
    # "(?)" = inferred from the answers, to confirm against the INS 2019 codebook before the report
    "PE7_MIN": "PE7 tempo por dia (min) (?)", "PE9_MIN": "PE9 tempo por dia (min) (?)",
    "AW1": "Faltas ao trabalho por doença", "AW2_COD": "Dias de falta ao trabalho",
    "UN2A": "UN2A necessidade de cuidados (?)", "UN2B": "UN2B necessidade de cuidados (?)",
    "PL1": "PL1 usa óculos/lentes (?)", "PL2": "PL2 dificuldade em ver (?)",
    "PL5": "PL5 dificuldade funcional (?)", "PL7": "PL7 dificuldade funcional (?)",
}


def feature_columns(raw: pd.DataFrame, health_only: bool):
    health = [c for c in raw.columns if c.startswith(HEALTH_PREFIXES) and c not in ("BM1", "BM2")]
    health += [c for c in HEALTH_IN if c in raw.columns]
    socio = [] if health_only else [c for c in SOCIO_COLS if c in raw.columns]
    return socio + health


def build_frame(raw: pd.DataFrame, health_only: bool) -> pd.DataFrame:
    """Characteristic features only. Label-free transformations, so safe on the full data."""
    cols = feature_columns(raw, health_only)
    X = clean_survey_nulls(raw[cols + ["BM1", "BM2"]])
    h = X.pop("BM1").map(parse_number).where(lambda s: s.between(100, 230))
    w = X.pop("BM2").map(parse_number).where(lambda s: s.between(25, 250))
    num = {"HEIGHT": h, "WEIGHT": w, "BMI": w / (h / 100) ** 2,
           "CHRONIC_COUNT": (X.filter(regex=r"^CD1") == "Sim").sum(axis=1)}
    for c in HHMM_COLS:
        if c in X:
            num[f"{c}_MIN"] = X.pop(c).map(parse_hhmm)
    # columns that are mostly numbers ("44.0", ">=7") -> floats, keeping "Não aplicável" as NaN
    for c in list(X.columns):
        parsed = X[c].map(parse_number)
        answered = X[c].notna() & (X[c] != cfg.STRUCTURAL_NA)
        if answered.sum() > 30 and parsed[answered].notna().mean() > 0.9:
            num[f"{c}_NUM"] = parsed
            X = X.drop(columns=c)
    return pd.concat([X, pd.DataFrame(num, index=X.index)], axis=1)


def elder_gate(raw: pd.DataFrame) -> np.ndarray:
    cols = [c for c in ELDER_MODULE_COLS if c in raw.columns]
    return (raw[cols] != cfg.STRUCTURAL_NA).any(axis=1).values


def label(col: str) -> str:
    base = col[:-4] if col.endswith("_NUM") else col
    return LABELS.get(col, LABELS.get(base, col))


# --------------------------------------------------------------------------------------------
# 1. Score: gated ordinal models, out-of-fold
# --------------------------------------------------------------------------------------------
def cross_validate(X, y, gate, rounds: int, seed: int = cfg.RANDOM_SEED):
    P = np.zeros((len(y), cfg.N_CLASSES))
    skf = StratifiedKFold(cfg.N_SPLITS, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        t0 = time.time()
        for g, (lo, hi) in GROUPS.items():
            in_g = gate if g == "elder" else ~gate
            tr_g, va_g = tr[in_g[tr]], va[in_g[va]]
            enc = TargetOrderedEncoder().fit(X.iloc[tr_g], y[tr_g] - lo)
            m = CumulativeOrdinalLGB(num_boost_round=rounds, learning_rate=0.04, seed=seed, n_classes=hi - lo)
            m.fit(enc.transform(X.iloc[tr_g]), y[tr_g] - lo)
            P[np.ix_(va_g, np.arange(lo, hi))] = m.predict_proba(enc.transform(X.iloc[va_g]))
        print(f"  fold {fold}/{cfg.N_SPLITS} [{time.time() - t0:.0f}s]", flush=True)
    return P


def score_report(P, y, gate):
    pred_arg = P.argmax(1)
    pred_ef1 = ExpectedF1Decision().predict(P)
    rep = {"oof_macro_f1_argmax": fast_macro_f1(y, pred_arg),
           "oof_macro_f1_expected_f1": fast_macro_f1(y, pred_ef1),
           "within_1_bracket": float(np.mean(np.abs(pred_ef1 - y) <= 1)),
           "mae_years": float(np.mean(np.abs(P @ cfg.BRACKET_MID_AGE - cfg.BRACKET_MID_AGE[y])))}
    for g, (lo, hi) in GROUPS.items():
        m = gate if g == "elder" else ~gate
        rep[f"{g}_macro_f1"] = fast_macro_f1(y[m] - lo, pred_ef1[m] - lo)
    return rep


# --------------------------------------------------------------------------------------------
# 2. Interpretation: regressor on age in years + exact TreeSHAP
# --------------------------------------------------------------------------------------------
def explain_group(X, y, rows, rounds: int, top: int = 15):
    lo = GROUPS["elder"][0] if y[rows].min() >= SPLIT_AT else 0
    Xg, age = X.iloc[rows], cfg.BRACKET_MID_AGE[y[rows]]
    enc = TargetOrderedEncoder().fit(Xg, y[rows] - lo)
    Xe = enc.transform(Xg)
    params = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 30,
              "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
              "verbose": -1, "seed": cfg.RANDOM_SEED, "num_threads": cfg.N_JOBS}
    booster = lgb.train(params, lgb.Dataset(Xe, label=age), num_boost_round=rounds)
    shap = booster.predict(Xe, pred_contrib=True)[:, :-1]  # last column = expected value
    imp = pd.DataFrame({"feature": Xe.columns, "label": [label(c) for c in Xe.columns],
                        "mean_abs_shap_years": np.abs(shap).mean(0)}) \
        .sort_values("mean_abs_shap_years", ascending=False).reset_index(drop=True)

    # direction: mean SHAP (years) for each answer / quintile of the top features
    effects = []
    for f in list(imp.feature.head(top)) + [k for k in KEY_FEATURES if k not in set(imp.feature.head(top))
                                            and k in Xe.columns]:
        j = list(Xe.columns).index(f)
        vals = Xg[f]
        if pd.api.types.is_numeric_dtype(vals) and vals.nunique() > 8:
            groups = pd.qcut(vals, 5, duplicates="drop").astype(str).where(vals.notna(), "(sem resposta)")
        else:
            groups = vals.astype(object).where(vals.notna(), "(sem resposta)").astype(str)
        df = pd.DataFrame({"value": groups.values, "shap": shap[:, j]})
        agg = df.groupby("value")["shap"].agg(["size", "mean"]).reset_index()
        agg = agg[agg["size"] >= 20]
        for r in agg.itertuples():
            effects.append({"feature": f, "label": label(f), "value": r.value, "n": int(r.size),
                            "mean_shap_years": round(float(r.mean), 2)})
    return imp, pd.DataFrame(effects)


def plot_importance(imps, path, top: int = 15):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (g, imp) in zip(axes, imps.items()):
        t = imp.head(top).iloc[::-1]
        ax.barh(t.label, t.mean_abs_shap_years, color="#2E6DA4" if g == "young" else "#B0503C")
        ax.set_title(GROUP_NAMES[g])
        ax.set_xlabel("Impacto médio na idade prevista (anos, |SHAP|)")
    fig.suptitle("O que mais pesa na idade prevista, dentro de cada grupo")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--health-only", action="store_true", help="only health/lifestyle features")
    ap.add_argument("--skip-cv", action="store_true", help="skip the out-of-fold score (interpretation only)")
    ap.add_argument("--rounds", type=int, default=300)
    args = ap.parse_args()

    out = cfg.BASE_DIR / "analysis_outputs" / ("interpretable_health" if args.health_only else "interpretable")
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(cfg.TRAIN_PATH)
    y = raw[cfg.TARGET_COL].astype(int).values
    gate = elder_gate(raw)
    assert np.array_equal(gate, y >= SPLIT_AT), "55+ gate is no longer exact on the training data"
    X = build_frame(raw, args.health_only)
    print(f"[interp] {X.shape[1]} characteristic features "
          f"({'health/lifestyle only' if args.health_only else 'socio-economic + health/lifestyle'}); "
          f"young n={int((~gate).sum())}, elder n={int(gate.sum())}")

    report = {"features": X.shape[1], "health_only": args.health_only}
    if not args.skip_cv:
        print(f">>> Out-of-fold score ({cfg.N_SPLITS} folds, gated ordinal LightGBM)")
        P = cross_validate(X, y, gate, args.rounds)
        report.update(score_report(P, y, gate))
        np.save(out / "oof_proba.npy", P)
        for k, v in report.items():
            if isinstance(v, float):
                print(f"    {k:28s} {v:.4f}")

    print(">>> Interpretation (SHAP, in years)")
    imps = {}
    for g in GROUPS:
        rows = np.where(gate if g == "elder" else ~gate)[0]
        imp, eff = explain_group(X, y, rows, args.rounds)
        imp.to_csv(out / f"shap_importance_{g}.csv", index=False)
        eff.to_csv(out / f"shap_effects_{g}.csv", index=False)
        imps[g] = imp
        print(f"  {GROUP_NAMES[g]}: " + ", ".join(
            f"{r.label} {r.mean_abs_shap_years:.1f}" for r in imp.head(8).itertuples()))
    plot_importance(imps, out / "shap_importance.png")
    if not args.skip_cv:  # keep the last CV summary when only re-running the interpretation
        (out / "summary.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"[interp] outputs written to {out}")


if __name__ == "__main__":
    main()
