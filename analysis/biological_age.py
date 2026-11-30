"""
analysis/biological_age.py — Biological-profile age model, anomaly detection and age-group profiles.

    python -m analysis.biological_age          # writes ./analysis_outputs/

Why a separate model?
---------------------
The competition model is strong mostly because of *administrative* signals: questionnaire
routing (the 55+ module, the reproductive module), labour status, household composition.  Those
reveal the declared age directly, so that model can never say "this 18-year-old has a 60-year-old
profile".  To detect *biological / lifestyle* anomalies, this model sees only health status,
chronic disease, functioning, anthropometry, diet, tobacco, alcohol, physical activity and social
support — no demographics, no age-gated modules, no age-at-event answers.

Anomaly score
-------------
Predictions are shrunk toward the population mean (young people look older, old people look
younger), so the raw gap "predicted - real" mostly flags the extreme brackets.  The anomaly score
is therefore the *within-bracket* robust z-score of the predicted age:
    z = (pred_age - median_pred_age[bracket]) / (1.4826 * MAD[bracket])
z >= +2  -> prematurely aged profile;   z <= -2 -> atypically young profile.
All predictions are out-of-fold (each person is scored by a model that never saw them).
"""
import runtime  # noqa: F401
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import cfg
from data.cleaning import clean_survey_nulls
from encoders.ordinal import TargetOrderedEncoder
from features.numeric import parse_number, parse_hhmm
from models.ordinal_model import CumulativeOrdinalLGB

OUT = cfg.BASE_DIR / "analysis_outputs"
AGE_LABELS = ["15-17", "18-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
              "55-59", "60-64", "65-69", "70-74", "75-79", "80-84", "85+"]

# Health & lifestyle only.  Excluded on purpose: demographics/socio-economics, PC1*/HA1*/IN10-15
# (age-gated module), NT*/IN20-28 (reproductive module), PA* (age-targeted screening programmes),
# IN2-4/IN45/IN47 (ages at events), household variables.
BIO_PREFIXES = ("HS", "CD1", "CD2", "AC1", "PL", "IN8", "IN9", "PN", "MH1", "DH", "IN68", "IN69",
                "IN70", "IN71", "IN43", "IN44", "SK2", "SK3", "SK5", "SK6", "AL", "SS", "PE")
BIO_EXCLUDE = {"IN45", "IN47", "PE7", "PE9"}   # PE7/PE9 handled as minutes below


def bio_columns(df: pd.DataFrame):
    return [c for c in df.columns if c.startswith(BIO_PREFIXES) and c not in BIO_EXCLUDE]


def build_bio_frame(raw: pd.DataFrame) -> pd.DataFrame:
    X = clean_survey_nulls(raw[bio_columns(raw) + ["BM1", "BM2", "PE7", "PE9"]])
    h = X.pop("BM1").map(parse_number).where(lambda s: s.between(100, 230))
    w = X.pop("BM2").map(parse_number).where(lambda s: s.between(25, 250))
    num = pd.DataFrame({"HEIGHT": h, "WEIGHT": w, "BMI": w / (h / 100) ** 2,
                        "PE7_MIN": X.pop("PE7").map(parse_hhmm), "PE9_MIN": X.pop("PE9").map(parse_hhmm)})
    for c in ("SK2", "PE2", "PE4", "PE6", "PE8"):
        if c in X:
            num[f"{c}_NUM"] = X[c].map(parse_number)
    num["CHRONIC_COUNT"] = (X.filter(regex=r"^CD1") == "Sim").sum(axis=1)
    return pd.concat([X, num], axis=1)


def indicators(raw: pd.DataFrame) -> pd.DataFrame:
    """Human-readable binary/numeric indicators used to characterise groups (not model inputs)."""
    r = raw
    cd = r.filter(regex=r"^CD1")
    bmi = pd.to_numeric(r.BM2, errors="coerce") / (pd.to_numeric(r.BM1, errors="coerce") / 100) ** 2
    mh = r.filter(regex=r"^MH1").replace({"Nunca": 0, "Vários dias": 1, "Mais do que metade dos dias": 2,
                                           "Quase todos os dias": 3}).apply(pd.to_numeric, errors="coerce")
    return pd.DataFrame({
        "female": r.SEX == "Mulher",
        "higher_education": r.HATLEVEL.str.contains("licenciatura|Doutoramento|Bacharelato", na=False),
        "basic_education_or_less": r.HATLEVEL.isin(["Nenhum nível completado", "Básico 1º e 2º ciclo"]),
        "employed": r.MAINSTAT.str.startswith("Tem um emprego", na=False),
        "retired": r.MAINSTAT.str.startswith("Reformado", na=False),
        "student": r.MAINSTAT.str.startswith("Aluno", na=False),
        "income_q1": r.HHINCOME == "1º quintil",
        "income_q5": r.HHINCOME == "5º quintil",
        "lives_alone": r.HHTYPE == "Agregado unipessoal",
        "married": r.MARSTALEGAL == "Casado",
        "widowed": r.MARSTALEGAL == "Viúvo",
        "health_bad_or_very_bad": r.HS1.isin(["Mau", "Muito mau"]),
        "long_standing_problem": r.HS2 == "Sim",
        "severely_limited": r.HS3 == "Severamente limitado",
        "chronic_count": (cd == "Sim").sum(axis=1),
        "chronic_3plus": (cd == "Sim").sum(axis=1) >= 3,
        "hypertension(CD1E)": r.CD1E == "Sim",
        "diabetes(CD1J)": r.CD1J == "Sim",
        "allergy(CD1K)": r.CD1K == "Sim",
        "depression(CD1O)": r.CD1O == "Sim",
        "phq8_moderate_plus": mh.sum(axis=1, min_count=1) >= 10,
        "walking_difficulty": r.PL6.isin(["Muita dificuldade", "Não consegue de todo"]),
        "bmi": bmi.where(bmi.between(12, 70)),
        "obese(BMI>=30)": bmi >= 30,
        "daily_smoker": r.IN43 == "Fuma diariamente",
        "ex_smoker": r.IN43 == "Já fumou, mas atualmente não fuma",
        "daily_alcohol": r.AL1 == "Todos os dias ou quase todos os dias",
        "no_weekly_sport": pd.to_numeric(r.PE8, errors="coerce") == 0,
        "fruit_daily": r.DH1 == "Uma vez ou mais por dia",
        "low_social_support": r.SS3.isin(["Muito difícil", "Difícil"]),
    }).astype(float)


def oof_biological_age(raw: pd.DataFrame, seed: int = cfg.RANDOM_SEED):
    y = raw[cfg.TARGET_COL].astype(int).values
    X = build_bio_frame(raw)
    P = np.zeros((len(y), cfg.N_CLASSES))
    for tr, va in StratifiedKFold(cfg.N_SPLITS, shuffle=True, random_state=seed).split(X, y):
        enc = TargetOrderedEncoder().fit(X.iloc[tr], y[tr])
        m = CumulativeOrdinalLGB(num_boost_round=300, learning_rate=0.04, seed=seed)
        m.fit(enc.transform(X.iloc[tr]), y[tr])
        P[va] = m.predict_proba(enc.transform(X.iloc[va]))
    return P, y


def main():
    from sklearn.metrics import f1_score
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(cfg.TRAIN_PATH)
    print(f"[bio] {len(bio_columns(raw))} health/lifestyle columns (no demographics, no age-gated modules)")
    P, y = oof_biological_age(raw)
    mid = cfg.BRACKET_MID_AGE
    pred_age = P @ mid
    pred_bracket = P.argmax(1)
    real_age = mid[y]
    print(f"[bio] OOF Macro F1 = {f1_score(y, pred_bracket, average='macro'):.3f} | "
          f"exact {np.mean(pred_bracket == y):.3f} | within ±2 brackets {np.mean(abs(pred_bracket - y) <= 2):.3f} | "
          f"corr(pred_age, real_age) = {np.corrcoef(pred_age, real_age)[0, 1]:.3f}")

    df = pd.DataFrame({"PID": raw.PID, "AGE_RANGE": y, "age_group": np.array(AGE_LABELS)[y],
                       "real_age_mid": real_age, "bio_age": pred_age.round(1),
                       "bio_bracket": pred_bracket, "gap_years": (pred_age - real_age).round(1)})
    g = df.groupby("AGE_RANGE")["bio_age"]
    med, mad = g.transform("median"), g.transform(lambda s: 1.4826 * (s - s.median()).abs().median())
    df["z_within_bracket"] = ((df.bio_age - med) / mad.clip(lower=1.0)).round(2)
    df["anomaly"] = np.select([df.z_within_bracket >= 2, df.z_within_bracket <= -2],
                              ["prematurely_aged", "atypically_young"], "typical")
    df.to_csv(OUT / "bio_age_oof.csv", index=False)

    ind = indicators(raw)
    # 1) age-group characterisation
    prof = ind.groupby(df.age_group, sort=False).mean().reindex(AGE_LABELS).T
    prof.round(3).to_csv(OUT / "age_group_profile.csv")
    # 2) anomaly characterisation vs same-bracket typical peers (rate ratios)
    rows = []
    for kind in ("prematurely_aged", "atypically_young"):
        a = df.anomaly == kind
        peers = (df.anomaly == "typical") & df.AGE_RANGE.isin(df.AGE_RANGE[a].unique())
        # peer rates re-weighted to the anomalies' bracket mix (compare like with like)
        w = df.AGE_RANGE[a].value_counts(normalize=True)
        peer_rate = sum(w[b] * ind[peers & (df.AGE_RANGE == b)].mean() for b in w.index)
        anom_rate = ind[a].mean()
        rows.append(pd.DataFrame({"anomaly": kind, "n": int(a.sum()), "indicator": ind.columns,
                                  "anomaly_rate": anom_rate.values, "peer_rate": peer_rate.values,
                                  "ratio": (anom_rate / peer_rate.replace(0, np.nan)).values}))
    ap = pd.concat(rows)
    ap.round(3).to_csv(OUT / "anomaly_profile.csv", index=False)
    by_group = pd.crosstab(df.age_group, df.anomaly).reindex(AGE_LABELS)
    by_group.to_csv(OUT / "anomalies_by_age_group.csv")
    extreme = df[df.anomaly != "typical"].assign(absz=lambda d: d.z_within_bracket.abs()) \
        .sort_values("absz", ascending=False).drop(columns="absz").head(40)
    extreme.merge(ind.assign(PID=raw.PID), on="PID").to_csv(OUT / "top_anomalies.csv", index=False)
    _plots(df)

    print(f"[bio] anomalies: {(df.anomaly == 'prematurely_aged').sum()} prematurely aged, "
          f"{(df.anomaly == 'atypically_young').sum()} atypically young (of {len(df)})")
    for kind in ("prematurely_aged", "atypically_young"):
        t = ap[(ap.anomaly == kind) & (ap.peer_rate > 0.01)].sort_values("ratio", ascending=False)
        print(f"  {kind}: most over-represented ->",
              ", ".join(f"{r.indicator} x{r.ratio:.1f}" for r in t.head(6).itertuples()))
    print(f"[bio] outputs written to {OUT}")


def _plots(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    data = [df.bio_age[df.AGE_RANGE == k] for k in range(cfg.N_CLASSES)]
    ax.boxplot(data, tick_labels=AGE_LABELS, showfliers=False)
    for k in range(cfg.N_CLASSES):
        s = df[(df.AGE_RANGE == k) & (df.anomaly != "typical")]
        ax.scatter(np.full(len(s), k + 1) + np.random.uniform(-.2, .2, len(s)), s.bio_age, s=6,
                   c=np.where(s.anomaly == "prematurely_aged", "#c0392b", "#2471a3"), alpha=.6)
    ax.plot(range(1, 17), cfg.BRACKET_MID_AGE, "k--", lw=1, label="declared age (bracket midpoint)")
    ax.set_xlabel("declared age group"); ax.set_ylabel("biological-profile age (years)")
    ax.set_title("Biological-profile age vs declared age (out-of-fold); red = prematurely aged, blue = atypically young")
    ax.legend(loc="upper left"); plt.xticks(rotation=45); fig.tight_layout()
    fig.savefig(OUT / "bio_age_vs_declared.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
