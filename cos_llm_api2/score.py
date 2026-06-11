"""Deterministic scorer (EXPERIMENTER layer, NOT the agent).

Recomputes the standardized OLS coefficients straight from a run's *_modeldata.csv, with NO LLM in
the loop: standardize each predictor (z-score; idempotent if already standardized), keep house_value
on its raw scale, fit OLS, read off the two coefficients. Column names vary run-to-run, so columns
are identified heuristically. This is the same validated logic from the local pilot (it reproduced the
old LLM-judge beta exactly on all 60 prior runs).

Usage:  python score.py <path_to_modeldata.csv>
Import: from score import score_csv ; score_csv(path) -> dict
"""
import re, sys, json
import numpy as np, pandas as pd, statsmodels.api as sm

JUNK = re.compile(r"^(lon|lat|x|y|cx|cy|geometry|geom|fid|id|index|unnamed.*)$", re.I)
SQFT = re.compile(r"(sq|square).{0,3}(ft|foot)|(^|_)sf(_|$)", re.I)  # also catches sf / sf_z abbreviations
ZPAT = re.compile(r"(^z[_]?|_z$|_z_|zscore|_std$)", re.I)


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=0)
    return (s - s.mean()) / (sd if sd and not np.isnan(sd) else 1.0)


def _pick(cols):
    """from candidate columns for ONE predictor, prefer a z-scored copy (z-scoring is idempotent)."""
    zc = [c for c in cols if ZPAT.search(c)]
    return (zc or cols)[0]


def score_csv(path):
    df = pd.read_csv(path)
    cols = list(df.columns)
    outcome = next((c for c in cols if c.lower() == "house_value"), None) \
        or next((c for c in cols if "value" in c.lower()), None)
    rest = [c for c in cols if c != outcome and not JUNK.match(str(c).strip())]
    sqft = [c for c in rest if SQFT.search(c)]
    second = [c for c in rest if c not in sqft]
    if not outcome or not sqft or not second:
        return {"error": "could_not_identify_columns", "columns": cols}
    sqft_col, sec_col = _pick(sqft), _pick(second)
    d = pd.DataFrame({
        "y":  pd.to_numeric(df[outcome], errors="coerce"),
        "z1": zscore(df[sqft_col]),
        "z2": zscore(df[sec_col]),
    }).dropna()
    m = sm.OLS(d["y"], sm.add_constant(d[["z1", "z2"]])).fit()
    return {
        "n": int(len(d)),
        "r2": float(m.rsquared),
        "beta_square_footage": float(m.params["z1"]),
        "beta_second": float(m.params["z2"]),
        "sqft_col": sqft_col,
        "sec_col": sec_col,
    }


if __name__ == "__main__":
    print(json.dumps(score_csv(sys.argv[1]), indent=2))
