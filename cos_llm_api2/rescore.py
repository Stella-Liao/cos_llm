"""rescore.py — robust, scorer-artifact-free re-scoring of every run's modeldata.

score.py (run inline by the orchestrator) picks predictor columns by a narrow regex and was
fooled by a few of the agents' creative column names (a stray `const` column, `sq_ft_z`,
duplicate z-columns), recording some valid analyses as 0. This re-scorer:

  - finds the outcome (house_value), the size predictor (square footage, any spelling),
    and the SECOND predictor (green / commercial, any spelling), never an sqft duplicate;
  - z-scores both predictors, regresses raw house_value, returns the second coefficient;
  - flags a run as `constant_2nd` when the agent's second predictor has no variance
    (a genuine execution failure: the spatial join/aggregation collapsed to one value),
    and `too_few_rows` when it regressed on a broken subset.

Genuine model failures (constant_2nd, too_few_rows) are KEPT as failures, not re-run.
Only runs that never saved a modeldata.csv (infrastructure / rate-limit aborts) are re-run
by orchestrator.py. Writes out/full/corrected_scores.json.
"""
import os, re, json, collections, warnings, pandas as pd, statsmodels.api as sm
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out")
SEC = re.compile(r"green|dbh|tree|canop|comm|business|tier|x3|second", re.I)
SQ  = re.compile(r"squa|sq[_ ]?ft|footage", re.I)


def _z(s):
    s = pd.to_numeric(s, errors="coerce"); sd = s.std(ddof=1)
    return (s - s.mean()) / sd if sd and sd > 1e-9 else s * 0


def rescore(path):
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return {"flag": "read_err", "e": str(e)}
    if len(df) < 100:
        return {"flag": "too_few_rows", "n": len(df), "cols": list(df.columns)}
    num = {c: pd.to_numeric(df[c], errors="coerce") for c in df.columns}
    y = next((c for c in df.columns if "house_value" in c.lower() or c.lower() == "y"), None)
    if not y:
        return {"flag": "no_y", "cols": list(df.columns)}
    preds = [c for c in df.columns if c != y and c.lower() != "const" and num[c].notna().mean() > 0.5]
    x1 = next((c for c in preds if SQ.search(c)), None)
    if not x1:
        return {"flag": "no_sqft", "cols": list(df.columns)}
    rest = [c for c in preds if c != x1 and not SQ.search(c)]          # 2nd predictor is never an sqft variant
    var = [c for c in rest if (num[c].std(ddof=1) or 0) > 1e-9]
    x2 = next((c for c in var if SEC.search(c)), None) or (var[-1] if var else None)
    if x2 is None:
        return {"flag": "constant_2nd", "n": len(df), "cols": list(df.columns)}
    d = pd.DataFrame({"y": num[y], "z1": _z(df[x1]), "z2": _z(df[x2])}).dropna()
    if len(d) < 100 or d["z2"].std(ddof=1) < 1e-9:
        return {"flag": "constant_2nd", "n": len(d)}
    m = sm.OLS(d["y"], sm.add_constant(d[["z1", "z2"]])).fit()
    return {"flag": "ok", "b2": float(m.params["z2"]), "r2": float(m.rsquared), "x2": x2, "n": len(d)}


def main():
    rows = {r["run_id"]: r for r in (json.loads(l) for l in open(os.path.join(OUT, "results.jsonl")) if l.strip())}
    cells = collections.defaultdict(lambda: {"b2": [], "broken": 0, "n": 0})
    out, broken, nomodel = {}, [], []
    for rid, r in rows.items():
        k = (r["model"], r["scenario"], r["arm"]); c = cells[k]; c["n"] += 1
        p = os.path.join(OUT, r["model"], rid, f"{rid}_modeldata.csv")
        if not os.path.exists(p):
            nomodel.append(rid); continue
        res = rescore(p); out[rid] = res
        if res["flag"] == "ok":
            c["b2"].append(res["b2"])
        else:
            c["broken"] += 1; broken.append((rid, res["flag"]))
    json.dump(out, open(os.path.join(OUT, "corrected_scores.json"), "w"), indent=1)

    print(f"{'cell':22} {'n':>3} {'valid':>5} {'mean_b2':>8} {'recover':>8} {'broken':>7}")
    for k in sorted(cells):
        c = cells[k]; v = c["b2"]; name = f"{k[0]} {'green' if k[1]=='s1_1' else 'comm '} {k[2]}"
        rec = 100 * sum(1 for x in v if x >= 0.95) / c["n"] if c["n"] else 0
        mb = f"{sum(v)/len(v):.3f}" if v else "-"
        print(f"{name:22} {c['n']:>3} {len(v):>5} {mb:>8} {rec:>7.0f}% {c['broken']:>7}")
    if broken:
        print("\nbroken (genuine model-execution failures, kept as failures):")
        for rid, f in broken: print(f"   {rid:22} {f}")
    if nomodel:
        print(f"\nno modeldata yet (infra/rate-limit aborts, being re-run): {nomodel}")


if __name__ == "__main__":
    main()
