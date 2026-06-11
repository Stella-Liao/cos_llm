"""cos_llm_api2 — GREEN-ONLY experiment (P1/P2/P3, Claude + GPT), self-contained sibling of cos_llm_api.

All NEW results live here (out/). The original cos_llm_api/ is left untouched.
Scope + decisions (Mengyu, 2026-06-11):
  - GREEN scenario (s1_1) only; arms P1 / P2 / P3 (no P3.2, no commercial); both claude + gpt.
  - reps: P1 x3, P2 x20, P3 x20  ->  86 runs.
  - KEEP the column name `mean_dbh` + its "mean tree size" data-dict line (realistic naming;
    the possible naming-prime on the operator choice is acknowledged as a limitation, not removed).
  - NO harness nudge: 'narrated-but-didn't-act' non-completions are kept as real invalids.
  - robust scoring via rescore.rescore (artifact-free).
Resumable: a run whose modeldata.csv exists is skipped. Writes out/results.jsonl.
"""
import os, json, traceback
from dotenv import load_dotenv

BASE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE, ".env"))
import prompts, runner
from rescore import rescore

OUT = os.path.join(BASE, "out")
TEMPERATURE = 0.7
MAX_STEPS = 25
PLAN = [
    {"models": ["claude", "gpt"], "arms": ["P2", "P3"], "scenarios": ["s1_1"], "reps": 20},
    {"models": ["claude", "gpt"], "arms": ["P1"],        "scenarios": ["s1_1"], "reps": 20},
]


def build_runs():
    runs = []
    for blk in PLAN:
        for m in blk["models"]:
            for a in blk["arms"]:
                for s in blk["scenarios"]:
                    for r in range(blk["reps"]):
                        runs.append((m, a, s, r))
    return runs


def main():
    runs = build_runs()
    os.makedirs(OUT, exist_ok=True)
    res_path = os.path.join(OUT, "results.jsonl")
    existing = {}
    if os.path.exists(res_path):
        for line in open(res_path):
            try:
                r = json.loads(line); existing[r["run_id"]] = r
            except Exception:
                pass
    print(f"cos_llm_api2 GREEN run: {len(runs)} runs (s1_1 x P1/P2/P3 x claude/gpt), temp={TEMPERATURE}\n")
    for i, (model, arm, scen, rep) in enumerate(runs, 1):
        run_id = f"{model}_{arm}_{scen}_r{rep}"
        workdir = os.path.join(OUT, model, run_id)
        md = os.path.join(workdir, f"{run_id}_modeldata.csv")
        if os.path.exists(md):
            continue
        print(f"[{i}/{len(runs)}] {run_id}")
        try:
            info = runner.run_one(model, prompts.PROFILE[arm], prompts.user_request(scen),
                                  prompts.harness(run_id), run_id, workdir,
                                  os.path.join(BASE, "data", scen),
                                  temperature=TEMPERATURE, max_steps=MAX_STEPS)
            s = rescore(md) if os.path.exists(md) else {"flag": "no_modeldata"}
            row = {"run_id": run_id, "model": model, "arm": arm, "scenario": scen, "rep": rep,
                   "reported": info.get("reported") or {}, "score": s,
                   "n_steps": info.get("n_steps"), "usage": info.get("usage")}
            print(f"    flag={s.get('flag')} b2={s.get('b2')}")
        except Exception as e:
            traceback.print_exc()
            row = {"run_id": run_id, "model": model, "arm": arm, "scenario": scen, "rep": rep, "error": str(e)}
            print(f"    ERROR: {e}")
        existing[run_id] = row
        with open(res_path, "w") as f:
            for rid in sorted(existing):
                f.write(json.dumps(existing[rid]) + "\n")
    print("\nDone.")


if __name__ == "__main__":
    main()
