"""results_raw/<task>/<arm>/<chunk>/metrics.jsonl + forensics/data -> results.json, results.md.

Decision rules, fixed on 2026-12-13 before any full run finished:
 Q1 (baseline collapse). The paper's Walker2d-v4 SimbaV2 final score (1195, CI [12, 3550]) is NOT reproduced if the
    95% bootstrap CI of our 10-seed final mean lies entirely above 3550.
 Q2 (direction on the tested tasks). RCRL > SimbaV2 if the 95% CI of the difference in normalised final score excludes 0.
 Verdict on "~1.00 vs ~0.90": falsified if Q1 is 'not reproduced' and replacing only that point moves the 23-task
    baseline out of the paper's own CI [0.877, 0.919]. Otherwise inconclusive (18 tasks are not rerun here).
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LO_HI = {"HalfCheetah-v4": (-289.415, 10574), "Hopper-v4": (18.791, 3226), "Walker2d-v4": (2.791, 3946), "Ant-v4": (-70.288, 3942), "Humanoid-v4": (120.423, 5165)}
rng = np.random.default_rng(0)


def ci(x, y=None, n=50000):
    f = lambda v: v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return np.percentile(f(x) - (f(y) if y is not None else 0), [2.5, 97.5]).tolist()


def load(task, arm):
    seeds, steps, curves, re = [], None, [], []
    for d in sorted((ROOT / "results_raw" / task / arm).glob("seeds*")):
        rows = [json.loads(l) for l in open(d / "metrics.jsonl")]
        ev = [r for r in rows if r["kind"] == "eval"]
        if not any(r["kind"] == "done" for r in rows):
            print("incomplete, skipped:", d); continue
        seeds += rows[0]["seeds"]; steps = [r["step"] for r in ev]; curves.append(np.array([r["ret"] for r in ev]).T)
        re += next(r["ret"] for r in rows if r["kind"] == "final_reeval")
    return None if not curves else dict(seeds=seeds, steps=steps, curves=np.concatenate(curves), reeval=np.array(re))


F = json.load(open(ROOT / "forensics/data/figure1_recomputed.json")); C = json.load(open(ROOT / "forensics/data/curves.json"))
out, md = {}, ["| Task | Arm | Seeds | Our final (95% CI) | Paper final | Our normalised | Our AUC (norm.) |", "|---|---|---|---|---|---|---|"]
for task, (lo, hi) in LO_HI.items():
    R = {a: load(task, a) for a in ("simbav2", "simbav2_b512", "rcrl", "rcrl_b256", "rcrl_loguniform")}
    for a, r in R.items():
        if r is None: continue
        fin = r["curves"][:, -1]; nz = (r["curves"] - lo) / (hi - lo); x = np.array(r["steps"]) / r["steps"][-1]
        auc = np.trapz(nz, x, axis=1) if hasattr(np, "trapz") else np.trapezoid(nz, x, axis=1)
        pap = C[task]["rcrl" if a.startswith("rcrl") else "simba"][1][-1]
        out[f"{task}/{a}"] = dict(n=len(fin), final_per_seed=fin.tolist(), final=fin.mean(), final_ci95=ci(fin), reeval=r["reeval"].mean(), norm_final=nz[:, -1].mean(), auc=auc.mean(), paper_final=pap,
                                  worst_single_eval_after_500k=float(r["curves"][:, np.array(r["steps"]) > 5e5].min()))
        c = out[f"{task}/{a}"]["final_ci95"]
        md.append(f"| {task} | {a} | {len(fin)} | {fin.mean():.0f} [{c[0]:.0f}, {c[1]:.0f}] | {pap:.0f} | {nz[:, -1].mean():.3f} | {auc.mean():.3f} |")
    if R["simbav2"] and R["rcrl"]:
        n = lambda r: (r["curves"][:, -1] - lo) / (hi - lo); d = ci(n(R["rcrl"]), n(R["simbav2"]))
        out[f"{task}/diff"] = dict(rcrl_minus_simbav2=n(R["rcrl"]).mean() - n(R["simbav2"]).mean(), ci95=d)
w = out.get("Walker2d-v4/simbav2")
if w:
    s0, q = F["recomputed"]["simbav2"], F["recomputed"]["rcrl"]; lo, hi = LO_HI["Walker2d-v4"]
    base = s0 + (w["final"] - F["walker2d"]["paper_final"]) / (hi - lo) / 23
    q1 = w["final_ci95"][0] > F["walker2d"]["paper_ci_final"][1]
    out["verdict"] = dict(collapse_reproduced=not q1, baseline_23task_with_our_walker=base, gap=q - base, paper_baseline_ci=[F["figure1_bars"]["simbav2"]["lo"], F["figure1_bars"]["simbav2"]["hi"]],
                          verdict="falsified" if q1 and base > F["figure1_bars"]["simbav2"]["hi"] else "inconclusive")
json.dump(out, open(ROOT / "results_rerun.json", "w"), indent=1, default=float); open(ROOT / "results_rerun.md", "w").write("\n".join(md) + "\n")
print("\n".join(md)); print(json.dumps({k: v for k, v in out.items() if k.endswith("diff") or k == "verdict"}, indent=1, default=float))
