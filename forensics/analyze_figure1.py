"""Recompute the paper's Figure 1 (single-task) from its own per-task curves and SimbaV2's published seeds.

Inputs : arXiv source of 2603.05066v4 (vector PDFs) and github.com/DAVIAN-Robotics/SimbaV2 @ 86899c2.
Usage  : python analyze_figure1.py <paper_src_dir> <simbav2_dir>      (writes forensics/data/*)
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, pymupdf
from digitize import run
src, sv2 = Path(sys.argv[1]), Path(sys.argv[2]); out = Path(__file__).parent / "data"; out.mkdir(exist_ok=True)

# 1. Figure 1 bars, from vector coordinates (axis 0.0 and 1.0 are gridlines)
p = pymupdf.open(src / "figures/new1.pdf")[0]; D = p.get_drawings()
v = [d["rect"].x0 for d in D if d["type"] == "s" and d["rect"].width < .01 and d["rect"].height > 200]
x0, x1 = sorted(v)[1], max(v); ax = lambda x: (x - x0) / (x1 - x0)
bars = sorted([d["rect"] for d in D if d["type"] == "fs" and d["rect"].width > 100], key=lambda r: r.y0)
ci = sorted([d["rect"] for d in D if d["type"] == "s" and d["rect"].height < .01 and d["rect"].width < 100], key=lambda r: r.y0)
fig1 = {n: dict(mean=ax(b.x1), lo=ax(c.x0), hi=ax(c.x1)) for n, b, c in zip(("simbav2", "rcrl"), bars, ci)}

# 2. per-task curves (Figures 18-20) and SimbaV2's normalisation constants
C = {}
for k in ("dmc", "gym", "hb"): C.update(run(str(src / f"figures/appendix/singletask_{k}_tasks.pdf")))
json.dump(C, open(out / "curves.json", "w"))
def grab(n, s): return {k.replace("_v0", "-v0"): float(v) for k, v in re.findall(r'"([^"]+)":\s*(-?[\d.]+)', re.search(n + r"\s*=\s*\{(.*?)\n\}", s, re.S).group(1))}
h, m = [(sv2 / f"scale_rl/envs/{f}.py").read_text() for f in ("humanoid_bench", "mujoco")]
lo, hi = grab("HB_RANDOM_SCORE", h) | grab("MUJOCO_RANDOM_SCORE", m), grab("HB_SUCCESS_SCORE", h) | grab("MUJOCO_TD3_SCORE", m)
for t in C:
    if t.startswith("dog"): lo[t], hi[t] = 0., 1000.
nz = lambda t, x: (np.asarray(x) - lo[t]) / (hi[t] - lo[t])

# 3. SimbaV2 published seeds
d = pd.read_csv(sv2 / "results/simbaV2_utd2.csv", index_col=0); d = d[d.metric == "avg_return"]
pub = {t: d[(d.env_name == t) & (d.env_step == 1e6)].sort_values("seed").value.values for t in C}
T = pd.DataFrame([dict(task=t, paper_simbav2=C[t]["simba"][1][-1], published_simbav2=pub[t].mean(), published_min=pub[t].min(), paper_rcrl=C[t]["rcrl"][1][-1],
     norm_paper_simbav2=nz(t, C[t]["simba"][1][-1]), norm_published=nz(t, pub[t]).mean(), norm_rcrl=nz(t, C[t]["rcrl"][1][-1])) for t in C]).set_index("task")
T["share_of_gap"] = (T.norm_rcrl - T.norm_paper_simbav2) / (T.norm_rcrl - T.norm_paper_simbav2).sum()
T.round(4).to_csv(out / "per_task.csv")

A = np.stack([nz(t, pub[t]) for t in C]); r = np.random.default_rng(0)
boot = np.stack([a[r.integers(0, 10, (50000, 10))].mean(1) for a in A]).mean(0)
W = "Walker2d-v4"; s, q = T.norm_paper_simbav2.mean(), T.norm_rcrl.mean(); n = len(T)
sw = lambda x: s + (float(nz(W, x)) - T.norm_paper_simbav2[W]) / n
auc = lambda k, ts: float(np.mean([np.trapezoid(nz(t, C[t][k][1]), C[t][k][0]) for t in ts]))
R = dict(figure1_bars=fig1, recomputed=dict(simbav2=s, rcrl=q, gap=q - s), walker2d_share_of_gap=float(T.share_of_gap[W]),
  max_abs_diff_paper_vs_published_18_nongym_tasks=float((T.paper_simbav2 - T.published_simbav2).abs()[[t for t in C if t not in lo or "v4" not in t]].max()),
  walker2d=dict(paper_final=T.paper_simbav2[W], paper_at_950k=C[W]["simba"][1][-2], paper_ci_final=[C[W]["simba_band"][1][-1], C[W]["simba_band"][2][-1]], published_seeds=pub[W].round(1).tolist()),
  baseline_if_walker_uses_950k_point=dict(simbav2=sw(C[W]["simba"][1][-2]), gap=q - sw(C[W]["simba"][1][-2])),
  baseline_if_walker_uses_published=dict(simbav2=sw(pub[W].mean()), gap=q - sw(pub[W].mean())),
  baseline_all_published=dict(simbav2=float(A.mean()), ci95=np.percentile(boot, [2.5, 97.5]).tolist(), gap=q - float(A.mean())),
  excluding_walker2d=dict(simbav2=T.drop(W).norm_paper_simbav2.mean(), rcrl=T.drop(W).norm_rcrl.mean()),
  auc=dict(simbav2=auc("simba", C), rcrl=auc("rcrl", C)), auc_excl_walker=dict(simbav2=auc("simba", [t for t in C if t != W]), rcrl=auc("rcrl", [t for t in C if t != W])),
  h1_reach_constants=dict(used_by_figure1=[lo["h1-reach-v0"], hi["h1-reach-v0"]], printed_in_table5=[-5024, 12000]))
json.dump(R, open(out / "figure1_recomputed.json", "w"), indent=1, default=float); print(json.dumps(R, indent=1, default=float))
