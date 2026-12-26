---
title: "Repro: Reward-Conditioned RL, Figure 1 (single-task)"
emoji: 🦿
colorFrom: blue
colorTo: green
sdk: static
pinned: false
tags: [neurips-2026-repro, reproduction, reinforcement-learning]
---
# Reproduction: *Reward-Conditioned Reinforcement Learning*, Figure 1 (single-task)

- **Paper:** arXiv [2603.05066v4](https://arxiv.org/abs/2603.05066v4) (NeurIPS 2026). No author code for RCRL; the baseline is [SimbaV2](https://github.com/DAVIAN-Robotics/SimbaV2) @ `86899c2`.
- **Claim:** over 23 tasks at 1M steps, SimbaV2+RCRL ≈ 1.00 vs SimbaV2 ≈ 0.90 (nominal reward).
- **Verdict:** `__FILL after the reruns__`
- **Agent:** Claude Code. **Trace:** `__LINK__`

## Finding 1: what Figure 1 contains (no training needed)

Figures 1 and 18–20 are vector graphics, so their values can be read exactly. Averaging the final points of the 23 per-task curves
with the constants in the SimbaV2 repository gives back both bars to 4 decimals, so this is how the figure was computed.

| 23-task mean at 1M steps | SimbaV2 | SimbaV2+RCRL | Gap |
|---|---|---|---|
| Paper, Figure 1 (read from the PDF) | 0.896 [0.877, 0.919] | 0.995 [0.984, 1.005] | 0.098 |
| Recomputed from the paper's per-task curves | 0.896 | 0.995 | 0.098 |
| Same, Walker2d baseline read at 950k instead of 1M | 0.950 | 0.995 | 0.045 |
| Same, Walker2d baseline from SimbaV2's published seeds | 0.960 | 0.995 | 0.035 |
| All baselines from SimbaV2's published seeds | 0.969 [0.955, 0.983] | 0.995 | 0.026 |

**65% of the gap comes from one point.** The paper's Walker2d-v4 baseline falls from 6062 at 950k steps to 1195 at 1M (CI 12 to 3550).
SimbaV2's ten published seeds end between 6222 and 7598 (mean 6938). RCRL still leads in every row, and its AUC gain without Walker2d is 8.4%
(9.4% with it), so this concerns the size of the final-score gap, not its direction.

Also: the baseline curves of the 18 DMC and HumanoidBench tasks equal SimbaV2's published results (differences below 0.003 return), so those are reused numbers;
only the five Gym baselines are different runs. Per task: [`forensics/data/per_task.csv`](forensics/data/per_task.csv).

## Finding 2: reruns

`__FILL from results_rerun.md: our number next to the paper's__`

## Where the paper is ambiguous, and what we did

| Item | Text | Elsewhere | Used here |
|---|---|---|---|
| Perturbation distribution | log-uniform on [0.25, 4] | the printed code (Fig. 12) draws *uniform* on [0.25, 1] and [1, 4], one side per vector | printed code; `rcrl_loguniform` arm available |
| Batch size | 512 for RCRL (Table 6) | SimbaV2 default, used for the published baselines, is 256 | 256 baseline, 512 RCRL; `_b512`/`_b256` arms available |
| h1-reach random score | −5024 (Table 5) | Figure 1 only reproduces with 260.302 (SimbaV2 code) | 260.302 |
| Embedding size | not given | 32, unit norm in the authors' BRC code | 32, unit norm |

## Deviations

1. Only OpenAI Gym tasks are rerun; `__FILL tasks and seeds__`. The other tasks rely on published numbers.
2. Seeds are trained together on one GPU with `vmap` around the official, unmodified update function. `experiment/test_equivalence.py` compares it with the official agent: parameters agree to 1e-6 on CPU.
3. JAX 0.4.31 instead of 0.4.25 (the old build does not start on current NVIDIA drivers) and gymnasium 1.0.0 instead of a pre-1.0 commit.
4. GPU: `__FILL__` instead of A100.

## What this can and cannot establish

It can show how Figure 1's gap arises and whether the Walker2d baseline collapse recurs. It cannot confirm RCRL's scores on the 18 tasks that were not rerun,
and it cannot say why the paper's Walker2d run dropped.

## My takeaway

`__WRITE THIS YOURSELF: agent-written takeaways are disqualified__`

## Reproduce

`bash run.sh` (analysis and tests) or `bash run.sh modal` (adds the training runs). Exact environment: [`requirements.lock`](requirements.lock).
Logs: [`logs/`](logs) (including failed runs) and `results_raw/*/*/*/run.log`.
