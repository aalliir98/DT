# Historical experiments

This directory is a snapshot for comparison only. The old scripts mix PID
and BBOB, use nonportable paths and have inconsistent evaluation metrics.
Use the optimizer_lab entry points in the parent directory for all new runs.

## Decision-Transformer-for-Metaheuristics

## Local forecasting benchmark

With NumPy and CPU PyTorch installed, run `python forecast.py E:/project/de/DE_1_2`.
Run `python test_windows.py` for the original pipeline's dataset tests.

The standalone experiment reads problem 1, runs 1–10 for each instance.
Instances 1–8 train the model and 9–10 are held out. Each run contributes
15 overlapping windows at stride 10. Only the previous 50 observed positions
and fitness values are available to predict the next five ten-dimensional
positions. The optimum row is excluded. A small encoder predicts offsets
from the last observed position. This is a separate benchmark with a shorter
horizon than the original GPT-based experiment described below.

| Predictor | Coordinate MSE, lower is better |
|---|---:|
| Last position | 0.183486 |
| Mean of last 5 | 0.109018 |
| Mean of last 10 | 0.098277 |
| Transformer, seed 42, five epochs | 0.112397 |

Moving averages were checked after the initial evaluation. Treat this as
exploratory. Freeze baselines before testing on new problems. These scores
measure prediction error only and cannot establish optimization speedups.

## Original research scope

A research codebase for **modeling and accelerating metaheuristic optimization** with a customized **Decision Transformer (DT)**.
We collect trajectories from four evolutionary/Swarm algorithms (**PSO, DE, ES, CMA-ES**) on the **BBOB** benchmark, train a sequence model to **reproduce the search dynamics**, and then **transfer** it to a real(istic) control task (**Mass–Spring–PID**) to test generalization and speed-ups.

---

## 🔍 What’s in here

- **Data generation from metaheuristics**: run PSO/DE/ES/CMA-ES on 24 BBOB functions, 10 instances each, 100 runs per (problem, instance).
  At each iteration we **log only the best-of-generation** (state + fitness + NFE).

- **Sequence dataset builder**: normalize, window (length **K=50**), add **timestep**, **mask**, and **return-to-go (RTG)** labels.

- **Customized Decision Transformer** (GPT-2 style core): predicts next **state** and **fitness** from \[states, rewards, RTG, timesteps, mask\].

- **Training & evaluation**: `train` with **AdamW**, warmup, dropout; `test1`, `test2`, `test3` protocols.

- **Model selection / ensembling**: ~**84 trained models** aggregated for robust inference.

- **Transfer experiment**: plug the trained model into **Mass–Spring–PID** control; compare with **CMA-ES**.

- **Artifacts**: CSV logs, plots, and per-model checkpoints.
