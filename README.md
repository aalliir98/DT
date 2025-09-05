# Decision-Transformer-for-Metaheuristics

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
