# Learning to continue black-box optimizers

Given 50 observed generation winners from DE, PSO, ES or CMA-ES, can a
Transformer take over the search? This project separates **state imitation**
from **finding better points**. See [the Persian experiment report](REPORT.fa.md)
and [paired results](comparisons.csv). Archived source and historical logs
are in [legacy](legacy/README.md). The Atari code is unrelated.

## Run a trained model

On the original workstation, use the local PowerShell launcher with the
installed dependencies, for example
`./run-local.ps1 optimizer_lab.solve --cold-start --function 1 --instance 9 --mode feedback --budget 50`.
On another machine follow the Python setup below.

Use Python 3.12 from this directory. The supplied checkpoints run on CPU.
The tested versions were NumPy 2.3.5, PyTorch 2.15.0+cpu, IOH 0.4.2 and
pandas 3.0.1. Install the CPU build of PyTorch if needed.

~~~powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m optimizer_lab.solve E:/project/de/DE_1_2/problem_1_instance_9_run_1.csv --algorithm DE --function 1 --instance 9 --mode feedback --budget 50
python -m optimizer_lab.solve --cold-start --function 1 --instance 9 --mode feedback --budget 50
~~~

The CLI reads only the first 50 winners, skips the metadata row, and returns
the best point, its observed cost and the number of additional objective calls.
Use the same function and instance as the CSV. For another unbounded 10-D
minimization task, call `optimizer_lab.solve.solve` with an array of 50 rows
of ten coordinates and one cost, a batched objective (N×10 to N), a
checkpoint directory (Path), algorithm, mode and budget. No optimum is needed.
The incumbent is retained. No bound constraints are imposed. These models
have not been validated outside BBOB.

| Mode | How candidates are produced |
|---|---|
| direct | Predict 50 future winners in one pass, score up to 50. |
| recursive | Feed one predicted winner back per step, score up to 50. |
| feedback | Score a learned proposal, update the best 50 observations, repeat. |
| learned | Test a single learned center, then use coordinate search. |

## Reproduce the benchmark

~~~powershell
python -m optimizer_lab.data E:/project
python -m optimizer_lab.train
python -m optimizer_lab.policy
python -m optimizer_lab.evaluate
python -m optimizer_lab.feedback
python -m optimizer_lab.feedback --extended
python -m optimizer_lab.cold_start
python -m optimizer_lab.report
python -m optimizer_lab.dashboard
~~~

Use a clean cache for each corpus. Each archive lives at
`<root>/de/DE_1_2/all_results.zip` or the corresponding algorithm and
function path. The default experiment expects 100 runs per instance. The
first 100 rows after metadata are used. Instances 1–7 train the models,
8 selects the checkpoint, and 9–10 are reserved for testing. All windows
belonging to a trajectory stay together. The original archive is external.
Training replaces local checkpoints and evaluation rewrites result CSVs.

To create a separate archive with new seeds and parameters, install
`nevergrad==1.0.12` and run the following command. Repeat for each desired
function and algorithm. The fresh runs do not reproduce the original seeds.

~~~powershell
python -m optimizer_lab.generate fresh --algorithm DE --function 1 --runs 100
~~~

## Model and evaluation

* One compact Transformer per optimizer embeds ten five-generation patches
  with learned positions. Its attention readout gives 50 convex combinations
  of historical winners. This prevents unbounded forecast drift, but cannot
  search outside their convex hull. Position differences are scaled by
  history RMS. Training uses scale-adjusted MSE over the valid future.
  Half the sampled windows start at zero and the rest use random offsets.
* A separate shared Transformer learns signed displacements from the ten
  best observed points. It uses rank, relative cost gap, time and geometry
  and targets the best point in generations 51–100. The loss is log(1 +
  squared error / history variance). This extension uses actual feedback.
  After rejection a deterministic policy can get stuck. The extended
  evaluation holds the first 50 calls fixed, then stops on rejection and
  records actual calls. The CLI uses the specified fixed budget.
* The hybrid variant probes both signs of each coordinate, estimates
  diagonal curvature, and tests a bounded interpolation step. It shrinks
  the radius on failure. The elite and control variants replace its first
  proposal with the mean of the ten best or ten most recent points.
* The incumbent after 500 initial calls is shared. Original50 is the best
  through generation 55 and original500 through generation 100. The other
  suffixes are extra calls. Each variant starts afresh. Verification calls
  check archived coordinates against IOH and cannot influence proposals.
  Search cost excludes offline training and inference time.
* MSE is averaged over 50 unseen steps and 10 coordinates in raw units.
  Teacher forcing observes each true state only after predicting it.
  The paper's historical normalized error values are not comparable.
* Final gap is max(0, best fitness minus known optimum), used only for
  reporting. A gap difference within 1e-8 is a tie. Median ratios use
  (method gap + 1e-8) / (reference gap + 1e-8). Ratios below one favor
  the method. Coverage differs by optimizer. Rows share function instances
  and should not be treated as independent evidence of generalization.

## Output files

[results.csv](results.csv) contains all trajectory errors and paired objective
gaps. [feedback.csv](feedback.csv) and [extended.csv](extended.csv) contain
the adaptive policy runs. [functions.csv](functions.csv) aggregates medians
by function. [trajectory.csv](trajectory.csv) summarizes forecast errors.
[feedback_comparisons.csv](feedback_comparisons.csv) compares the adaptive
policy with each baseline. Training logs and weights are in checkpoints.

[cold_start.csv](cold_start.csv) starts each of 100 trials on 48 held-out
function instances with 50 uniform points in [-5,5] per coordinate. The
feedback policy, repeated elite averaging and random search use the same
initial samples, then take 50 calls each. Original optimizer logs start
differently. Compare their medians by instance, not individual trial pairs.
