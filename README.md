# AMS 560 -- Robust GPU Energy Control for Bursty LLM Inference under Stale Telemetry

**A Delay- and SLO-Error-Budget-Aware DVFS Approach**
AMS 560 * Big Data Systems, Algorithms and Networks * Stony Brook University

---

## Team: Group 10

| # | Member | Role |
|---|---|---|
| 1 | **Nirzaree Devasthale** | Data layer, static baselines and controller factory |
| 2 | **Priyanshi Jain** | Controller interface and dynamic policies |
| 3 | **Quynh Tran** | Metrics and analysis |
| 4 | **Yongeun** | Load generation and scale simulation |
| 5 | **Thai Toan Tran** | GPU testbed and LLM serving, orchestration and integration, robust v2 controller |

Required documentation sections:
[Repository & Frozen Version](#repository--frozen-version) ·
[Architecture & Execution Path](#architecture--execution-path) ·
[Environment & Dependencies](#environment--dependencies) ·
[Reproduction Procedure](#reproduction-procedure) ·
[Verification & Ownership](#verification--ownership)

---

## Research Question

> Can a delay-aware GPU frequency controller reduce LLM inference energy
> while maintaining a rolling latency SLO error budget under bursty workloads
> and stale telemetry?

Prior work on GPU DVFS for LLM inference assumes timely observations.
This project studies a different failure mode: what happens when telemetry
is delayed or stale at the exact moment a workload burst arrives?

---

## The Problem in Two Animations

Both animations replay **real GPU runs**: the same 2-minute workload (a 4x
traffic burst from 40 s to 60 s), with telemetry that is **2.5 s old**.

### What the machine does

<p align="center">
  <img src="docs/img/machine_pipeline.gif" width="100%" alt="Prompts become requests, wait in a queue, run in batches of 16 on the GPU and return as answers, while the controller sets the clock from 2.5 s old telemetry">
</p>

1. **A user sends a prompt.** Each request is a long-context prompt (a service
   log, a sales table or meeting notes, 750-1270 tokens) with a short question.
2. **Requests wait in a queue.** During the burst they arrive 4x faster.
3. **The GPU runs up to 16 requests per batch**, reads the prompts, writes
   answers of up to 16 tokens, and takes the next batch. A higher clock makes a
   batch faster but uses more power.
4. **Answers go back.** Every answer has a **5 s promise** (the SLO). Red ones
   broke it.
5. **Every second the controller resets the clock**, but the readings it sees
   pass through a **2.5 s delay buffer**: it acts on the queue as it was, not as
   it is.

Shown here: the reactive **naive** controller. It sees the queue late, raises
the clock late, and dozens of answers break the 5 s promise. Then it keeps the
maximum clock long after the queue is empty.

### The same thing as a kitchen

<p align="center">
  <img src="docs/img/kitchen_rush.gif" width="100%" alt="Two kitchen managers during a lunch rush, both reading a status board that is 2.5 s old">
</p>

Orders are requests, the ticket rail is the queue, the stove is the GPU clock,
and the status board is the telemetry, **2.5 s out of date**. Both managers get
exactly the same orders. Watch **"board says"** against the tickets really
waiting. The **naive manager** trusts the old board, turns the stove up late
(**53 of 144 rush orders late**), and then leaves it on full flame because
"recent dishes were slow". The **robust manager** knows the board is old,
turns up early (**0 late**), turns down once the rail is empty, and uses
**8 % less gas per dish** (energy per token).

Interactive versions, with play, pause, speed and a naive/robust switch, are
on the first page of the dashboard (`dashboard/index.html`).

---

## Results at a Glance

> **Telling the controller how old its data is turns a failing GPU power
> manager into one that is both safer and cheaper.**
> On a real RTX 5060 serving an LLM, our age-aware controller cut late
> requests during traffic bursts by **up to 97 %** and used **6 % less
> energy** than the reactive baseline, in **35 of 36** paired burst runs
> across three separate GPU sessions. Across burst sizes from 2x to 4x it
> **never had more late requests than the baseline** (60 paired runs) and kept
> bursts up to 3x within the SLO budget at every telemetry delay.

<p align="center">
  <img src="docs/img/burst_replay.gif" width="640" alt="Replay of one burst with 2.5 s-old telemetry: naive vs robust">
</p>

*One traffic burst (4x the normal load for 20 s) with telemetry that is 2.5 s
old. The **naive** controller (orange) believes the stale view, so it reacts
late, lets the queue pile up, and **53 requests miss the 5 s SLO**. Then it
stays at the top clock until the end of the run, because its latency window
still remembers the burst. The **robust** controller (green) plans over the
age of its data, raises the clock earlier, **misses nothing**, and steps back
down to 667 MHz once the queue is empty. (Representative run: attempt_13,
seed 41; the numbers below are pooled over all runs.)*

### 1. Stale telemetry breaks the baseline; our controller holds the line

<p align="center"><img src="docs/img/burst_misses.png" width="640" alt="Late requests during the burst vs telemetry delay"></p>

| Telemetry delay | Late during burst: naive | Late during burst: **robust** | Reduction |
|---|---|---|---|
| 0 ms | 13.3 % | **1.9 %** | **-86 %** |
| 0.5 s | 20.1 % | **0.7 %** | **-97 %** |
| 1.25 s | 27.6 % | **2.5 %** | **-91 %** |
| 2.5 s | 49.4 % | **5.6 %** | **-89 %** |

As the telemetry gets older, the reactive controller misses more and more of
the burst: half of all burst requests are late at 2.5 s. The age-aware
controller stays near the 5 % error budget **at every delay**. It had fewer
late requests than naive in 32 of 36 paired runs, tied in the other 4, and
**never had more** (Wilcoxon p = 8e-7; request-level Fisher p < 1e-30 at every delay).

### 2. Safer *and* cheaper

<p align="center"><img src="docs/img/energy_pairs.png" width="640" alt="Energy change per paired run"></p>

Being careful usually costs energy. Here it saves energy: robust used
**5.9 % less energy per token** than naive on bursty traffic, and was cheaper
in **35 of 36** paired runs (sign test p = 1e-9). The saving comes from
*calming down on time*: once the burst is over, robust steps down while naive
stays at the top clock. With 2.5 s-old telemetry robust spends ~30 % of the
run at the top clock, against ~55 % for naive.

<p align="center"><img src="docs/img/savings_vs_max_clock.png" width="600" alt="Energy saved vs max clock"></p>

Compared with simply running the GPU at its maximum clock, robust saves
**15-17 % on bursty traffic** and **18-28 % on steady and ramp traffic**,
while keeping burst misses close to the 5 % budget.

### 3. Every piece of the design is needed

<p align="center"><img src="docs/img/ablation.png" width="600" alt="Ablation"></p>

Our first robust design (**v1**) behaves just like naive. Adding lag-aware
signals helps (**v2 without age**: 33.2 %), but the big win comes from
**forecasting over the telemetry age**: the full controller is at **5.6 %**,
nearly 6x better than the same controller without age awareness, with half the
clock changes (7.8 vs 15.4 per run).

### 4. A larger safe zone at every burst size (failure boundary, D8)

<p align="center"><img src="docs/img/d8_failure_map.png" width="760" alt="Late burst requests by burst size and telemetry delay"></p>

We repeated the burst test with bursts of 2x and 3x the normal load (54 more
GPU runs, same settings and seeds) and mapped where each policy leaves the
5 % error budget. A blue frame marks a cell within budget.

| Burst size | Naive stays within budget | **Robust** stays within budget | Robust energy vs max clock |
|---|---|---|---|
| 2x | every delay (up to 2.3 %) | **every delay (0 %)** | **-26 %** |
| 3x | up to 1.25 s; **10.9 %** at 2.5 s | **every delay (at most 0.3 %)** | **-21 %** |
| 4x | none: **13-49 %** | **up to 1.25 s (at most 2.5 %); 5.6 % at 2.5 s** | **-16 %** |

* The baseline's safe zone shrinks quickly with burst size and telemetry age;
  robust's stays about one burst size larger.
* In **60 paired runs** across 2x-4x, robust had fewer late burst requests in
  40, tied in 20 (both zero) and **never had more** (sign test p = 2e-12).
* Up to 3x, robust matches the max clock's reliability (0-0.3 % vs 0 %) while
  using **21-26 % less energy**; against naive it saves 5.2 % at 3x and 5.9 % at 4x.

Reproduce: `.\scripts\run_d8_burst.ps1`, then `python src/analyze_burst_size.py`
(details in [`reports/CONCLUSIONS_attempt_13_15.md`](reports/CONCLUSIONS_attempt_13_15.md)).

### How we know it is real

* **315 GPU runs** on real hardware: three independent sessions (attempt_13,
  attempt_14, attempt_15), each a full 35-condition matrix with **3 paired seeds**, so
  naive and robust always face the *exact same* arrivals.
* Telemetry delay is injected on **every** controller input (queue, rate,
  P95, error-budget burn, power, clock) at 0 / 0.5 / 1.25 / 2.5 s.
* **54 more GPU runs** extend the burst test to 2x and 3x bursts with the same
  seeds and settings, for the failure-boundary map (`results/d8_burst_size/`).
* Every run completed, with >= 99.5 % clock tracking and 0 unfinished requests.
* A 20-seed trace-driven simulator agrees in direction, and a simulated fleet
  of 8 GPUs saves **7-14 %** energy on steady and bursty traffic.
* Full tables, p-values and per-replicate results:
  [`reports/CONCLUSIONS_attempt_13_15.md`](reports/CONCLUSIONS_attempt_13_15.md) and the
  *3-seed replication* page of the dashboard (`dashboard/index.html`).

### Scope

The gains are specific to **bursts**, which is what the controller was built
for. On steady traffic both controllers perform the same, and on a slow ramp
with 2.5 s-old telemetry robust spends about 2.7 % more energy because it plans
for a rise that naive also handles. The three sessions reuse seeds 41-43.
Figures are regenerated with `python docs/make_readme_figures.py` and, for the
failure map, `python src/analyze_burst_size.py --plot-multipliers 2 3 4 --fig docs/img/d8_failure_map.png`.

---

## LLM Model

**Primary model:** `Qwen/Qwen2.5-0.5B-Instruct`
- 0.5 billion parameters, instruction-tuned, by Alibaba Qwen team
- Runs in float16 on a single laptop GPU (RTX 5060)
- Small enough for rapid experimentation while generating real CUDA load

**Optional second model** (for external validity): `Qwen/Qwen2.5-1.5B-Instruct`
- Switch via: `python src/run_experiment.py --model Qwen/Qwen2.5-1.5B-Instruct`
- Keep model fixed within any experiment block so frequency is the controlled variable

---

## Repository & Frozen Version

* **Repository:** <https://github.com/Reynold1191/AMS-560---Robust-GPU-Energy-Control-for-Bursty-LLM-Inference-under-Stale-Telemetry>, branch `main`.
* **Frozen version:** the experiment code, raw logs and figures used in the final
  report are those of commit **`2cc1666`** ("Complete D8 with a burst-size failure
  map and move run scripts into scripts/"). Later commits change documentation and
  setup files only: no experiment code and no result file.
* **What the repository contains:** all source code (`src/`, `scripts/`), the 79
  GPU-free tests (`tests/`), the prompt sets (`prompts/`), the raw logs of every
  GPU run used in the report (`results/attempt_13`-`15` and `results/d8_burst_size`,
  396 runs, about 116k requests and 455k telemetry samples), earlier attempts
  (`results/attempt_1`-`12`), the conclusions (`reports/`) and the dashboard.
* **Not in the repository:** the model weights (downloaded from Hugging Face on the
  first run) and the Python environment.

---

## Architecture & Execution Path

### Components of one run

```mermaid
flowchart LR
  LG["Load generator<br/>Poisson: steady / ramp / burst"] --> Q["Request queue"]
  Q --> W["LLM worker<br/>Qwen2.5-0.5B, batch 16"]
  W --> GPU[("RTX 5060")]
  W -- latencies --> SLO["SLO tracker<br/>60 s P95 and burn"]
  Q --> OBS["Observation sampler<br/>queue, rate, P95, burn"]
  SLO --> OBS
  GPU --> NVML["NVML sampler<br/>power, clock, util"]
  OBS --> DB1["Delay buffer: aged by d"]
  NVML --> DB2["Delay buffer: aged by d"]
  DB1 --> C["Controller, 1 s loop<br/>policy + capacity floor + dwell"]
  DB2 --> C
  C -- "nvidia-smi -lgc" --> GPU
  C -.-> LOG["CSV logs"]
```

Five threads share one process. Every value the controller reads passes through a
delay buffer, so it acts on the state as it was `d` seconds ago. Its decision
reaches the GPU through `nvidia-smi` and takes about 0.7 s to settle.

### Execution path of one run

`python src/run_experiment.py --controller robust --delay-ms 2500 --workload sharp_burst --seed 41`

1. `main()` -> `config_from_args()` builds an `ExperimentConfig` (`src/config.py`);
   `get_controller()` (`src/controllers/__init__.py`) builds the policy with the
   clock list and the capacity table (`src/capacity_model.py`).
2. `_run_single()` loads the model (`src/llm_worker.py`), creates the two delay
   buffers (`src/delay_buffer.py`) and starts the NVML sampler (`src/telemetry.py`,
   every 0.1 s), the observation sampler (`src/observation.py`), the LLM worker and
   the load generator (`src/load_generator.py`). The clock is locked to the start clock.
3. After a 10 s warm-up the main thread runs the 1 s control loop:
   `delayed_state(gpu_buf, obs_buf, d)` -> `controller.decide()` (`src/controllers/base.py`:
   policy, then capacity floor and dwell) -> `_lock_clock()` (`src/gpu_clock.py`,
   `nvidia-smi -lgc`) if the clock changed -> one row in the control log.
4. After 110 s the generator stops and the queue drains for up to 60 s. Requests
   still unfinished count as SLO misses.
5. The `finally` block stops every thread and resets the clock (`nvidia-smi -rgc`).
   `metrics.run_summary()` integrates power over the measurement window and writes
   `{run_id}_telemetry.csv`, `_requests.csv`, `_control.csv`, `_config.json` and a row
   of `run_summary.csv`.

### Execution path of a full session

`python src/run_demo.py --primary-only` runs, in order: GPU timing check (phase 1)
-> clock-sensitivity benchmark that picks model, batch and base rate (1b) -> top-clock
capacity probe in the real serving stack (1c) -> fixed-clock sweep over every verified
clock (2) -> SLO calibration (3) -> oracle table (4) -> controller matrix, run order
shuffled per seed (5) -> trace-driven simulation and figures (6). Each phase calls
`src/run_experiment.py` or an analysis script as a subprocess and writes into
`results/attempt_N/`. The decision logic of each controller is described under
[Controllers](#controllers).

### Repository layout

```
ams560_gpu_control/
|-- README.md
|-- requirements.txt         # Pinned dependencies for the GPU machine
|-- requirements-dev.txt     # GPU-free development (tests, analysis)
|-- scripts/                   # Entry points (run from the repository root)
|   |-- setup.ps1              # One-time environment setup
|   |-- run_all.ps1            # Wrapper around src/run_demo.py (full matrix)
|   |-- run_d8_burst.ps1       # D8: burst-size x delay runs for the failure map
|   \-- run_tests.py           # GPU-free tests, then the stale-delay sweep figure
|-- src/                       # All experiment code (run scripts from the repository root)
|   |-- config.py              # Central experiment configuration
|   |-- gpu_clock.py           # Clock enumeration & nvidia-smi control
|   |-- telemetry.py           # NVML background sampler
|   |-- delay_buffer.py        # Stale-telemetry injection buffer
|   |-- observation.py         # Delays every controller input, shared phase timeline
|   |-- slo_budget.py          # Rolling SLO error-budget tracker
|   |-- request_queue.py       # Request dataclass + thread-safe queue
|   |-- load_generator.py      # Workload generation (steady/ramp/burst)
|   |-- llm_worker.py          # HuggingFace LLM inference worker thread
|   |-- hf_compat.py           # transformers compatibility shims
|   |-- metrics.py             # Energy (trapz), latency stats, CSV logging
|   |-- controllers/
|   |   |-- __init__.py        # Factory: get_controller(name, clocks, cfg)
|   |   |-- base.py            # BaseController + ControllerState dataclass
|   |   |-- static.py          # Static frequency (high / low baseline)
|   |   |-- naive_slo.py       # Naive SLO-aware (no age, no budget) baseline
|   |   \-- robust_delay_budget.py  # Proposed robust controller + oracle mode
|   |-- run_experiment.py      # Main CLI experiment runner
|   |-- run_demo.py            # End-to-end pipeline (sweep -> calibration -> matrix -> figures)
|   |-- check_gpu_timing.py    # Week-1 GPU checks and delay levels
|   |-- measure_timing.py      # Characterise real telemetry/clock timing (D3)
|   |-- bench_clock_sensitivity.py  # Does the clock change service time? (model/batch choice)
|   |-- capacity_model.py      # Per-clock serving capacity (feasibility floor)
|   |-- calibrate_slo.py       # SLO and static-efficient clock from the sweep
|   |-- oracle_builder.py      # Build oracle lookup table from sweep (D2 -> oracle)
|   |-- serving_sim.py         # Trace-driven replay of the serving stack
|   |-- scale_simulator.py     # Simulation grid, 1 and 8 workers (D10)
|   |-- analyze_results.py     # Post-run analysis and report figures
|   |-- analyze_burst_size.py  # D8 failure-boundary map (burst size x delay)
|   |-- make_long_prompts.py   # Builds prompts/long_context.jsonl
|   \-- experiments/
|       \-- stale_delay_sweep.py  # Midterm simulation of the stale-delay sweep
|-- tests/                     # GPU-free tests (python scripts/run_tests.py)
|-- prompts/
|   |-- long_context.jsonl     # 30 long-context prompts (main workload)
|   \-- prompts.jsonl          # Original short prompts
|-- dashboard/                 # Interactive results dashboard (python dashboard/serve.py)
|-- docs/                      # README figures, GIFs and the scripts that make them
|-- reports/
|   |-- CONCLUSIONS_attempt_13_15.md  # Final conclusions: 315-run matrix + D8 burst-size map
|   |-- CONCLUSIONS_attempt_13_14.md  # Earlier 6-replicate version (superseded)
|   |-- CONCLUSIONS_attempt_12.md     # First single-seed GPU run
|   \-- midterm/               # Midterm and proposal PDFs, figures, generator script
\-- results/
    |-- attempt_12..15/        # GPU runs: per-run CSVs, summaries, figures
    \-- d8_burst_size/         # burst-size runs + d8_failure_map.csv
```

---

## Environment & Dependencies

| Component | Tested version |
|---|---|
| OS | Windows 11, **Administrator PowerShell** (needed to lock GPU clocks) |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, driver 592.15 (any NVIDIA GPU that accepts `nvidia-smi -lgc` should work) |
| Python | 3.10.20 (Anaconda environment) |
| PyTorch | 2.11.0 + CUDA 12.8 (`torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`); RTX 50-series GPUs need the CUDA 12.8 wheels |
| LLM stack | transformers 5.5.0, accelerate 1.13.0, tokenizers 0.22.2 |
| Telemetry | nvidia-ml-py 13.610.43 (NVML) |
| Analysis | numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, matplotlib 3.10.8, pyarrow 23.0.1 |
| Tests | pytest 9.1.1 |
| Model | `Qwen/Qwen2.5-0.5B-Instruct`, float16, downloaded from Hugging Face on the first run |
| Optional | Node 22+ and Edge or Chrome, only to regenerate the explainer GIFs |

Dependency files:

* `requirements.txt`: pinned versions for the GPU machine (install PyTorch first, see below).
* `requirements-dev.txt`: GPU-free development (tests and analysis from the committed logs);
  works on Windows, macOS and Linux.

Install everything with the setup script from an **Administrator PowerShell**:

```powershell
.\scripts\setup.ps1
```

It checks the driver, installs PyTorch with CUDA 12.8 and `requirements.txt`,
verifies that CUDA works and that clocks can be locked, and runs the GPU-free tests.
The manual equivalent:

```powershell
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Hardware checks: the GPU must support clock locking (`nvidia-smi -lgc`), and clock
control needs an Administrator terminal. Before a GPU run: plug in AC power, set the
Windows power mode to Best performance and close heavy apps. Decode is CPU-bound, so
the CPU state changes batch time by up to ~35 %.

---

## Reproduction Procedure

All commands run from the repository root.

**Step 1. Get the code.**

```powershell
git clone https://github.com/Reynold1191/AMS-560---Robust-GPU-Energy-Control-for-Bursty-LLM-Inference-under-Stale-Telemetry.git
cd AMS-560---Robust-GPU-Energy-Control-for-Bursty-LLM-Inference-under-Stale-Telemetry
```

**Step 2. Set up** (Administrator PowerShell, see [Environment & Dependencies](#environment--dependencies)):
`.\scripts\setup.ps1`.

**Step 3. Run the tests without a GPU** (about 1 min):

```powershell
python scripts/run_tests.py
```

Expected: `79 passed`, then the midterm stale-delay sweep figure in `results/stale_delay_sweep/`.

**Step 4. Regenerate every reported number from the committed logs** (no GPU, about 1 min):

```powershell
python docs/make_readme_figures.py                    # README figures 1-3 and savings vs max clock
python src/analyze_burst_size.py --plot-multipliers 2 3 4 --fig docs/img/d8_failure_map.png   # D8 map and boundary table
python dashboard/build_replication.py                 # paired statistics over the 315 runs
```

`build_replication.py` prints `sharp_burst energy lower in 35/36 pairs` and writes the
statistics shown on the dashboard's 3-seed replication page.
`analyze_burst_size.py` prints the boundary table of the README (naive safe up to 2x,
robust up to 3x at every delay) and the energy change vs naive per burst size. It
averages over delay cells, so at 3x it prints -5.3 %; the -5.2 % in the README is the
mean over the 12 seed pairs.

**Step 5. Re-run the experiments on the GPU** (Administrator PowerShell):

```powershell
python src/run_demo.py --quick                          # smoke test, 1 seed, burst only (~1 h)
python src/run_demo.py --repeat-3seed 3 --skip-gpu-check   # the 315-run matrix: 3 sessions x 105 runs (~4.5 h each)
.\scripts\run_d8_burst.ps1                              # D8 burst-size runs, 81 runs (~3 h)
python src/scale_simulator.py --results-dir results/attempt_12 --slo-target 5.0 --base-rate 1.8 --n-workers 1 8 --seeds 20
```

Each session writes a new `results/attempt_N/`. Then rerun Step 4 with
`--attempts attempt_N attempt_N+1 attempt_N+2` for `make_readme_figures.py` and
`build_replication.py` to analyse the new sessions.

| Result in the report / README | Command | Output |
|---|---|---|
| Timing (NVML refresh, clock settling) | `python src/measure_timing.py` | `results/timing_characterisation.json` |
| Clock sweep table | phase 2 of `run_demo.py` | `results/attempt_N/sweep_summary.csv` |
| Burst misses, energy pairs, ablation, savings vs max clock | Step 5 matrix, then `docs/make_readme_figures.py` | `docs/img/*.png` |
| Paired tests (sign test, Wilcoxon, Fisher) | `dashboard/build_replication.py` | `dashboard/data/replication.js` |
| D8 failure map and boundary table | `scripts/run_d8_burst.ps1`, then `src/analyze_burst_size.py` | `results/d8_burst_size/d8_failure_map.csv`, `docs/img/d8_failure_map.png` |
| Scale-out simulation (D10) | `src/scale_simulator.py` | `sim_runs.csv`, `sim_summary.csv` |

---

## Verification & Ownership

### How the results are verified

* **Tests.** `python scripts/run_tests.py` runs 79 GPU-free pytest tests. Among
  others they check that queue, P95 and burn are delayed and not only power; that the
  capacity floor blocks infeasible clocks; that the visibility wait scales with age;
  that the forecast steps up on a stale surge before the floor does; that a stale P95
  after a burst does not pin the top clock; that `robust_v1` is the old controller;
  the risk-threshold validation; the matrix plan; and that the simulator reproduces
  the delay effect.
* **Self-checks in every GPU run.** Clock tracking (requested vs observed clock,
  >= 99.5 % in every final run), unfinished requests (0 in all 315 matrix runs), and a
  `_config.json` with the effective thresholds, weights and capacity table next to
  each run's CSVs. `paired_summary.csv` flags any seed that is missing a pair.
* **Paired design.** Naive and robust always get the same seed, so they face the same
  arrival times; run order is shuffled within each seed. Claims rest on run-level
  paired tests (sign test, Wilcoxon), not on request counts.
* **Replication.** Three separate sessions (attempt_13-15) reproduce the same
  direction in every sharp_burst condition; per-replicate numbers are in
  `reports/CONCLUSIONS_attempt_13_15.md`.
* **Independent check.** The trace-driven simulator (`src/serving_sim.py`) agrees in
  direction with the GPU.
* **Re-derivation.** Step 4 of the [Reproduction Procedure](#reproduction-procedure)
  recomputes every headline number from the committed logs in about a minute.

### Ownership

| Member | Owns | Main files |
|---|---|---|
| Nirzaree Devasthale | Configuration, request queue, delay buffer, SLO error-budget tracker, static controllers, controller factory | `src/config.py`, `src/request_queue.py`, `src/delay_buffer.py`, `src/slo_budget.py`, `src/controllers/static.py`, `src/controllers/__init__.py` |
| Priyanshi Jain | Controller interface, naive baseline, first robust controller (risk score, now `robust_v1`) | `src/controllers/base.py`, `src/controllers/naive_slo.py`, `src/controllers/robust_delay_budget.py` (v1) |
| Quynh Tran | Metrics collector, energy integration, analysis plots, oracle table | `src/metrics.py`, `src/analyze_results.py`, `src/oracle_builder.py` |
| Yongeun | Load generator, first scale-out simulator | `src/load_generator.py`, `src/scale_simulator.py` |
| Thai Toan Tran | GPU testbed, LLM worker, experiment runner, pipeline, timing and calibration, capacity floor, robust v2, serving simulator, D8, dashboard | `src/gpu_clock.py`, `src/telemetry.py`, `src/llm_worker.py`, `src/observation.py`, `src/run_experiment.py`, `src/run_demo.py`, `src/capacity_model.py`, `src/serving_sim.py`, `src/analyze_burst_size.py`, `scripts/`, `dashboard/` |

Shared files: `src/controllers/robust_delay_budget.py` (v1 by Priyanshi Jain, v2
forecast and lag-aware rules by Thai Toan Tran); `src/load_generator.py`,
`src/metrics.py`, `src/analyze_results.py` and `src/scale_simulator.py` were later
aligned with the runner by Thai Toan Tran. The per-file history is on the dashboard's
*Team & code* page and in `git log`.

---

## Command Reference

### End-to-end hardware run (Administrator PowerShell)

```powershell
python src/run_demo.py --quick      # 1 seed, sharp_burst only (~1 h) -- run this first
python src/run_demo.py --seeds 42   # 1 seed, all workloads (~2 h)
python src/run_demo.py --primary-only   # proposal run: 24 primary conditions x 3 paired seeds (~3.5-4 h)
python src/run_demo.py              # 3 paired seeds, all blocks (~4.5-5 h)
```

Pipeline: GPU timing check -> fixed-clock sweep (every verified clock, sharp
burst) -> `src/calibrate_slo.py` (SLO = 1.5x worst P95 at the top clock, 5% budget;
stops if the clock barely changes latency) -> oracle table -> controller
matrix (run order shuffled per seed) -> simulation -> figures. `.\scripts\run_all.ps1`
is a thin wrapper (`-QuickTest`, `-Demo`). Reuse a finished sweep with
`--sweep-from results\attempt_N`. Run several attempts back to back with
`python src/run_demo.py --repeat-1seed 1 --repeat-3seed 1 --skip-gpu-check`.

Before a run: plug in AC, set Windows power mode to Best performance and close
heavy apps. Decode is CPU-bound, so the CPU state changes batch time by up to ~35 %.

What the controller sees: every input (NVML sample AND queue length, P95,
budget burn, arrival stats) is delayed by `--delay-ms`; see `src/observation.py`.
Delay levels `[0, 500, 1250, 2500]` ms come from the measured NVML refresh
(~500 ms) and clock/power settling (~1.25 s) in `results/gpu_check/`.

### Individual Runs

```powershell
# Robust controller, 500 ms delay, sharp burst
python src/run_experiment.py --controller robust --delay-ms 500 --workload sharp_burst

# Naive SLO controller, 0 delay, steady workload
python src/run_experiment.py --controller naive_slo --delay-ms 0 --workload steady

# Fixed-frequency sweep (Deliverable D2)
python src/run_experiment.py --sweep-clocks

# Ablation: remove telemetry-age term
python src/run_experiment.py --controller robust --delay-ms 500 --no-age

# Ablation: remove error-budget term
python src/run_experiment.py --controller robust --delay-ms 500 --no-budget
```

### Risk-threshold calibration

The single-run CLI accepts `--robust-high-risk-thresh` and
`--robust-low-risk-thresh`. Defaults remain **0.65 / 0.30**, matching the
recorded GPU experiments. Both values must satisfy `0 <= low < high <= 1`.
They are forwarded to robust v2, robust v1, the age/budget ablations, and the
oracle's fallback policy. Naive and static policies do not use them.

Every new single run saves `<run_id>_config.json` beside its CSVs and log. It
contains the full config plus the effective controller thresholds, weights,
forecast settings and capacity table. The CSV column format stays the same,
so existing results and analysis remain readable. The run log also prints the
effective thresholds. The existing `run_demo.py` pipeline retains the defaults.

Example paired calibration on the RTX laptop (Administrator PowerShell):

```powershell
$riskArgs = @(
    "--controller", "robust", "--workload", "sharp_burst",
    "--seed", "44", "--delay-ms", "1250",
    "--model", "Qwen/Qwen2.5-0.5B-Instruct",
    "--batch-size", "16", "--prompts-file", "prompts/long_context.jsonl",
    "--slo-target", "5.0", "--budget-ratio", "0.05",
    "--base-rate", "1.8", "--burst-multiplier", "4",
    "--duration", "120", "--warmup", "10",
    "--capacity-file", "results/attempt_15/capacity.json"
)
python src/run_experiment.py @riskArgs `
    --robust-high-risk-thresh 0.65 --robust-low-risk-thresh 0.30 `
    --results-dir results/risk_calibration/baseline
python src/run_experiment.py @riskArgs `
    --robust-high-risk-thresh 0.35 --robust-low-risk-thresh 0.30 `
    --results-dir results/risk_calibration/candidate
```

Use fresh output folders for each calibration session. Repeat the pair for
seeds **44, 45, 46** and delays **1250, 2500 ms** (12 runs), alternating which
setting runs first. Keep the other inputs identical within every pair. The
example uses attempt_15's measured capacity table and workload settings; use
the same source table for both settings. Compare J/token, overall and burst
miss rates, rolling budget burn, and clock changes before selecting a setting.
The 0.35 / 0.30 candidate comes from exploratory simulator screening; it has
not been validated on the GPU and does not replace the published defaults.

### Failure boundary over burst size (Deliverable D8)

The full matrix runs every burst at 4x. `scripts/run_d8_burst.ps1` adds the other
burst sizes with every other setting unchanged (base rate 1.8 req/s, batch 16,
SLO 5 s / 5 % budget, 120 s runs, attempt_15's capacity table): naive and robust
at 0 / 0.5 / 1.25 / 2.5 s delay plus a max-clock reference, seeds 41-43, run
order shuffled within each seed. Finished runs are skipped, so it can be
restarted after a stop.

```powershell
.\scripts\run_d8_burst.ps1 -DryRun                 # list the runs
.\scripts\run_d8_burst.ps1                         # default bursts 2x, 3x, 5x (~3 h, Administrator)
.\scripts\run_d8_burst.ps1 -Multipliers 3 -Seeds 41   # one slice
python src/analyze_burst_size.py                   # map, boundary table, energy vs naive
```

`src/analyze_burst_size.py` pools these runs with the 4x runs of attempt_13-15
and counts burst-phase late requests the same way as the headline numbers
(unfinished requests count as late). It writes `d8_failure_map.csv` and
`fig_d8_failure_map.png` to `results/d8_burst_size/`. At 5x the burst peak
(9.0 req/s) is above what the top clock can serve (about 8 req/s), so that
level is kept in the CSV as a stress reference; the README figure draws 2x-4x.

### Timing Characterisation (Deliverable D3)

```powershell
python src/measure_timing.py
```

### Scale-Out Simulation (Deliverable D10)

```powershell
python src/scale_simulator.py --results-dir results/attempt_12 --slo-target 5.0 --base-rate 1.8 --n-workers 1 8 --seeds 20
```

Trace-driven (`src/serving_sim.py`): measured batch times and per-clock power,
every controller input delayed, 20 paired seeds. Writes `sim_runs.csv` and
`sim_summary.csv` (with robust - naive paired differences).

### Analysis and Figures

```powershell
python src/analyze_results.py --results-dir results/attempt_12 --slo-target 5.0
```

### Results Dashboard

Double-click `dashboard/index.html` (works offline, no server needed), or:

```powershell
python dashboard/serve.py                 # opens http://localhost:8560/dashboard/
python dashboard/serve.py --rebuild       # re-pack the showcase seed first
```

Interactive pages: overview and conclusions, naive vs robust per condition,
a second-by-second run explorer (true vs delayed signals, clock, power,
per-request latency), ablation, testbed characterisation, simulation, report
figures, a 3-seed replication page, and a team & code guide. Needs only
Python; Plotly is vendored in `dashboard/vendor/`.

The single-run pages (overview, results, run explorer, ablation, testbed,
figures) show one showcase replicate, **attempt_13 seed 41**, chosen because it
shows the typical pattern cleanly; every such page says so. The replication
page uses all replicates and carries the statistics. To rebuild:

```powershell
python dashboard/build_data.py --attempt results/attempt_13 --seed 41
python dashboard/build_explainers.py      # data for the two explainer animations
python docs/make_explainer_gifs.py        # README GIFs (needs Node 22+ and Edge/Chrome)
python dashboard/build_replication.py --attempts attempt_13 attempt_14 attempt_15
```

`index.html?attempt=attempt_12` still opens the older single-seed run.

### Final results

Headline results with figures: [Results at a Glance](#results-at-a-glance).
Details: [`reports/CONCLUSIONS_attempt_13_15.md`](reports/CONCLUSIONS_attempt_13_15.md)
(three 3-seed repeats, 315 runs, plus the D8 burst-size map) and
[`reports/CONCLUSIONS_attempt_12.md`](reports/CONCLUSIONS_attempt_12.md) (first single-seed run).

---

## Controllers

| Name | Description |
|------|-------------|
| default | No clock locking -- NVIDIA driver manages frequency |
| static_high | Locked to highest supported clock |
| static_low | Locked to lowest feasible clock |
| naive_slo | Adapts to P95 latency + queue from delayed telemetry; ignores age/budget |
| robust | Uses telemetry age AND error-budget burn rate as explicit risk signals, plus age-compensated forecast and lag-aware P95 (v2) |
| robust_v1 | Ablation: robust without the forecast and lag-aware P95 (first robust design) |
| robust_no_age | Ablation: robust that does not know the telemetry age |
| oracle | Fresh-telemetry upper bound using pre-measured frequency lookup table |

### Robust Controller Risk Score

```
risk = 0.30 * q_norm + 0.35 * age_norm + 0.20 * burn_norm + 0.15 * cv_norm

q_norm    = min(queue_len / 10, 1)
age_norm  = min(telemetry_age_ms / 5000, 1)   <- KEY: staleness signal (largest weight)
burn_norm = min(error_budget_burn / 3, 1)      <- KEY: long-horizon reliability
cv_norm   = min(arrival_cv / 2, 1)
```

Priority rules:
1. Emergency  (P95 > SLO OR burn > 2.0) -> up-clock by +2 (bypasses dwell)
2. High risk  (risk > 0.65)             -> up-clock by +1
3. Safe       (risk < 0.30 AND P95 < 0.70 * (1 - 0.5 * age_norm) * SLO) -> down-clock by -1,
              but only once the last clock change can be visible in the telemetry:
              time since change >= telemetry age + 0.7 s clock settling + one batch time
4. Hold       otherwise

### Capacity floor (all dynamic controllers)

`src/capacity_model.py` fits full-batch service time `t(f) = A + B/f` to the
clock-sensitivity benchmark (within 2 % at 180/1147/2122 MHz) and gives each clock a
capacity `batch / t(f)`. `naive_slo`, `robust` and the robust ablations never run a
clock whose capacity is below 1.25 x the (delayed) observed arrival rate. Static
controllers have no floor.

### Naive vs robust v1 vs robust v2

All three read the same delayed inputs (queue, P95, arrival rate, error-budget burn)
and share the same capacity floor. They differ in what they do with the age of that
data.

| | `naive_slo` | `robust_v1` | `robust` (v2, final) |
|---|---|---|---|
| Knows how old its data is | No | Yes | Yes |
| Steps up when | P95 > SLO (+1) | P95 > SLO or burn > 2 (+2), or risk score > 0.65 (+1) | Same as v1, plus a **forecast**: when the queue surges it rolls rate and queue forward over *telemetry age + 0.7 s settling* and jumps straight to the clock that covers that demand |
| Steps down when | P95 < 0.8 x SLO and the queue is empty | Risk < 0.30, P95 under a headroom that shrinks as the data gets older, and only once its last change can be visible in the data (age + settling + one batch) | Same as v1, plus a **lag-aware** step down: once the queue has been empty for the whole blind window, the 60 s P95 and burn are treated as history |
| After a burst | Stays at 2122 MHz while the 60 s P95 window is above the SLO | Same as naive | Returns to a low clock as soon as the queue is empty |

**Why v1 was not enough.** On the GPU, v1 made the same clock choices as naive.
Every up-step came from the shared capacity floor, which reads a 10 s arrival
rate that is itself 2.5 s old, so both reacted to the burst at the same moment.
After the burst both kept the top clock because the slow P95 window still looked
bad. v2 fixes both ends: the forecast reacts before the rate catches up, and the
lag-aware rule stops paying for a P95 that only describes the past.

Pooled over 9 replicates at 2500 ms delay (sharp_burst):

| | naive_slo | robust_v1 | robust_no_age | robust (v2) |
|---|---|---|---|---|
| Burst requests late | 49.4 % | 49.0 % | 33.2 % | **5.6 %** |
| Energy (J/token) | 0.435 | 0.434 | 0.420 | **0.414** |
| Clock changes per run | 4 | 4 | 15.4 | 7.8 |

`robust_no_age` is v2 without knowing the age (it forecasts over settling only). It
removes part of naive's misses but changes clock twice as often as v2, so knowing the
age is what makes the forecast work.

---

## Experiment Matrix (per seed)

| Block | Controllers | Delays (ms) | Workloads |
|-------|-------------|-------------|-----------|
| Primary | naive_slo, robust | 0, 500, 1250, 2500 | steady, ramp, sharp_burst |
| Reference | static_high | 0 | all three |
| Ablation | robust_v1, robust_no_age | 0, 500, 1250, 2500 | sharp_burst |
| Reference | static_efficient (from calibration) | 0 | all three |
| Reference | oracle (fresh telemetry) | 0 | sharp_burst |

Each run: 10 s warm-up + 110 s measurement (40 s steady, 20 s burst at 4x,
50 s recovery). Unfinished requests count as misses.

**Workload: long-context requests** (`prompts/long_context.jsonl`, built by
`src/make_long_prompts.py`): ~0.75-1.3k-token documents (service logs, sales
tables, meeting notes) with 16-32-token answers. On this laptop every CUDA
kernel launch costs ~49 us of CPU time, so decode runs at ~57 ms/step at *any*
GPU clock (GPU 12-18 % busy); short-prompt chat requests give DVFS nothing to
trade. Prefill of long prompts is GPU-bound (77-92 % busy), so service time
follows the clock. `src/bench_clock_sensitivity.py` (phase 1b of `src/run_demo.py`)
locks 180 / 1147 / 2122 MHz, picks the batch size with the largest
slow/fast ratio (>= 1.5x required), and sets the base rate to 30 % of the
top-clock capacity.

---

## Deliverables Checklist

| ID | Deliverable | Script |
|----|------------|--------|
| D1 | Experiment harness + guaranteed clock reset | src/run_experiment.py |
| D2 | Fixed-frequency characterisation | --sweep-clocks flag |
| D3 | Real timing characterisation | src/measure_timing.py |
| D4 | Workload suite (steady/ramp/burst) | src/load_generator.py |
| D5 | Delay injector (0-2500 ms + jitter) | src/delay_buffer.py, src/observation.py |
| D6 | Baselines + oracle | src/controllers/ |
| D7 | Robust controller with acceptance tests | src/controllers/robust_delay_budget.py |
| D8 | Failure-boundary analysis (burst size x delay) | scripts/run_d8_burst.ps1, src/analyze_burst_size.py |
| D9 | Ablation + non-redundancy | --no-age / --no-budget flags |
| D10 | Scale-out simulation + reproducibility | src/scale_simulator.py |

---

## Output Logs (in results/)

| File | Contents |
|------|----------|
| {run_id}_telemetry.csv | t, power_w, graphics_mhz, sm_mhz, util_pct, temp_c, phase |
| {run_id}_requests.csv | request_id, arrival_t, finish_t, latency_s, slo_miss, ... |
| {run_id}_control.csv | t, selected_mhz, telemetry_age_ms, queue_len, burn_rate, ... |
| run_summary.csv | One row per run: j_per_token, p95, miss_rate, recovery_s, ... |
| sweep_summary.csv | Fixed-clock sweep energy/latency characterisation |
| oracle_table.csv | Per-bucket minimum feasible clocks |
| timing_characterisation.json | NVML update rates, command latencies |

---

## Figures Produced

1. Telemetry delay vs J/token (per controller)
2. Telemetry delay vs SLO miss rate (with budget line)
3. Burst time-series (queue, clock, age, P95)
4. Cumulative energy over time
5. Error-budget burn rate over time
6. Energy gap from oracle
7. Failure boundary heatmap (delay x burst intensity)
8. Ablation comparison

---

## References

1. throttLL'eM (2024): https://arxiv.org/abs/2408.05235
2. GreenLLM (2025): https://arxiv.org/abs/2508.16449
3. EcoInfer (2026): https://www.mdpi.com/2079-9292/15/10/2139
4. BEAM MLSys (2026): https://proceedings.mlsys.org/paper_files/paper/2026/hash/eb3c42ddfa16d8421fdba13528107cc1-Abstract-Conference.html
5. KAIROS (2026): https://arxiv.org/abs/2604.16682
6. Google SRE Book: https://sre.google/sre-book/service-level-objectives/
7. NVIDIA nvidia-smi: https://docs.nvidia.com/deploy/nvidia-smi/index.html
