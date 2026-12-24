# standtwin-marl: replication package

Code, data and trained policies of the article *Real-time airport stand reassignment with multi-agent learning in a digital twin*, submitted to Communications in Transportation Research (COMMTR).

The package contains an open, data-driven digital twin of the apron of Charlotte Douglas International Airport
(CLT), built from public flight records and the OpenStreetMap stand layout, a delay-scenario generator
(`delaygen`), multi-agent reinforcement learning policies for real-time stand reassignment (MAPPO and variants),
the baselines (static plan, greedy heuristics, rolling-horizon CP-SAT), the trained policies, the evaluation
results and the scripts that produce every table and result figure of the article.

## Contents

```
configs/default.yaml          all parameters (time split, twin, costs, policy, PPO)
data/raw/bts_clt/             BTS On-Time Performance extracts for CLT, 2023 and 2024 (parquet)
data/raw/osm/clt_map.osm      OpenStreetMap extract of the airport (© OpenStreetMap contributors, ODbL)
data/processed/               paired turnarounds, daily regimes, calibrated generator parameters (2023)
data/layout/clt_stands.csv    stands derived from OpenStreetMap (concourse, maximum category, walking distance)
delaygen/                     delay-scenario generator (calibration, generation, validation)
standtwin/                    digital twin, plan, baselines, MARL model and training, evaluation
experiments/                  experiments E1-E5, tables and figures
results/models/               trained policies (all seeds)
results/eval_*.csv            per-day evaluation results on the 122 test days of 2024
results/tables/, figures/     tables and figures as produced by the scripts
reproduction_check/           outputs of a full clean reproduction (evaluations, tables, comparison)
tests/                        invariants of the simulator
REPLICATION_EXPLANATORY_FILE.docx
```

## Environment

Python 3.12 (tested with 3.12.8 on Windows 11, 8 CPU cores, no GPU).
Tested package versions: numpy 2.5.3, pandas 3.0.3, pyarrow 24.0.0, scipy 1.17.1, torch 2.14.0 (CPU),
ortools 9.15, PyYAML 6.0.2, matplotlib 3.11.0, pytest 9.1.1.

```
pip install -r requirements.txt          # minimum versions
pip install -r requirements-tested.txt   # exact versions tested with this package
```

## Reproduce the results

`results/` holds the published policies, evaluations, tables and figures. By default the scripts skip whatever
already exists in their output directory, so that an interrupted run can resume. **Always use a new output directory
(`--out`) to reproduce the experiments**: nothing is skipped, no file has to be deleted, and `results/` is not
modified. All commands are run from the package root and are the same in PowerShell, cmd and bash.

### A. Full clean reproduction (about 4.5 h on 8 cores)

On Windows, one command runs every stage and compares the outcome with the published values:

```
powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1 -Out replication
```

The same stages, one by one, on any system:

```
python -m pytest tests -q                                             # simulator invariants
python -m experiments.run_all --stage train --out replication         # 17 training runs, 5-15 min each, about 2.2 h
python -m experiments.run_all --stage eval --out replication          # experiments E1-E5, about 2.4 h
python -m experiments.make_tables --out replication                   # Tables 1-3
python -m experiments.fig_ctr --out replication                       # Figs. 3 and 4
python -m experiments.fig_layout_real --out replication               # Fig. 2
python -m experiments.compare_results --out replication               # reproduced against published costs
```

### B. New evaluation of the published policies, without training (about 2.4 h)

```
powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1 -Out replication_eval -SkipTraining
```

or add `--models results/models` to the evaluation command above.

### C. Tables and figures from the published evaluations (about 1 min)

```
python -m experiments.make_tables
python -m experiments.fig_ctr
python -m experiments.fig_layout_real
```

### Options and error handling

* `--force` (`-Force` in PowerShell) recomputes everything in the chosen output directory instead of resuming.
  `run_all --force` without `--out` overwrites the published files in `results/`.
* `run_pipeline.ps1 -Quick` checks the whole chain in about 20 min (one training update, 4 test days); its values are
  not meaningful.
* `run_pipeline.ps1` stops at the first stage that fails, writes `FAILED` with the exit code in
  `<out>/pipeline.log`, and returns that exit code. `all done` is written only if every stage succeeded.
* `run_all` returns an error if a training run fails, if one of the 17 trained policies is missing or if an evaluation
  is incomplete; `make_tables` returns an error if an evaluation file is missing.

### Training runs

| Policy | Training scenarios | Seeds | Runs |
|---|---|---|---|
| MAPPO (proposed) | full generator | 0, 1, 2 | 3 |
| MAPPO | without propagation; independent delays; historical 2023 days | 0, 1 for each | 6 |
| IPPO | full generator | 0, 1 | 2 |
| PPO single agent | full generator | 0, 1 | 2 |
| MAPPO, raw team reward | full generator | 0 | 1 |
| MAPPO-DR (closure randomisation) | full generator | 0, 1, 2 | 3 |
| **Total** | | | **17** |

### Experiments (same labels as in the article)

| Label | Content | Output |
|---|---|---|
| E1 | All methods on the 122 test days of 2024 | `eval_main.csv` |
| E2 | Realism of the training scenarios (four sources) and simulation-to-reality gap | `eval_main.csv`, `eval_simgap.csv` |
| E3 | Architecture (MAPPO, IPPO, single agent) and credit assignment | `eval_main.csv` |
| E4 | 10% and 20% of the contact stands closed | `eval_closure10.csv`, `eval_closure20.csv` |
| E5 | Arrival-estimate error, sigma0 = 5 and 20 min (10 min in E1) | `eval_sigma5.csv`, `eval_sigma20.csv` |

### Expected differences between runs

* The static plan and the greedy heuristics are deterministic.
* The CP-SAT baseline has a wall-clock limit of 2 s per call, so its result depends slightly on the machine.
* When the published policies were trained, the actions sampled in the parallel workers were not seeded. Newly trained
  policies therefore differ slightly from the published ones. One seed per episode has since been added: two new
  training runs with the same number of workers, library versions and machine give identical policies.
* Decision times (ms) depend on the hardware.

A full clean reproduction (command A, 23 December 2026, same machine) gave the values below; all its outputs except
the trained policies are in `reproduction_check/`. Heuristics are identical to the published values, CP-SAT differs by
0.05% at most.

| Quantity (122 test days of 2024) | Published | Reproduced |
|---|---|---|
| MAPPO, mean daily cost | 3,450 | 3,557 |
| MAPPO against rolling CP-SAT | -18.1% | -15.6% |
| MAPPO against the best heuristic (B1t) | -13.5% | -10.9% |
| Reassignments, MAPPO against CP-SAT | -38% | -36% |
| MAPPO against CP-SAT, sigma0 = 20 min | -33% | -31% |
| Days on which MAPPO is cheaper than CP-SAT | 121 | 120 |

The advantage over the baselines is reproduced with a smaller size. The differences between learned policies
(MAPPO, IPPO, single agent, MAPPO-DR, scenario sources) are of the order of the variation between training runs, and
their ranking is not stable.

### Known issue: the ablation "without propagation" (Table 2)

The digital twin never lets an aircraft leave before its arrival at the stand plus the minimum turnaround time
(`standtwin/twin/simulator.py`, `_try_board`). The propagation rule of the generator applies the same bound with the
same turnaround times (44, 47 and 60 min). The sources `proposed` and `noprop` therefore produce the same simulated
days, and with the same seed they now give identical policies. The difference published in Table 2 (+2.7% without
propagation) is variation between training runs, not an effect of propagation, and must not be interpreted. The check
takes about one minute:

```
python -m experiments.check_scenario_sources
```

The other sources (independent delays, historical days) are not affected.

| Article item | Produced by | Output |
|---|---|---|
| Table 1 (comparison on 122 real days of 2024) | `experiments.make_tables` | `results/tables/T_main.csv` |
| Table 2 (realism of the training scenarios) | `experiments.make_tables` | `results/tables/T_realism.csv` |
| Table 3 (stress tests) | `experiments.make_tables` | `results/tables/T_stress.csv` |
| Fig. 2 (stands of CLT) | `experiments.fig_layout_real` | `results/figures/fig_layout_real.*` |
| Fig. 3 (daily cost distribution) | `experiments.fig_ctr` | `fig_box_ctr.*` |
| Fig. 4 (sensitivity to estimate error and closures) | `experiments.fig_ctr` | `fig_sensitivity_ctr.*` |

Fig. 1 is a conceptual diagram of the framework and is not produced by code.

## Data sources

* Bureau of Transportation Statistics, Reporting Carrier On-Time Performance (public domain): arrivals and
  departures at CLT, 2023-2024. The full monthly files (about 660 MB) are not included; the CLT extracts and the
  reconstructed turnarounds are. `delaygen/data/loaders.py` downloads the raw files again if needed.
* FAA aircraft registry: aircraft category, already merged into `data/processed/rotations_CLT.parquet`.
* OpenStreetMap: gates (`aeroway=gate`) and parking positions (`aeroway=parking_position`) of CLT, extracted
  through the OSM API on 8 October 2026 (ODbL).

## Main modelling assumptions

* Concourse use: A all carriers; B, C, D American Airlines group; E regional carriers of the group; D is the only
  wide-body contact concourse; remote stands accept all categories.
* Daily cost: 4 x waiting minutes + 10 per reassignment + 20 if late (< 20 min before arrival) + 30 if moved to
  an unplanned remote stand.
* Day-before plan: cost-greedy first fit, most constrained categories first (wide-body, narrow-body, regional).
* BTS records neither the gate used nor successive arrival estimates: the estimate error is modelled as
  sigma(h) = sigma0 (h/60)^0.5 with sigma0 = 10 min and tested in sensitivity (5, 10, 20 min).

`README_fr.md` is the original French version of this file.

## Data and code availability

The same material is deposited on ETS-Data, the data repository of Communications in Transportation Research
(dataset ID ETS-Data-26-00140). The delay-scenario generator is also available separately at
https://github.com/dohabanoui/stand-delay-generator.

## Licence

Code: MIT licence (see `LICENSE`). BTS data are in the public domain; OpenStreetMap data are
© OpenStreetMap contributors and available under the Open Database Licence (ODbL).

## How to cite

The article is under review. Until it is published, please cite this repository:

Banoui, D., Bousselham, A., Mestari, M., Saouabe, A., Tizra, K., 2026. Real-time airport stand reassignment
with multi-agent learning in a digital twin: code and data. https://github.com/dohabanoui/standtwin-marl
