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
tests/                        invariants of the simulator
REPLICATION_EXPLANATORY_FILE.docx
```

## Environment

Python 3.12 (tested with 3.12.8 on Windows 11, 8 CPU cores, no GPU).
Tested package versions: numpy 2.5.3, pandas 3.0.3, pyarrow 24.0.0, scipy 1.17.1, torch 2.14.0 (CPU),
ortools 9.15, PyYAML 6.0.2, matplotlib 3.11.0, pytest 9.1.1.

```
pip install -r requirements.txt
```

## Reproduce the results

From the package root:

```
python -m pytest tests -q                                   # simulator invariants
python -m experiments.run_all --stage train                 # trains all policies (about 14 x 7 min on 8 cores)
python -m experiments.run_all --stage eval --which e1,gap,e4,e5   # evaluations on the 2024 days (about 1.5 h)
python -m experiments.make_tables                           # Tables 1-3 (results/tables) and summary figures
PYTHONPATH=. python experiments/fig_ctr.py results/figures  # Figs. 3 and 4 of the article
python -m experiments.fig_layout_real                       # Fig. 2 of the article
```

On Windows, `scripts/run_pipeline.ps1` runs training, evaluation and tables in sequence and resumes where it
stopped. Trained policies and evaluation results are already included, so the tables and figures can be
regenerated directly with the last three commands, without retraining.

| Article item | Produced by | Output |
|---|---|---|
| Table 1 (comparison on 122 real days of 2024) | `experiments.make_tables` | `results/tables/T_main.csv` |
| Table 2 (realism of the training scenarios) | `experiments.make_tables` | `results/tables/T_realism.csv` |
| Table 3 (stress tests) | `experiments.make_tables` | `results/tables/T_stress.csv` |
| Fig. 2 (stands of CLT) | `experiments.fig_layout_real` | `results/figures/fig_layout_real.*` |
| Fig. 3 (daily cost distribution) | `experiments/fig_ctr.py` | `fig_box_ctr.*` |
| Fig. 4 (sensitivity to estimate error and closures) | `experiments/fig_ctr.py` | `fig_sensitivity_ctr.*` |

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
