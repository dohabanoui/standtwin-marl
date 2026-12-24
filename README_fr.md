# standtwin-marl

Jumeau numérique de l'aire de stationnement de l'aéroport de Charlotte (CLT) et réaffectation dynamique des
stands par apprentissage par renforcement multi-agents (MAPPO), entraîné sur des scénarios de retards calibrés
(générateur `delaygen`, article DASA'26) et testé en rejouant les journées réelles BTS de 2024.

Code de l'article journal : *Multi-agent reinforcement learning for real-time airport stand reassignment in a
data-driven digital twin trained on calibrated delay scenarios* (D. Banoui et al., 2IACS, ENSET Mohammedia, UH2C).

## Contenu

```
configs/default.yaml        paramètres (découpage temporel, jumeau, coûts, politique, PPO)
data/
  raw/bts_clt/              extraits BTS On-Time Performance pour CLT, 2023 et 2024 (parquet)
  raw/osm/clt_map.osm       extrait OpenStreetMap de l'aéroport (© contributeurs OSM, ODbL)
  processed/                rotations appariées, régimes journaliers, paramètres du générateur (2023)
  layout/clt_stands.csv     stands dérivés d'OSM (jetée, catégorie max, distance à l'atrium)
delaygen/                   générateur de scénarios de retards (DASA'26), inclus tel quel
standtwin/
  data/layout_osm.py        lecture OSM -> configuration des stands
  data/days.py              journées, horaires réels, sources de scénarios (réel, complet, sans propagation, indépendant)
  twin/plan.py              compatibilités rotation–stand–compagnie, plan de la veille
  twin/simulator.py         simulateur à événements discrets (ETA, arrivées, départs, attentes), requêtes de décision
  policies/baselines.py     B0 statique, B1 glouton, B1r réactif, B1t glouton à seuil, B2 CP-SAT en horizon glissant
  marl/model.py             encodeur à attention rotation–candidats, acteur pointeur, critique centralisé / local
  marl/mappo.py             entraînement MAPPO / IPPO / PPO agent unique (collecte parallèle, GAE, validation)
  eval/episode.py           construction d'une journée simulée
  eval/run_eval.py          évaluation appariée multi-processus
experiments/                scripts des expériences E1–E5, tables et figures
results/                    sorties (modèles, CSV, tables LaTeX, figures)
tests/                      tests d'invariants du simulateur
```

## Installation

Python 3.12. `pip install -r requirements.txt`. Pas de GPU nécessaire (entraînement sur 8 cœurs CPU).

## Reproduire

`results/` contient les politiques et résultats publiés. Pour une reproduction propre, utiliser toujours un nouveau
dossier de sortie (`--out`) : rien n'est sauté et `results/` n'est pas modifié. Voir README.md pour le détail.

```
powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1 -Out replication
```

La chaîne enchaîne 17 entraînements (5 à 15 min chacun, environ 2,2 h), les évaluations E1 à E5 (environ 2,4 h), les
tables, les figures et la comparaison avec les valeurs publiées. Elle s'arrête à la première erreur. Ne pas laisser le
PC se mettre en veille pendant le calcul.

Reproduction complète du 23 décembre 2026 (`reproduction_check/`) : MAPPO 3 557 contre 3 450 publié, soit −15,6 % par
rapport à CP-SAT (publié : −18,1 %) et −10,9 % par rapport à la meilleure heuristique (publié : −13,5 %).

**Problème connu.** Dans le jumeau, les sources `proposed` et `noprop` donnent les mêmes journées : le simulateur impose
déjà le temps minimal de rotation. L'écart « sans propagation » de la table 2 (+2,7 %) est une variation entre
entraînements et ne doit pas être interprété. Vérification : `python -m experiments.check_scenario_sources`.

## Données

* BTS On-Time Performance (Bureau of Transportation Statistics, domaine public) : vols au départ et à
  l'arrivée de CLT, 2023–2024. Les fichiers mensuels bruts (≈ 660 Mo) ne sont pas inclus ; les extraits CLT et
  les rotations reconstruites le sont. Voir `delaygen/data/loaders.py` pour retélécharger.
* Registre FAA des aéronefs : catégorie d'avion (déjà fusionnée dans `rotations_CLT.parquet`).
* OpenStreetMap : portes (`aeroway=gate`) et postes de stationnement (`aeroway=parking_position`) de CLT,
  extraits via l'API OSM le 8 octobre 2026.

## Hypothèses de modélisation (à lire avant de citer les résultats)

* Usage des jetées : A toutes compagnies ; B, C, D groupe American Airlines (AA, OH, MQ) ; E régionales du
  groupe AA ; D seule jetée de contact gros porteurs ; stands éloignés OSM (préfixes H, T, SC) : toutes catégories.
* Coût d'une journée : 4 × minutes d'attente + 10 par réaffectation + 20 si tardive (< 20 min de l'arrivée)
  + 30 si vers un stand éloigné non prévu. Une première calibration à 1 par minute d'attente conduisait la
  politique à laisser attendre les avions.
* Plan de la veille : catégories les plus contraintes d'abord (WB, NB, RJ), puis coût minimal.
* MAPPO-DR : randomisation des fermetures de stands (5 à 25 % sur la moitié des journées d'entraînement).
* BTS ne donne ni la porte réelle ni les ETA successives : l'erreur d'ETA est modélisée
  (σ(h) = σ0 (h/60)^0,5, σ0 = 10 min) et testée en sensibilité.
* Le plan de la veille est un plan glouton par coût (passagers × distance, pénalité des stands éloignés),
  marge 15 min ; un CP-SAT complet ne trouvait pas de solution en 8 s sur ~700 rotations.
