# EGC 2027 — article 4508

Source LaTeX, code et données de l'article « Day-ahead Demand Bidding pour l'optimisation de la réponse à la demande : génération de scénarios de prix SPOT et modélisation de la dynamique thermique des charges à commande thermostatique » (F. Mohamed, N. Labroche, V. T'kindt, A. Chanson, E. Bocquillon).

## Contenu

```
EGC/
├── article/                       LaTeX (classe RNTI)
│   ├── EGC 2027 - version finale.tex / .pdf
│   ├── biblio_exemple.bib, rnti.cls, rnti.bst
│   └── figures/                   figure 2 et tableau 3, inclus par le .tex
├── code/
│   ├── requirements.txt
│   ├── scenarios/                 sélection des scénarios de prix SPOT (section 4.1)
│   │   ├── benchmark_methods.py   tableau 2
│   │   ├── scenario_methods.py    k-means, k-medoids, moments, DA, p-médiane
│   │   ├── MILP_scen_gen.py       PLNE de p-médiane
│   │   ├── getCurtailmentWindow.py  PLNE de sélection des fenêtres (3)
│   │   ├── window_metric.py       distance entre fenêtres
│   │   ├── data/                  prix SPOT day-ahead
│   │   └── resultats/
│   └── thermique/                 modélisation thermique des TCL (section 4.2)
│       ├── thermal_data.py        chargement de la télémétrie
│       ├── export_curves.py       figure 2 (boucle ouverte, 18 février 2026)
│       ├── multi_step_prediction.py  modèle multi-pas K=96
│       ├── evaluate_consumption.py   tableau 3 (boucle fermée, 47 jours de test)
│       ├── estimate_consumption.py   règles d'hystérésis et simulation
│       ├── benchmark_k.py         effet de l'horizon K sur la RMSE (section 4.2)
│       ├── physnet/               PhysNet (Gokhale et al., 2022), adapté au radiateur
│       ├── donnees/               télémétrie (confidentielle, non diffusable)
│       └── resultats/             sorties et coefficients mis en cache
```

## Installation

```bash
pip install -r code/requirements.txt
```

`gurobipy` nécessite une licence Gurobi (la licence académique gratuite suffit).

## Reproduire les résultats

Tableau 2 (scénarios, 20 % des jours en test) :

```bash
cd code/scenarios
python benchmark_methods.py --test-frac 0.2 --tag nocap_holdout20
```

Le tableau de l'article reprend 4 des 8 méthodes évaluées (`kmeans`, `milp_scen`, `moments`, `da_scaled`).

Figure 2 (modèles thermiques en boucle ouverte) ; les ajustements sont mis en cache dans `resultats/` :

```bash
cd code/thermique
python export_curves.py fit lin
python export_curves.py fit k96
python export_curves.py fit nlin
python export_curves.py build
```

Tableau 3 (boucle fermée) ; `--force` ré-identifie tous les modèles au lieu de réutiliser le cache :

```bash
cd code/thermique
python evaluate_consumption.py
```

Les fichiers de `article/figures/` sont des versions mises en forme pour l'article des sorties `fig_*.tex` et `eval_metrics.tex` ; les valeurs sont les mêmes.

## Compilation

`pdflatex`, `bibtex`, puis deux fois `pdflatex` sur `article/EGC 2027 - version finale.tex`. Limite EGC 2027 pour un article long : 11 pages hors références et résumé anglais.
