# Code-Dokumentation

Aufgabe und Zusammenspiel der Module. Die Details jeder Funktion stehen als Docstring im
Code. Alle Pfade beziehen sich auf `benchmark/`.

## Ablauf

```
main.py
 ├─ preprocessing/experiment_design.py   Versuchsplan (11.250 Läufe)
 ├─ main_processing/experiment_runner.py je Lauf:
 │    1. Startdesign laden und auswerten          scenarios/
 │    2. 90-mal wiederholen:
 │         a) Modell anpassen, nächsten Punkt wählen   algorithms/
 │         b) Zielfunktion auswerten, ggf. gestört     scenarios/
 │         c) Regret und Metriken berechnen            postprocessing/metrics.py
 │    3. Zeilen an die Ergebnis-CSV anhängen
 └─ postprocessing/excel_export.py       Zusammenfassung als Excel
```

Danach werden die Auswertungsskripte einzeln gestartet (siehe [ABBILDUNGEN.md](ABBILDUNGEN.md)).

## `preprocessing/` – Vorbereitung

| Modul | Aufgabe | Wichtige Funktionen |
|---|---|---|
| `config.py` | alle Einstellungen und Ablageorte | `ALGORITHM_CONFIGS`, `latest_results_csv` |
| `experiment_design.py` | kombiniert alle Faktoren zum Versuchsplan | `create_experiment_table`, `remove_duplicate_nominal_runs` |
| `seed_manager.py` | leitet alle Seeds ab | `make_seed`, `get_rng` |
| `coco_setup.py` | lädt BBOB-Funktionen und den exakten Optimalwert | `get_problem`, `get_bbob_fopt_exact`, `evaluate_bbob_function` |
| `coco_plots.py` | zeichnet die 24 BBOB-Funktionen in 2D | `main` |

`experiment_design` legt für die Störszenarien zunächst auch die Stufe 0,0 an. Sie entspricht
dem nominalen Fall und wird durch `remove_duplicate_nominal_runs` wieder entfernt.

`get_bbob_fopt_exact` liest f_opt aus einer Protokolldatei von COCO und legt dafür kurz den
Ordner `exdata/` im aktuellen Verzeichnis an.

## `main_processing/experiment_runner.py` – Ausführung

| Funktion | Aufgabe |
|---|---|
| `run_experiments` | rechnet alle Läufe parallel, überspringt bereits fertige |
| `run_single_experiment` | rechnet einen Lauf und gibt eine Zeile je Iteration zurück |
| `select_and_run_variant` | ruft das gewählte Verfahren auf |
| `run_and_select_scenario` | liefert Startdesign und Prior-Fehler |
| `select_evaluate_scenario` | wertet die Zielfunktion je nach Szenario aus |

Fehler in einem Lauf brechen den Benchmark nicht ab. Sie werden mit `status = "error"` und
der Fehlermeldung gespeichert, der Lauf wird beim nächsten Start erneut gerechnet.

## `main_processing/algorithms/` – Verfahren

Alle Verfahren haben dieselbe Schnittstelle:

```
run_*(train_X, train_Y, dim, acquisition_func, lower_bound, upper_bound, prior_offset, ...)
    -> next_x, acq_value, model_info
```

| Eingabe / Ausgabe | Bedeutung |
|---|---|
| `train_X`, `train_Y` | bisherige Punkte (n × d) und beobachtete Werte (n × 1) |
| `prior_offset` | Prior-Fehler δ oder `None` |
| `next_x` | nächster auszuwertender Punkt |
| `acq_value` | Wert der Akquisitionsfunktion |
| `model_info` | Posterior-Mittelwert und -Standardabweichung als Funktionen, Hyperparameter |

| Modul | Einstiegsfunktion | Inhalt |
|---|---|---|
| `gp_bo.py` | `run_gaussian_process` | Standard-GP-BO und gemeinsame Bausteine (Kernel, Likelihood) |
| `probo.py` | `run_imprecise_gausian_prozess` | Hyperparameter, GLCB, Focus Search |
| `uncertainty_aware_bo.py` | Klasse `BayesOptimizer` | Imprecise-GP-Modell hinter PROBO |
| `stableopt.py` | `run_stable_opt` | robuste Min-Max-Akquisition |
| `airbo.py` | `run_airbo` | GP mit MMD-Kernel über Eingabeverteilungen |
| `relevance_pursuit.py` | `run_relevance_pursuit` | GP mit Ausreißer-Likelihood |

**Neues Verfahren ergänzen:** Modul mit dieser Schnittstelle anlegen, in
`select_and_run_variant` eintragen und in `config.ALGORITHM_CONFIGS` sowie
`config.ALGORITHMS` aufnehmen. Für die Abbildungen zusätzlich eine Farbe in
`convergence_plots.py` und `wilcoxon_iterations.py` ergänzen.

## `main_processing/scenarios/` – Störungen

| Modul | Aufgabe |
|---|---|
| `nominal.py` | gemeinsames Startdesign (Latin Hypercube) und ungestörte Auswertung |
| `prior_error.py` | verschiebt den Prior-Mittelwert des GP um δ |
| `stochastic_input.py` | wertet an x + ξ statt an x aus |

Alle Szenarien verwenden dasselbe Startdesign.

## `postprocessing/` – Metriken und Auswertung

| Modul | Aufgabe | Ergebnis |
|---|---|---|
| `metrics.py` | Robustheitsmetriken M1–M6, während des Laufs aufgerufen | Spalten in der CSV |
| `excel_export.py` | Mittelwerte und Standardabweichungen | `.xlsx` |
| `convergence_plots.py` | mittlere Regret-Verläufe mit 95-%-Konfidenzintervall | `figures/<Lauf>/konvergenz` |
| `wilcoxon_iterations.py` | PROBO gegen jedes andere Verfahren an festen Checkpoints | `figures/<Lauf>/checkpoints` |
| `wilcoxon_robustness.py` | jedes Verfahren gestört gegen nominal | `figures/<Lauf>/checkpoints` |
| `paired_difference.py` | Median-Differenz und Gewinnrate je Iteration (Bootstrap) | `figures/<Lauf>/differenz` |
| `mean_rank.py` | mittlerer Rang der Verfahren bei t = 90, dazu Übersicht der signifikanten Tests | `figures/<Lauf>/rang` |
| `result_plots.py` | zeichnet die Ergebnisabbildungen der Arbeit in einem Durchgang | `figures/<Lauf>/` |
| `plot_style.py` | gemeinsame Schriftgrößen, Überschriften und Legenden der Abbildungen | – |
| `statistics.py` | gemeinsame Testfunktionen (Wilcoxon, Holm) und Endpunkt-Vergleich | `figures/<Lauf>/statistik` |

**Checkpoints:** Getestet wird bei t = 1, 25, 50, 75 und 90. Im Code steht statt 90 der Wert
100. Da ein Lauf 90 Iterationen hat, wird automatisch die letzte Iteration verwendet.

**Größe der Testfamilien:** Die Holm-Korrektur gilt je Setting (Szenario × Stufe × Funktion ×
Dimension). Das sind 5 Checkpoints × 4 Gegner = 20 Tests bzw. 5 Checkpoints × 5 Verfahren =
25 Tests.

## Konventionen

- Kommentare im Code sind deutsch und ohne Umlaute geschrieben.
- Skripte starten immer aus `benchmark/`, sonst werden die Module nicht gefunden.
- `f_obs` sind beobachtete, möglicherweise gestörte Werte. `f_true` sind wahre Werte und
  dienen nur der Bewertung.
