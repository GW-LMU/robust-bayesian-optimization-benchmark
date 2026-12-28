# Abbildungen der Arbeit

Welche Datei gehört zu welcher Abbildung, und welcher Befehl erzeugt sie? Alle Befehle
starten in `benchmark/`. `<CSV>` steht für `results/raw/lauf_2026-12-18.zip`, das ZIP wird
direkt gelesen. Die Abbildungen liegen fertig in `results/figures/lauf_2026-12-18/`, dorthin
schreiben auch die Skripte. Enthalten sind nur die Abbildungen, die in der Arbeit stehen. Die
Rohdaten sind nicht enthalten, werden aber auf
Nachfrage gerne zugeschickt (siehe README, Abschnitt 9).

Alle Regret-Verläufe, Heatmaps, Median-Differenzen und Gewinnraten der Arbeit erzeugt
`python -m postprocessing.result_plots <CSV>` in einem Durchgang. Die einzelnen Skripte in der
Tabelle zeichnen zusätzlich ergänzende Varianten.

| Abbildung | Datei | Befehl |
|---|---|---|
| Regret-Verläufe je Szenario und Stufe | `konvergenz/konvergenz_<Szenario>_<Stufe>_<Metrik>.png` | `python -m postprocessing.convergence_plots <CSV>` |
| Ein Verfahren, nominal gegen gestört (ergänzend) | `konvergenz/pro_verfahren/<Metrik>_<Verfahren>_<Szenario>.png` | wie oben |
| PROBO gegen andere Verfahren, Heatmap | `checkpoints/wilcoxon_checkpoints_heatmap_<Szenario>_simple_regret.png` | `python -m postprocessing.wilcoxon_iterations <CSV>` |
| Robustheit gegenüber nominal, Heatmap | `checkpoints/wilcoxon_robustheit_heatmap_simple_regret.png` | `python -m postprocessing.wilcoxon_robustness <CSV>` |
| Ergebnisübersicht: mittlerer Rang, PROBO gegen andere, Verschlechterungen | `rang/ergebnisuebersicht.png` | `python -m postprocessing.mean_rank <CSV>` (nach `wilcoxon_iterations` und `wilcoxon_robustness`) |
| Median-Differenz | `differenz/differenz_<Szenario>_<Stufe>_simple_regret_fehlerbalken.png` | `python -m postprocessing.paired_difference <CSV>` |
| Gewinnrate | `differenz/gewinnrate_<Szenario>_<Stufe>_simple_regret_fehlerbalken.png` | wie oben |
| Vergleich in der letzten Iteration (ergänzend) | `statistik/*_<Szenario>_simple_regret.png` | `python -m postprocessing.statistics <CSV> simple_regret <Szenario>` |
| BBOB-Funktionen f1–f24 | `results/figures/coco_plots/bbob_f01-f12_2d_i1.png` und `bbob_f13-f24_2d_i1.png` | `python -m preprocessing.coco_plots` |

Platzhalter:

- `<Szenario>`: `nominal`, `prior_error`, `stochastic_input`
- `<Stufe>`: `0` (nominal), `0.5` und `2` (Prior-Fehler), `0.25` und `0.5` (stochastischer Input)
- `<Metrik>`: `simple_regret`, `cumulative_regret`, ergänzend `instantaneous_regret`

Schriftgrößen und Anordnung stehen gemeinsam in `postprocessing/plot_style.py`.

Nicht mit diesem Code erzeugt sind die schematischen Grafiken zum Ablauf, zu den Verfahren
und zu den Szenarien.
