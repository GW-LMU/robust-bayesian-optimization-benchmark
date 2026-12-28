# Format der Ergebnisse

## Rohdaten: `results/raw/<Lauf>.csv`

Eine Zeile je Lauf und BO-Iteration. Der finale Lauf hat 11.250 × 90 = 1.012.500 Zeilen.

### Beschreibung des Laufs

| Spalte | Bedeutung |
|---|---|
| `task_id` | eindeutige Kennung des Laufs |
| `algorithm` | Verfahren |
| `surrogate_model`, `acquisition_func` | Modell und Akquisitionsfunktion |
| `function`, `dimension`, `instance` | BBOB-Problem |
| `scenario`, `intensity` | Szenario und Stufe |
| `prior_sigma`, `input_sigma` | Stärke der beiden Störungen (0 = nicht aktiv) |
| `repetition` | Wiederholung 0–29, Grundlage der Paarung |
| `n_start_samples`, `budget` | Startpunkte und Auswertungen insgesamt |
| `f_opt` | wahres Optimum |

### Ergebnis der Iteration

| Spalte | Bedeutung |
|---|---|
| `iteration` | BO-Iteration 1–90 |
| `next_x` | vorgeschlagener Punkt |
| `next_y` | beobachteter, ggf. gestörter Wert |
| `next_f_true` | wahrer Wert an `next_x` |
| `acq_value` | Wert der Akquisitionsfunktion |
| `best_observed_so_far`, `best_true_so_far` | bester beobachteter und bester wahrer Wert bisher |
| `simple_regret`, `instantaneous_regret`, `cumulative_regret` | siehe [VERFAHREN.md](VERFAHREN.md#metriken) |
| `iter_time_s` | Rechenzeit der Iteration in Sekunden |

### Empfohlene Punkte und Metriken

| Spalte | Empfohlener Punkt |
|---|---|
| `x_rec_BO` | Punkt mit dem besten beobachteten Wert |
| `x_rec_POM` | Punkt mit dem besten Posterior-Mittelwert |
| `x_rec_ROBUST` | robuste Empfehlung, nur bei STABLEOPT |

Zu jeder Empfehlung gehören die Metriken `M1_…` bis `M6_…`, zum Beispiel `M3_BO`.

### Modell

| Spalte | Bedeutung |
|---|---|
| `prior_offset` | Prior-Fehler δ, leer ohne Prior-Fehler |
| `n_train` | Zahl der Trainingspunkte |
| `mu_train`, `sigma_train` | Posterior an den Trainingspunkten (JSON) |
| `hyperparameters` | geschätzte Modellparameter (JSON) |
| `start_X`, `start_f_obs`, `start_f_true` | Startdaten (JSON), nur in Iteration 1 |
| `status`, `error` | `ok` oder `error` mit Fehlermeldung |

### Einlesen

Die Datei ist groß. Es sollten nur die benötigten Spalten geladen werden:

```python
import pandas as pd
df = pd.read_csv("results/raw/lauf_2026-12-18.zip",      # ZIP wird direkt gelesen
                 usecols=["algorithm", "scenario", "intensity", "function",
                          "dimension", "repetition", "iteration", "simple_regret"])
```

## Tabellen: `results/tables/*.csv`

| Datei | Inhalt |
|---|---|
| `wilcoxon_checkpoints_*` | PROBO gegen jedes andere Verfahren an den Checkpoints |
| `wilcoxon_robustheit_*` | jedes Verfahren gestört gegen nominal |
| `differenz_verlauf_*` | Median-Differenz und Gewinnrate je Iteration mit 95-%-Intervall |
| `wilcoxon_<Lauf>_<Szenario>_*` | Vergleich GP-BO, PROBO, StableOpt in der letzten Iteration |
| `robustheitsverlust_*` | Verlust durch die Störung in der letzten Iteration |

| Spalte | Bedeutung |
|---|---|
| `A`, `B`, `comparison` | verglichene Verfahren bzw. Bedingungen |
| `n`, `n_ties`, `wins`, `losses` | Paare, Gleichstände, Paare mit kleinerem bzw. größerem Regret von A |
| `factor` | 10^Median der log10-Differenzen, unter 1 ist A besser |
| `W_plus` | Summe der positiven Ränge |
| `r_rb` | rang-biseriale Korrelation, negativ = A besser |
| `p`, `p_holm` | p-Wert ohne und mit Holm-Korrektur |
| `signed_log_p` | −log10(p_holm) mit Vorzeichen, positiv = A besser |
| `median_d`, `ci_low`, `ci_high` | Median der log10-Differenz mit Bootstrap-Intervall |
| `win_rate`, `win_low`, `win_high` | Gewinnrate mit Bootstrap-Intervall |
