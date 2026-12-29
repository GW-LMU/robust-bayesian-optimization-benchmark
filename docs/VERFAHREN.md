# Verfahren und Szenarien

Umsetzung im Code, Einstellungen und Abweichungen von den Originalarbeiten. Alle
Formeln stehen in Minimierungsform. Alle Einstellungen: `preprocessing/config.py`.

## Gemeinsame Grundlagen

| Bestandteil | Umsetzung |
|---|---|
| Eingaben | für das GP-Modell auf [0, 1]^d normiert |
| Zielwerte | in jeder Iteration standardisiert |
| Kernel | Matérn-3/2 mit einer Längenskala je Dimension (ARD), außer AIRBO |
| Prior der Längenskalen | LogNormal, mit der Dimension skaliert (Hvarfner et al., 2024) |
| Prior-Mittelwert | Konstante, in jeder Iteration mitgeschätzt (ĉ) |
| Akquisition | Lower Confidence Bound: LCB(x) = μ(x) − √β · σ(x) mit β = 1 |
| Optimierung der Akquisition | 512 Zufallspunkte, die 10 besten Startpunkte lokal verfeinert (PROBO: Focus Search) |

## GP_BO – Referenz

GP-Modell und Optimierung aus BoTorch (`SingleTaskGP`, `optimize_acqf`). Nächster Punkt ist
das Minimum der LCB.

## PROBO

Rodemann & Augustin (2024). Statt eines einzelnen Prior-Mittelwerts betrachtet das Modell
eine ganze Menge. Wo die Vorhersagen dieser Menge weit auseinanderliegen, ist das Ergebnis
stark vom Prior abhängig. Diese Breite geht zusätzlich in die Akquisition ein:

```
GLCB(x) = μ(x) − τ · σ(x) − ρ · Breite(x)
Breite(x) = |1 − k(x)ᵀ s_k| · 2c / S_k          (Regelfall)
s_k = K⁻¹ 1,   S_k = 1ᵀ K⁻¹ 1
```

Für stark verschobene Daten gilt ein zweiter Fall, siehe `_credal_width_factor`.

| Parameter | Wert |
|---|---|
| τ, ρ, c | 1, 1, 1 |
| Focus Search | 1.000 Punkte × 5 Runden × 5 Neustarts |

Abweichungen vom Original und Unterschiede zu den anderen Verfahren:

- **Mehrere Dimensionen:** Die Originalarbeit behandelt d = 1. Die Erweiterung auf d > 1 ist
  heuristisch, ihre theoretischen Eigenschaften sind nicht nachgewiesen. Grundlage ist das
  unveröffentlichte Notebook `homo_bo_compare_af.ipynb` von J. Rodemann (persönlich übermittelt,
  liegt nicht bei):

  | Baustein | Notebook (d > 1) | Diese Umsetzung |
  |---|---|---|
  | Abstand in R^d | quadrierte Differenzen über alle Dimensionen | übernommen, um Längenskalen ergänzt |
  | GLCB und Credal-Breite | für Punkte in R^d berechnet | übernommen, Breite angepasst (siehe unten) |
  | Kernel | RBF | Matérn-3/2 |
  | Längenskalen | eine gemeinsame, fest auf 1 | je Dimension eine geschätzte (ARD) |
  | Optimierung der Akquisition | L-BFGS-B, ein zufälliger Startpunkt | Focus Search wie in der Originalarbeit |

- **c = 1 statt 50** (Standardwert im übernommenen Code): Mit c = 50 könnte die Breite auf
  standardisierten Werten so stark überwiegen, dass das Verfahren fast nur noch erkundet.
- **Breite mit Beträgen im zweiten Fall:** Ohne sie könnte die Breite negativ werden.
- **Vorzeichen:** Der übernommene Modellkern maximiert. `probo.py` übergibt deshalb −y und
  negiert das Ergebnis.
- **Rauschfreies Modell:** PROBO rechnet ohne Beobachtungsrauschen (bei der Anpassung fest
  10⁻⁶, im Posterior nur Jitter 10⁻⁸). Die anderen Verfahren schätzen eine Rauschvarianz mit.
  Das ist vor allem im Szenario `stochastic_input` zu beachten.
- **Outputscale:** PROBO schätzt zusätzlich einen Outputscale. GP_BO, STABLEOPT und RP_BO
  verwenden keinen.

Abweichung vom Notebook: Die GLCB verwendet die **Standardabweichung** statt der Varianz, wie in
Definition 11 der Originalarbeit und nach Rücksprache mit Rodemann.

## STABLEOPT

Bogunovic et al. (2018). Gesucht wird ein Punkt, der auch bei der ungünstigsten Störung δ
mit ‖δ‖∞ ≤ ε noch gut ist:

```
x̃ = argmin_x  max_δ LCB(x + δ)
δ* = argmax_δ UCB(x̃ + δ)
ausgewertet wird x̃ + δ*
```

| Parameter | Wert |
|---|---|
| ε | 0,25 |
| Störungsmenge | Würfel, angenähert durch 64 Zufallspunkte, die Null und die Achsenpunkte |

Das GP-Modell ist dasselbe wie bei GP_BO. Unterschiede kommen daher vor allem aus der
Akquisition, ihrer Optimierung und dem ausgewerteten Punkt.
Die Regret-Werte beziehen sich auf den tatsächlich ausgewerteten Punkt x̃ + δ*. Der robuste
Kandidat steht zusätzlich in der Spalte `x_rec_ROBUST`.

## AIRBO

Yang et al. (2023). Jede Eingabe wird als Verteilung N(x, σ²I) behandelt und durch eine
Punktwolke dargestellt. Der Kernel vergleicht zwei Verteilungen über die Maximum Mean
Discrepancy (MMD):

```
k(P, Q) = s · exp(−α · MMD²(P, Q))
```

| Parameter | Wert |
|---|---|
| Punkte je Wolke | 50 |
| Nyström-Punkte | 20 |
| σ | wahre Störung im Szenario `stochastic_input`, sonst 0,25 |

- Eigene, kompakte Umsetzung nach den Formeln der Arbeit, nicht der Originalcode.
- Als Basiskernel wird vereinfachend RBF mit ARD verwendet. Die Originalarbeit nutzt eine
  Kombination mehrerer Rational-Quadratic-Kernel (Yang et al., 2023, S. 17).
- AIRBO kennt im Szenario `stochastic_input` die Stärke der Störung. Die Originalarbeit
  setzt das voraus. Die anderen Verfahren erhalten diese Information nicht.

## RP_BO

Ament et al. (2024). GP aus BoTorch (`RobustRelevancePursuitSingleTaskGP`), der einzelnen
Beobachtungen zusätzliches Rauschen zuweisen kann. Als Ausreißer erkannte Punkte
beeinflussen das Modell dadurch weniger. Kernel und Akquisition sind wie bei GP_BO.

## Szenario `prior_error`

In jeder Iteration, für alle Verfahren gleich:

1. Das Modell schätzt den Prior-Mittelwert frei: ĉ.
2. Der Mittelwert wird auf ĉ + δ gesetzt und festgehalten.
3. Die übrigen Hyperparameter werden unter diesem falschen Mittelwert erneut geschätzt.

- |δ| ist 0,5 oder 2,0 und wird in Standardabweichungen der bisher beobachteten Werte gemessen.
- **Richtung:** Gerade Wiederholungen sind optimistisch (δ < 0, das Modell erwartet zu gute
  Werte), ungerade pessimistisch (δ > 0). Bei 30 Wiederholungen sind das genau 15 zu 15.
- Die Daten selbst bleiben unverändert.

## Szenario `stochastic_input`

Vorgeschlagen und gespeichert wird x, beobachtet wird f(x + ξ) mit ξ ~ N(0, σ²I) und σ = 0,25
oder 0,5. Auch die Startpunkte sind betroffen. Der Regret wird an x auf der ungestörten
Funktion berechnet.

## Metriken

| Spalte | Definition |
|---|---|
| `simple_regret` | bester wahrer Wert bisher − f_opt (**Hauptmetrik**) |
| `instantaneous_regret` | wahrer Wert des aktuellen Punkts − f_opt |
| `cumulative_regret` | Summe der `instantaneous_regret` über die BO-Iterationen |

### Mittlerer Rang

Fasst den Simple Regret bei t = 90 je Szenario und Stufe zusammen (Demšar, 2006; Veček et
al., 2014), berechnet in `postprocessing/mean_rank.py`:

1. Median des Simple Regret über die 30 Wiederholungen, je Funktion, Dimension und Verfahren
2. Rang der fünf Verfahren je Funktion und Dimension (1 = kleinster Median, bei Gleichstand
   der Durchschnitt der Ränge)
3. Mittelwert der Ränge über die 15 Kombinationen aus Funktion und Dimension

Der mittlere Rang ist rein beschreibend. Er berücksichtigt alle Konfigurationen, auch solche
ohne signifikanten Unterschied, und sagt nichts über die Größe oder Signifikanz der Abstände.

### Robustheitsmetriken M1–M6

Zusätzlich berechnet, in der Arbeit nicht ausgewertet:

| Metrik | Regret des empfohlenen Punkts … |
|---|---|
| M1 | ohne Störung |
| M2 | im Mittel unter Eingaberauschen |
| M3 | im ungünstigsten Fall innerhalb eines Würfels |
| M4 | bei verschobenem Eingaberauschen |
| M5 | bei der ungünstigsten Verteilung in einer KL-Umgebung |
| M6 | im Mittel der schlechtesten 10 % (CVaR) |
