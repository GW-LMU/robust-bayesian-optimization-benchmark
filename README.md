# Vergleich robuster Verfahren der Bayesschen Optimierung

Code zur Bachelorarbeit im Studiengang Statistik und Data Science an der
Ludwig-Maximilians-Universität München.

Das Projekt vergleicht vier robuste Verfahren der Bayesschen Optimierung (BO) mit der
Standard-GP-BO auf Testfunktionen der BBOB-Suite. Untersucht wird, wie gut die Verfahren
mit einem falschen Prior und mit verrauschten Eingaben zurechtkommen.

## Inhalt

1. [Überblick](#1-überblick)
2. [Projektstruktur](#2-projektstruktur)
3. [Installation](#3-installation)
4. [Schnellstart](#4-schnellstart)
5. [Vollständiger Lauf](#5-vollständiger-lauf)
6. [Konfiguration](#6-konfiguration)
7. [Auswertung](#7-auswertung)
8. [Reproduzierbarkeit](#8-reproduzierbarkeit)
9. [Daten](#9-daten)
10. [Methodische Hinweise](#10-methodische-hinweise)
11. [Quellen, KI-Nutzung, Lizenz](#11-quellen-ki-nutzung-lizenz)

## 1. Überblick

**Verfahren**

| Name im Code | Verfahren | Ausgelegt auf Robustheit gegenüber | Quelle |
|---|---|---|---|
| `GP_BO` | Standard-GP-BO | – (Referenz) | Garnett (2023) |
| `PROBO` | Prior-Mean-Robust BO | falschem Prior-Mittelwert | Rodemann & Augustin (2024) |
| `STABLEOPT` | StableOpt | ungünstigster Störung der Eingabe | Bogunovic et al. (2018) |
| `AIRBO` | Arbitrary Input Uncertainty Robust BO | zufällig gestörten Eingaben | Yang et al. (2023) |
| `RP_BO` | BO mit Robust Relevance Pursuit | Ausreißern in den Beobachtungen | Ament et al. (2024) |

**Szenarien**

| Name im Code | Was wird gestört? | Stufen |
|---|---|---|
| `nominal` | nichts (Referenz) | – |
| `prior_error` | Der Prior-Mittelwert des GP ist um δ Standardabweichungen verschoben | 0,5 und 2,0 |
| `stochastic_input` | Ausgewertet wird an x + ξ mit ξ ~ N(0, σ²I) statt an x | 0,25 und 0,5 |

**Versuchsplan**

| Größe | Wert |
|---|---|
| Funktionen | f1, f6, f11, f16, f21 (BBOB, Instanz 1) |
| Dimensionen | 2, 5, 10 |
| Budget | 100 Auswertungen: 10 Startpunkte und 90 BO-Iterationen |
| Wiederholungen | 30 je Kombination |
| Umfang | 5 Verfahren × 5 Bedingungen × 5 Funktionen × 3 Dimensionen × 30 = **11.250 Läufe** |
| Hauptmetrik | Simple Regret (Abstand des besten gefundenen Werts zum Optimum) |

Alle Verfahren **minimieren**. Alle Regret-Werte beziehen sich auf die wahre, ungestörte
Funktion, auch wenn das Verfahren selbst nur gestörte Werte sieht.

## 2. Projektstruktur

```
├── README.md
├── main.py                       Start aus dem Hauptordner, ruft benchmark/main.py auf
├── requirements.txt              verweist auf benchmark/requirements.txt
├── .gitignore
├── benchmark/                    der gesamte Code
│   ├── main.py                   Einstieg: Plan erstellen, rechnen, Excel-Export
│   ├── start_code.ps1            optional: Start im Hintergrund (Windows)
│   ├── requirements.txt          feste Paketversionen
│   ├── preprocessing/            Einstellungen, Versuchsplan, Seeds, BBOB-Anbindung
│   ├── main_processing/
│   │   ├── experiment_runner.py  führt die Läufe aus
│   │   ├── algorithms/           die fünf Verfahren
│   │   └── scenarios/            nominal, Prior-Fehler, stochastischer Input
│   ├── postprocessing/           Metriken, Tests, Abbildungen
│   └── results/                  Tabellen und Abbildungen des finalen Laufs
└── docs/                         ausführliche Dokumentation
```

| Dokument | Inhalt |
|---|---|
| [docs/CODE_DOKUMENTATION.md](docs/CODE_DOKUMENTATION.md) | Ablauf und Aufgabe jedes Moduls |
| [docs/VERFAHREN.md](docs/VERFAHREN.md) | Formeln, Einstellungen, Abweichungen von den Originalen |
| [docs/ERGEBNISFORMAT.md](docs/ERGEBNISFORMAT.md) | Spalten der Ergebnisdateien |
| [docs/ABBILDUNGEN.md](docs/ABBILDUNGEN.md) | Welches Skript erzeugt welche Abbildung der Arbeit? |

## 3. Installation

Benötigt wird Python 3.11. Alle Befehle starten im Hauptordner des Projekts.

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux und macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Getestet wurde der Code unter Windows 11 und auf AWS unter Linux, nicht unter macOS.

## 4. Schnellstart

Der folgende Befehl rechnet nur die ersten drei Läufe des Plans (rund eine Minute):

```bash
python main.py --max-experiments 3
```

`python main.py` funktioniert im Hauptordner und in `benchmark/`. Ohne `--max-experiments`
startet der vollständige Plan. Alle anderen Skripte werden aus `benchmark/` gestartet.

Das Ergebnis liegt danach in `benchmark/results/raw/` als `results_<Datum>.csv` und `.xlsx`.

Der kurze Testlauf enthält nur `GP_BO` ohne Störung. Damit funktioniert nur
`postprocessing.convergence_plots`; die übrigen Auswertungen vergleichen Verfahren oder
Szenarien und brauchen einen größeren Lauf.

## 5. Vollständiger Lauf

```bash
python main.py              # alle 11.250 Läufe
python main.py --jobs 4     # mit 4 parallelen Prozessen
```

- **Rechenaufwand:** Die Iterationen des finalen Laufs summieren sich auf rund 2.780 Stunden
  Rechenzeit auf einem Kern. Etwa 83 % davon entfallen auf `RP_BO`. Der volle Plan ist auf
  einem einzelnen PC daher kaum praktikabel.
- **AWS:** Der finale Lauf wurde auf AWS gerechnet und dauerte dort rund 13 Stunden bei
  einem Ziel von 288 vCPU. Die Skripte zur Verteilung auf AWS sind hier nicht enthalten.
- **Fortsetzen:** Jeder fertige Lauf wird sofort gespeichert. Nach einem Abbruch überspringt
  derselbe Befehl die fertigen Läufe. Der Dateiname enthält das Datum, an einem anderen Tag
  muss die Datei deshalb angegeben werden:
  `python main.py --output results/raw/results_<Datum>.csv`

## 6. Konfiguration

Alle Einstellungen stehen in [benchmark/preprocessing/config.py](benchmark/preprocessing/config.py).

| Variable | Bedeutung |
|---|---|
| `ALGORITHMS`, `SCENARIOS` | was gerechnet wird |
| `ALGORITHM_CONFIGS` | Einstellungen je Verfahren |
| `FUNCTIONS`, `DIMENSIONS`, `INSTANCES` | Testprobleme |
| `N_START_SAMPLES`, `EVALUATION_BUDGET`, `N_WIEDERHOLUNG` | Umfang eines Laufs und Wiederholungen |
| `PRIOR_SIGMAS`, `INPUT_SIGMAS` | Stufen der Störungen |
| `MASTER_SEED` | Ausgangspunkt aller Zufallszahlen |
| `N_JOBS` | Zahl der parallelen Prozesse |

## 7. Auswertung

Ohne Angabe einer Datei nehmen die Skripte die neueste CSV in `results/raw/`. Die Rohdaten
der Arbeit sind hier nicht enthalten (siehe [Abschnitt 9](#9-daten)). Das ZIP wird direkt
gelesen, Entpacken ist nicht nötig. Der Pfad muss dafür wie unten angegeben werden, da die
automatische Suche nur CSV-Dateien findet. Das Einlesen und Zeichnen dauert mehrere Minuten,
da die Daten entpackt 2,6 GB groß sind.

Die Tabellen und Abbildungen der Arbeit sowie einige ergänzende Abbildungen erzeugen
diese Skripte:

```bash
python -m postprocessing.convergence_plots   results/raw/lauf_2026-12-18.zip
python -m postprocessing.wilcoxon_iterations results/raw/lauf_2026-12-18.zip
python -m postprocessing.wilcoxon_robustness results/raw/lauf_2026-12-18.zip
python -m postprocessing.paired_difference   results/raw/lauf_2026-12-18.zip
python -m postprocessing.mean_rank           results/raw/lauf_2026-12-18.zip
```

`mean_rank` zeichnet die Ergebnisübersicht mit dem mittleren Rang der Verfahren. Das Skript
liest die Tabellen von `wilcoxon_iterations` und `wilcoxon_robustness`. Für den finalen Lauf
liegen sie bei, bei einem neuen Lauf müssen diese beiden Skripte vorher laufen.

Tabellen landen in `results/tables/`, Abbildungen in `results/figures/<Lauf>/`.
Die Heatmaps lassen sich ohne Rohdaten aus den fertigen Tabellen zeichnen:

```bash
python -m postprocessing.wilcoxon_iterations --table results/tables/wilcoxon_checkpoints_lauf_2026-12-18_simple_regret.csv
```

**Statistik:** Verglichen wird gepaart über die Wiederholung, auf der log10-Skala. Verwendet
werden der Wilcoxon-Vorzeichen-Rang-Test (Nulldifferenzen nach Pratt), die Holm-Korrektur
je Setting und die rang-biseriale Korrelation als Effektstärke.

## 8. Reproduzierbarkeit

- Jeder Seed wird per SHA-256 aus `MASTER_SEED`, Zweck und Wiederholung abgeleitet
  ([seed_manager.py](benchmark/preprocessing/seed_manager.py)).
- In derselben Wiederholung starten alle Verfahren mit denselben Startpunkten und derselben
  Rauschfolge (Common Random Numbers). Das macht die gepaarten Tests möglich.
- Jeder Prozess rechnet mit einem Thread. Das Ergebnis hängt daher nicht von der Zahl der
  Prozesse ab.
- Die Paketversionen sind fest vorgegeben. Auf anderer Hardware sind trotzdem kleine
  numerische Abweichungen möglich.

## 9. Daten

| Ordner | Inhalt | Enthalten? |
|---|---|---|
| `benchmark/results/tables/` | 7 Ergebnistabellen des finalen Laufs `lauf_2026-12-18` | ja |
| `benchmark/results/raw/` | Rohdaten des finalen Laufs als ZIP (625 MB) | nein, auf Anfrage |
| `benchmark/results/figures/` | die 27 Abbildungen der Arbeit aus diesem Code (Ergebnisse und BBOB-Funktionen) | ja |

**Rohdaten auf Anfrage:** Die Rohdaten sind zu groß für GitHub. Sie liegen dem Autor lokal
vollständig vor und werden auf Nachfrage gerne zugeschickt. Die Datei `lauf_2026-12-18.zip`
gehört danach in den Ordner `benchmark/results/raw/`.

## 10. Methodische Hinweise

- **PROBO für d > 1** ist eine heuristische Erweiterung und nicht Teil der Originalarbeit, die
  nur eine Dimension behandelt. Grundlage ist ein unveröffentlichtes Notebook von J. Rodemann
  (`homo_bo_compare_af.ipynb`). Eigene Anpassungen sind unter anderem der Matérn-3/2-Kernel
  für d > 1 und eine geschätzte Längenskala je Dimension (ARD).
- **AIRBO** ist eine eigene, kompakte Umsetzung nach den Formeln der Originalarbeit, nicht
  der Originalcode. Als Basiskernel wird vereinfachend RBF statt der dort verwendeten
  Kombination mehrerer Rational-Quadratic-Kernel eingesetzt.
- **RP_BO** ist auf Ausreißer in den Beobachtungen ausgelegt. Keines der Szenarien erzeugt
  solche Ausreißer direkt.
- **M1–M6:** Der Code berechnet sechs weitere Robustheitsmetriken. Sie stehen in den
  Rohdaten, werden in der Arbeit aber nicht ausgewertet.
- Die Ergebnisse gelten für fünf Funktionen mit je einer Instanz und nicht allgemein.

Details: [docs/VERFAHREN.md](docs/VERFAHREN.md).

## 11. Quellen, KI-Nutzung, Lizenz

**Fremder Code:** `uncertainty_aware_bo.py` ist eine angepasste und gekürzte Fassung des
gleichnamigen Codes von J. Rodemann. Die Erweiterung auf d > 1 baut auf seinem
unveröffentlichten Notebook `homo_bo_compare_af.ipynb` auf, das er persönlich zur Verfügung
gestellt hat. Es liegt diesem Repository nicht bei und wird nur nach Rücksprache mit ihm
weitergegeben. Die BBOB-Funktionen stammen aus der COCO-Plattform
(Paket `coco-experiment`), GP-Modelle und Akquisitionsoptimierung aus BoTorch und GPyTorch.

**KI-Nutzung:** Im Rahmen der Bachelorarbeit wurden ChatGPT (OpenAI) und Claude (Anthropic) als
unterstützende Werkzeuge eingesetzt. Bei der Entwicklung der Experimentierumgebung wurde
insbesondere Claude unterstützend eingesetzt. Die Nutzung konzentrierte sich auf die Klärung technischer
Fragestellungen, die Unterstützung bei der Implementierung einzelner komplexer
Programmabschnitte sowie die Fehlersuche, das Refactoring und die Optimierung bestehender
Implementierungen. Darüber hinaus wurde Claude zur Überprüfung und Dokumentation des
Programmcodes sowie zur Unterstützung bei der technischen Durchführung und Überwachung der
Experimente eingesetzt. Die KI-Werkzeuge unterstützten außerdem die technische Umsetzung und
Überprüfung der statistischen Auswertungsverfahren. Die vollständige Erklärung steht in der
Arbeit im Abschnitt „KI-Hilfsmittel“.

**Lizenz:** Für dieses Repository ist derzeit keine Lizenz vergeben. Für eine
Weiterverwendung des Codes bitte Rücksprache mit dem Autor halten.

**Zentrale Quellen**

- Ament et al. (2024): *Robust Gaussian Processes via Relevance Pursuit*
- Bogunovic et al. (2018): *Adversarially Robust Optimization with Gaussian Processes*
- Garnett (2023): *Bayesian Optimization*
- Hansen et al. (2021): *COCO: A Platform for Comparing Continuous Optimizers in a Black-Box Setting*
- Hvarfner et al. (2024): *Vanilla Bayesian Optimization Performs Great in High Dimensions*
- Rodemann & Augustin (2024): *Imprecise Bayesian Optimization*
- Yang et al. (2023): *Efficient Robust Bayesian Optimization for Arbitrary Uncertain Inputs*
