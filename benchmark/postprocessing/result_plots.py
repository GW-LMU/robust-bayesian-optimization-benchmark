# postprocessing/result_plots.py
#
# Erzeugt mit einem Aufruf die 24 Ergebnisabbildungen der Arbeit, die direkt aus den
# Rohdaten entstehen (Konvergenz, Heatmaps, Median-Differenz, Gewinnrate).
#
# Aufruf aus benchmark/: python -m postprocessing.result_plots [csv]
#   (ohne Argument: neueste CSV in results/raw/; ein ZIP wird direkt gelesen)
# Ausgabe: results/figures/<Lauf>/, vorhandene Bilder werden ersetzt.
#
# Die Ergebnisuebersicht zeichnet mean_rank.py, die BBOB-Funktionen preprocessing/coco_plots.py.
# Schriftgroessen: plot_style.py

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing import config
from postprocessing.convergence_plots import plot_convergence_by_function
from postprocessing.paired_difference import paired_difference_curves, plot_curves
from postprocessing.wilcoxon_iterations import (plot_wilcoxon_heatmap_by_scenario,
                                                wilcoxon_per_iteration)
from postprocessing.wilcoxon_robustness import plot_robustness_heatmap, robustness_per_iteration

METRIC = "simple_regret"                                # Tests, Differenz, Gewinnrate
CONVERGENCE_METRICS = ("simple_regret", "cumulative_regret")


def load_runs(csv_path):
    """Alle erfolgreichen Laeufe; die CSV ist mehrere GB gross, daher stueckweise."""
    cols = ["algorithm", "function", "dimension", "scenario", "intensity", "repetition",
            "iteration", "status", *CONVERGENCE_METRICS]
    parts = [chunk[chunk["status"] == "ok"]
             for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=200_000)]
    return pd.concat(parts, ignore_index=True)


def all_settings(df):
    """Vorkommende Paare (Szenario, Stufe)."""
    return list(df[["scenario", "intensity"]].drop_duplicates()
                .sort_values(["scenario", "intensity"]).itertuples(index=False, name=None))


def convergence(df, run):
    """Regret-Verlaeufe: ein Bild je Szenario, Stufe und Metrik."""
    out_dir = config.run_figures_dir(run, "konvergenz")
    for scenario, intensity in all_settings(df):
        for metric in CONVERGENCE_METRICS:
            yield plot_convergence_by_function(
                df, out_dir / f"konvergenz_{scenario}_{intensity:g}_{metric}.png",
                metric=metric, scenario=scenario, intensity=intensity)


def heatmaps(df, run):
    """Wilcoxon-Tests: PROBO gegen die anderen Verfahren und gestoert gegen nominal."""
    out_dir = config.run_figures_dir(run, "checkpoints")
    checkpoints = wilcoxon_per_iteration(df, METRIC)
    for scenario in checkpoints["scenario"].unique():
        yield plot_wilcoxon_heatmap_by_scenario(
            checkpoints, scenario,
            out_dir / f"wilcoxon_checkpoints_heatmap_{scenario}_{METRIC}.png")
    yield plot_robustness_heatmap(robustness_per_iteration(df, METRIC),
                                  out_dir / f"wilcoxon_robustheit_heatmap_{METRIC}.png")


def differences(df, run):
    """Median-Differenz und Gewinnrate von PROBO mit Bootstrap-Intervallen."""
    out_dir = config.run_figures_dir(run, "differenz")
    curves = paired_difference_curves(df, METRIC)
    for scenario, intensity in all_settings(df):
        for kind, name in (("difference", "differenz"), ("win_rate", "gewinnrate")):
            yield plot_curves(
                curves, scenario, intensity,
                out_dir / f"{name}_{scenario}_{intensity:g}_{METRIC}_fehlerbalken.png",
                kind, "errorbar")


if __name__ == "__main__":
    csv = Path(sys.argv[1]) if len(sys.argv) > 1 else config.latest_results_csv()
    runs = load_runs(csv)
    for draw in (convergence, heatmaps, differences):
        for path in draw(runs, csv):
            print(path, flush=True)
