# postprocessing/wilcoxon_robustness.py
#
# Robustheitstest an festen Checkpoints (gleiche Logik wie wilcoxon_iterations.py):
# Jedes Verfahren wird gegen sich selbst im nominalen Fall getestet, getrennt fuer
# jede gestoerte Szenario-Stufe (Prior-Fehler, stochastischer Input).
#
# Pro Setting (Szenario x Intensitaet x Funktion x Dimension), Verfahren und
# Checkpoint t:
#     d_r(t) = log10(m_gestoert,r(t)) - log10(m_nominal,r(t))   (gepaart ueber r)
# Paarung: Wiederholung r nutzt in allen Szenarien dieselben Seeds
# (siehe preprocessing/seed_manager.py).
#
# Lesart:
#   d < 0 / r_rb < 0 (blau) -> Regret unter Stoerung kleiner als nominal
#   d > 0 / r_rb > 0 (rot)  -> Regret steigt durch die Stoerung (Robustheitsverlust)
#   Faktor = 10^median(d), z. B. 5 = im Median fuenffacher Regret gegenueber nominal
# Test, Pratt-Behandlung der Nulldifferenzen und r_rb wie in statistics.py.
#
# Mehrfachtests: Holm-Korrektur ueber alle Tests eines Settings, also ueber
# Checkpoints x Verfahren (hier 5 x 5 = 25 Tests).

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing import config
from postprocessing.statistics import (ALGORITHMS, holm, log, save_table,
                                       wilcoxon_diff)
from postprocessing.wilcoxon_iterations import (CHECKPOINTS, SCENARIO_LABELS,
                                                load_all_iterations, plot_checkpoint_heatmap)


def robustness_per_iteration(df, metric="simple_regret", checkpoints=CHECKPOINTS):
    """Jedes Verfahren: gestoertes Szenario gegen nominal, je Setting und Checkpoint."""
    keys = ["algorithm", "function", "dimension", "repetition", "iteration"]
    nominal = df.loc[df["scenario"] == "nominal", keys + [metric]]
    disturbed = df[df["scenario"] != "nominal"]
    algorithms = [a for a in ALGORITHMS if a in df["algorithm"].unique()]
    algorithms += [a for a in df["algorithm"].unique() if a not in algorithms]

    rows = []
    for (scenario, intensity), dist in disturbed.groupby(["scenario", "intensity"]):
        merged = dist.merge(nominal, on=keys, suffixes=("", "_nominal"))
        merged["delta"] = log(merged[metric]) - log(merged[f"{metric}_nominal"])
        for (fn, dim), sub in merged.groupby(["function", "dimension"]):
            # Checkpoints hinter dem Budget auf die letzte Iteration setzen
            last = sub["iteration"].max()
            tested = sorted({min(c, last) for c in checkpoints})
            for algo in algorithms:
                per_algo = sub[sub["algorithm"] == algo]
                for iteration in tested:
                    d = per_algo.loc[per_algo["iteration"] == iteration, "delta"].dropna()
                    if len(d) < 2:
                        continue
                    rows.append({"scenario": scenario, "intensity": intensity,
                                 "function": fn, "dimension": dim, "iteration": iteration,
                                 "comparison": f"{algo}: {scenario} {intensity:g} vs. nominal",
                                 "A": algo, "B": "nominal", **wilcoxon_diff(d)})
    table = pd.DataFrame(rows)
    setting_keys = ["scenario", "intensity", "function", "dimension"]
    table["p_holm"] = table.groupby(setting_keys)["p"].transform(lambda p: holm(p.values))
    return table


def plot_robustness_heatmap(table, out_path, scenario=None):
    """Zeilen-Panels = gestoerte Szenario-Stufe, Spalten-Panels = Verfahren.
    scenario gesetzt -> nur dieses Szenario (z. B. "prior_error")."""
    title = "Robustheitstest (Wilcoxon) an Checkpoints – jedes Verfahren gestört gegen nominal"
    if scenario is not None:
        table = table[table["scenario"] == scenario]
        title += f"\n{SCENARIO_LABELS.get(scenario, scenario)}"
    algorithms = list(dict.fromkeys(table["A"]))
    return plot_checkpoint_heatmap(
        table, out_path, row_key="A", row_values=algorithms, transpose=True,
        row_title=lambda a: f"{a}\ngestört vs. nominal",
        colorbar_label="Effektstärke r_rb\n← Regret sinkt   ·   Regret steigt (Robustheitsverlust) →",
        title=title)


def plot_all_robustness_heatmaps(table, out_dir, stem):
    """Gesamtbild plus ein Bild je gestoertem Szenario."""
    paths = [plot_robustness_heatmap(table, out_dir / f"wilcoxon_robustheit_heatmap_{stem}.png")]
    for scenario in table["scenario"].unique():
        paths.append(plot_robustness_heatmap(
            table, out_dir / f"wilcoxon_robustheit_heatmap_{scenario}_{stem}.png", scenario))
    return paths


if __name__ == "__main__":
    # Aufruf aus benchmark/: python -m postprocessing.wilcoxon_robustness [csv] [metrik]
    #   oder mit fertiger Tabelle (ohne Neuberechnung):
    #   python -m postprocessing.wilcoxon_robustness --table <wilcoxon_robustheit_*.csv>
    if len(sys.argv) > 2 and sys.argv[1] == "--table":
        table_path = Path(sys.argv[2])
        table = pd.read_csv(table_path)
        stem = table_path.stem.removeprefix("wilcoxon_robustheit_")
        run = config.run_name_from_table(table_path, "wilcoxon_robustheit_")
        stem = stem.removeprefix(run + "_")  # bleibt: Metrik, wie beim normalen Aufruf
        for path in plot_all_robustness_heatmaps(
                table, config.run_figures_dir(run, "checkpoints"), stem):
            print(path)
        sys.exit()

    csv = sys.argv[1] if len(sys.argv) > 1 else config.latest_results_csv()
    metric = sys.argv[2] if len(sys.argv) > 2 else "simple_regret"

    table = robustness_per_iteration(load_all_iterations(csv, metric), metric)
    print(save_table(table, f"wilcoxon_robustheit_{Path(csv).stem}_{metric}"))
    for path in plot_all_robustness_heatmaps(
            table, config.run_figures_dir(csv, "checkpoints"), metric):
        print(path)
