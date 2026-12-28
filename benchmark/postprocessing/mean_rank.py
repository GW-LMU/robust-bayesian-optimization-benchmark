# postprocessing/mean_rank.py
#
# Ergebnisuebersicht bei Iteration t = 90 in einer Abbildung:
#   (A) mittlerer Rang der Verfahren, (B) PROBO gegen die anderen, (C) Robustheit
# Aufruf aus benchmark/: python -m postprocessing.mean_rank [csv]
#   (ohne Argument: neueste CSV in results/raw/; ein ZIP wird direkt gelesen)
#
# Mittlerer Rang (Demsar 2006, S. 11; Vecek et al. 2014, S. 666):
#   1. Median des Simple Regrets ueber die 30 Wiederholungen, je Konfiguration und Verfahren
#   2. Verfahren je Konfiguration ordnen: Rang 1 = kleinster Median = bestes Verfahren
#   3. Arithmetisches Mittel der Raenge ueber die 15 Konfigurationen eines Szenarios
# Konfiguration = Szenario x Intensitaet x Funktion x Dimension.
# Der mittlere Rang ist rein deskriptiv: er zeigt weder Groesse noch Signifikanz.
#
# Eingabe: Ergebnis-CSV fuer (A) sowie die fertigen Tabellen in results/tables/ fuer (B)
#   und (C): wilcoxon_checkpoints_* (wilcoxon_iterations.py) und wilcoxon_robustheit_*
#   (wilcoxon_robustness.py). Beide Skripte muessen vorher gelaufen sein, es werden hier
#   keine Tests neu gerechnet.
# Ausgabe: ergebnisuebersicht.png im Abbildungsordner des Laufs, Unterordner "rang";
#   die mittleren Raenge werden zusaetzlich im Terminal ausgegeben.

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing import config

ITERATION = 90
ALPHA = 0.05
METRIC = "simple_regret"
REFERENCE = "PROBO"
CONFIG_KEYS = ["scenario", "intensity", "function", "dimension"]

# Reihenfolge und Beschriftung in den Abbildungen
ALGORITHMS = {"GP_BO": "GP-BO", "PROBO": "PROBO", "RP_BO": "RP-BO",
              "STABLEOPT": "StableOpt", "AIRBO": "AIRBO"}
SCENARIOS = [("nominal", 0.0), ("prior_error", 0.5), ("prior_error", 2.0),
             ("stochastic_input", 0.25), ("stochastic_input", 0.5)]

# Dunkelblau = guter Rang; blau/orange = Vorteil/Nachteil; dunkles Orange = viele Verschlechterungen
RANK_CMAP = LinearSegmentedColormap.from_list(
    "rank", ["#0b4a8f", "#3b82cc", "#8fbbe6", "#cfe1f4", "#f4f8fc"])
BALANCE_CMAP = LinearSegmentedColormap.from_list(
    "balance", ["#c65a1e", "#f0b48f", "#f2f2f0", "#93bde8", "#2f74bf"])
LOSS_CMAP = LinearSegmentedColormap.from_list("loss", ["#fdf6f1", "#f3bd9b", "#c65a1e"])
INK, MUTED = "#1a1a1a", "#444444"


# ----------------------------------------------------------------------------
# Berechnung
# ----------------------------------------------------------------------------
def load_iteration(csv_path, iteration=ITERATION, metric=METRIC):
    """Werte aller erfolgreichen Laeufe in einer Iteration."""
    cols = CONFIG_KEYS + ["algorithm", "repetition", "iteration", "status", metric]
    # Die CSV ist mehrere GB gross -> stueckweise lesen und sofort filtern
    parts = [chunk[(chunk["status"] == "ok") & (chunk["iteration"] == iteration)]
             for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=200_000)]
    return pd.concat(parts)


def mean_ranks(df, metric=METRIC):
    """Mittlerer Rang: Zeilen = Verfahren, Spalten = Szenarien."""
    median = df.groupby(CONFIG_KEYS + ["algorithm"])[metric].median().unstack()
    # rank(): kleinster Median = Rang 1, bei Gleichstand der Durchschnitt der Raenge
    ranks = median[list(ALGORITHMS)].rank(axis=1)
    return ranks.groupby(["scenario", "intensity"]).mean().loc[SCENARIOS].T


def significant(table, scenario, intensity, column, algo):
    """r_rb der signifikanten Tests eines Verfahrens in einem Szenario bei t = ITERATION."""
    hit = table[(table["iteration"] == ITERATION) & (table["scenario"] == scenario)
                & (table["intensity"] == intensity) & (table[column] == algo)
                & (table["p_holm"] < ALPHA)]
    return hit["r_rb"]


# ----------------------------------------------------------------------------
# Darstellung
# ----------------------------------------------------------------------------
def draw_heatmap(ax, values, texts, cmap, limits, white, bold=None):
    """Heatmap mit beschrifteten Zellen.

    white: Funktion Wert -> True, wenn die Zelle so dunkel ist, dass weisse Schrift noetig ist
    bold:  Wahrheitsmatrix der fett gedruckten Zellen
    """
    ax.imshow(values, cmap=cmap, vmin=limits[0], vmax=limits[1], aspect="auto")
    n_rows, n_cols = values.shape
    for i in range(n_rows):
        for j in range(n_cols):
            ax.text(j, i, texts[i][j], ha="center", va="center", fontsize=7,
                    color="white" if white(values[i, j]) else INK,
                    fontweight="bold" if bold is not None and bold[i, j] else "normal")
    # weisse Linien zwischen den Zellen
    ax.set_xticks(np.arange(-0.5, n_cols), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_yticks(range(len(ALGORITHMS)), list(ALGORITHMS.values()))


def label_scenarios(ax, with_nominal, title, note):
    """Achsenbeschriftung der Uebersicht: Stufen, darunter Szenario und Erlaeuterung."""
    first = 1 if with_nominal else 0  # Spalte der ersten Stoerstufe
    ax.set_xticks(range(first + 4), ["–"] * first + ["0,5", "2,0", "0,25", "0,5"])
    groups = [(first + 0.5, "Prior-Fehler"), (first + 2.5, "Eingabestörung")]
    if with_nominal:
        groups.append((0, "nominal"))
        ax.axvline(0.5, color="white", lw=4)
    ax.axvline(first + 1.5, color="white", lw=4)
    for x, text in groups:
        ax.text(x, -0.185, text, transform=ax.get_xaxis_transform(), ha="center", fontsize=6.6)
    ax.text(0.5, -0.31, note, transform=ax.transAxes, ha="center", fontsize=6.4, color=MUTED)
    ax.set_title(title, fontsize=7.8, fontweight="bold", loc="left", pad=6)


def plot_overview(ranks, comparison, robustness, out_path):
    """Drei Heatmaps mit gemeinsamen Zeilen (Verfahren)."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.4, 2.75), sharey=True,
                                           width_ratios=[5, 5, 4])
    # (A) mittlerer Rang ueber alle 15 Konfigurationen eines Szenarios
    values = ranks.values
    texts = [[f"{v:.2f}".replace(".", ",") for v in row] for row in values]
    best = np.isclose(values, values.min(axis=0))
    draw_heatmap(ax_a, values, texts, RANK_CMAP, (1, 5), lambda v: v < 2.1, best)
    label_scenarios(ax_a, True, "(A) Mittlerer Rang", "1 = bestes Verfahren, fett = Spaltenbester")

    # (B) signifikante Vorteile : Nachteile von PROBO (r_rb < 0 = PROBO besser)
    balance = np.full((len(ALGORITHMS), len(SCENARIOS)), np.nan)
    texts = [[""] * len(SCENARIOS) for _ in ALGORITHMS]
    for i, algo in enumerate(ALGORITHMS):
        if algo == REFERENCE:
            continue
        for j, (scenario, intensity) in enumerate(SCENARIOS):
            r_rb = significant(comparison, scenario, intensity, "B", algo)
            wins, losses = (r_rb < 0).sum(), (r_rb > 0).sum()
            balance[i, j], texts[i][j] = wins - losses, f"{wins} : {losses}"
    draw_heatmap(ax_b, balance, texts, BALANCE_CMAP, (-10, 10), lambda v: abs(v) > 7.5)
    ax_b.text(2, list(ALGORITHMS).index(REFERENCE), "Vorteile : Nachteile von PROBO",
              ha="center", va="center", fontsize=6.8, color=MUTED, style="italic")
    label_scenarios(ax_b, True, "(B) PROBO gegen …", "Anzahl signifikanter Unterschiede (von 15)")

    # (C) signifikante Verschlechterungen gegenueber nominal (r_rb > 0 = schlechter)
    worse = np.array([[(significant(robustness, s, level, "A", algo) > 0).sum()
                       for s, level in SCENARIOS[1:]] for algo in ALGORITHMS])
    draw_heatmap(ax_c, worse, worse.astype(str), LOSS_CMAP, (0, 15), lambda v: v > 12)
    label_scenarios(ax_c, False, "(C) Verschlechterungen", "signifikant, ggü. nominal (von 15)")

    fig.subplots_adjust(left=0.092, right=0.995, top=0.9, bottom=0.24, wspace=0.06)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def load_table(prefix, run):
    """Fertige Testtabelle aus results/tables/; bricht mit Hinweis ab, wenn sie fehlt."""
    path = config.RESULTS_DIR / "tables" / f"{prefix}_{run}_{METRIC}.csv"
    if not path.exists():
        raise SystemExit(f"{path} fehlt - zuerst postprocessing.wilcoxon_iterations und "
                         "postprocessing.wilcoxon_robustness ausfuehren.")
    return pd.read_csv(path)


if __name__ == "__main__":
    csv = Path(sys.argv[1]) if len(sys.argv) > 1 else config.latest_results_csv()
    # Tabellen zuerst laden, damit ein fehlender Schritt vor dem langen Einlesen auffaellt
    comparison = load_table("wilcoxon_checkpoints", csv.stem)
    robustness = load_table("wilcoxon_robustheit", csv.stem)

    plt.rcParams.update({"font.size": 7.5})
    ranks = mean_ranks(load_iteration(csv))
    print(ranks.round(2).to_string())
    out_path = config.run_figures_dir(csv, "rang") / "ergebnisuebersicht.png"
    plot_overview(ranks, comparison, robustness, out_path)
    print(out_path)
