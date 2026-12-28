# postprocessing/wilcoxon_iterations.py
#
# Wilcoxon-Vorzeichen-Rang-Test an festen Checkpoints statt nur in der letzten
# Iteration (CHECKPOINTS, vorab festgelegt). Liegt ein Checkpoint hinter der
# letzten Iteration eines Settings, wird stattdessen die letzte Iteration getestet.
#
# Pro Setting (Szenario x Intensitaet x Funktion x Dimension) und Checkpoint t
# wird das Referenzverfahren (PROBO) gegen jedes andere Verfahren getestet:
#     d_r(t) = log10(m_PROBO,r(t)) - log10(m_B,r(t))      (gepaart ueber Wiederholung r)
# Test, Pratt-Behandlung der Nulldifferenzen und r_rb wie in statistics.py.
#
# Darstellung als "vorzeichenbehafteter p-Wert":
#     s(t) = -log10(p(t)) * Richtung,  Richtung = +1 wenn PROBO besser (r_rb < 0)
# Oberhalb des grauen Bands ist PROBO signifikant besser, unterhalb signifikant
# schlechter, im Band kein signifikanter Unterschied (p >= 0.05).
#
# Mehrfachtests: Holm-Korrektur ueber alle Tests eines Settings, also ueber
# Checkpoints x Gegner (hier 5 x 4 = 20 Tests). Durch die wenigen, vorab
# festgelegten Checkpoints bleibt die Korrektur scharf genug.

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing import config
from postprocessing.plot_style import (LABEL, NOTE, PANEL, PRINT_WIDTH, TICK, finish,
                                       inch_grid, pt, side_labels)
from postprocessing.statistics import (EFFECT_CMAP, INK, MUTED, SCENARIO_LABELS,
                                       holm, log, save_table, wilcoxon_diff)

REFERENCE = "PROBO"
OPPONENT_COLORS = {"GP_BO": "#2a78d6", "STABLEOPT": "#2e9e5b", "RP_BO": "#8a5cc2",
                   "AIRBO": "#1a9fb3"}
ALPHA = 0.05
GRID = "#e1e0d9"
CHECKPOINTS = (1, 25, 50, 75, 100)      # 100 > 90 Iterationen -> getestet wird t = 90


def load_all_iterations(csv_path, metric="simple_regret", scenarios=None):
    """Laedt eine Metrik fuer alle Iterationen der erfolgreichen Laeufe."""
    cols = ["algorithm", "function", "dimension", "scenario", "intensity",
            "repetition", "iteration", "status", metric]
    parts = []
    # Die CSV kann mehrere GB gross sein -> stueckweise lesen und sofort filtern
    for chunk in pd.read_csv(csv_path, usecols=cols, chunksize=200_000):
        keep = chunk["status"] == "ok"
        if scenarios is not None:
            keep &= chunk["scenario"].isin(scenarios)
        parts.append(chunk[keep])
    return pd.concat(parts).drop(columns="status")


def wilcoxon_per_iteration(df, metric="simple_regret", reference=REFERENCE,
                           checkpoints=CHECKPOINTS):
    """Referenz gegen jedes andere Verfahren, je Setting und Checkpoint."""
    rows = []
    setting_keys = ["scenario", "intensity", "function", "dimension"]
    for setting, sub in df.groupby(setting_keys):
        # Spalten = (Verfahren, Wiederholung), Zeilen = Iteration
        wide = sub.pivot_table(index="iteration", columns=["algorithm", "repetition"],
                               values=metric)
        algorithms = wide.columns.get_level_values(0).unique()
        if reference not in algorithms:
            continue
        ref = wide[reference]
        # Checkpoints hinter dem Budget auf die letzte Iteration setzen
        last = wide.index.max()
        tested = sorted({min(c, last) for c in checkpoints})
        for opponent in [a for a in algorithms if a != reference]:
            other = wide[opponent]
            reps = ref.columns.intersection(other.columns)
            for iteration in tested:
                a, b = ref.loc[iteration, reps], other.loc[iteration, reps]
                valid = a.notna() & b.notna()
                if valid.sum() < 2:
                    continue
                rows.append({**dict(zip(setting_keys, setting)), "iteration": iteration,
                             "comparison": f"{reference} vs. {opponent}", "A": reference,
                             "B": opponent,
                             **wilcoxon_diff(log(a[valid]) - log(b[valid]))})
    table = pd.DataFrame(rows)
    table["p_holm"] = table.groupby(setting_keys)["p"].transform(lambda p: holm(p.values))
    # Vorzeichenbehafteter p-Wert: + = Referenz besser, - = Referenz schlechter
    table["signed_log_p"] = -np.log10(table["p_holm"].clip(lower=1e-300)) * -np.sign(table["r_rb"])
    return table


def p_ticks(limit):
    """y-Ticks in -log10(p)-Einheiten, beschriftet mit dem p-Wert (beide Richtungen)."""
    levels = [(0.0, ""), (-np.log10(ALPHA), f"{ALPHA:g}"), (3.0, "10⁻³")]
    levels += [(float(e), f"10⁻{str(e).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))}")
               for e in range(6, int(limit) + 1, 3)]
    ticks, labels = [], []
    for value, label in levels:
        ticks += [value] if value == 0 else [-value, value]
        labels += [label] if value == 0 else [label, label]
    order = np.argsort(ticks)
    return np.array(ticks)[order], np.array(labels)[order]


def plot_wilcoxon_over_iterations(table, scenario, intensity, out_path, reference=REFERENCE):
    """Ein Bild pro Szenario und Intensitaet: Zeilen = Dimension, Spalten = Funktion,
    je Panel eine Linie pro Gegner (vorzeichenbehafteter, Holm-korrigierter p-Wert)."""
    sub = table[(table["scenario"] == scenario) & (table["intensity"] == intensity)]
    functions = sorted(sub["function"].unique())
    dims = sorted(sub["dimension"].unique())
    opponents = [o for o in OPPONENT_COLORS if o in sub["B"].unique()]
    opponents += [o for o in sub["B"].unique() if o not in opponents]
    limit = max(3.5, np.ceil(sub["signed_log_p"].abs().max() + 0.3))
    threshold = -np.log10(ALPHA)

    fig, axes = plt.subplots(len(dims), len(functions), sharex=True, sharey=True,
                             figsize=(15, 2.55 * len(dims)),
                             squeeze=False)
    for r, dim in enumerate(dims):
        for c, fn in enumerate(functions):
            ax = axes[r, c]
            panel = sub[(sub["dimension"] == dim) & (sub["function"] == fn)]
            ax.axhspan(-threshold, threshold, color="#efeee9", lw=0, zorder=0)
            ax.axhline(0, color="#c3c2b7", lw=0.8, zorder=1)
            for k, opponent in enumerate(opponents):
                line = panel[panel["B"] == opponent].sort_values("iteration")
                if line.empty:
                    continue
                color = OPPONENT_COLORS.get(opponent, MUTED)
                # Punkte = Tests, seitlich versetzt, damit gleiche p-Werte sichtbar
                # bleiben; die duenne Linie verbindet nur zur Orientierung
                x = line["iteration"] + 1.2 * (k - (len(opponents) - 1) / 2)
                ax.plot(x, line["signed_log_p"], color=color, lw=0.8, alpha=0.45, zorder=2)
                ax.plot(x, line["signed_log_p"], color=color, lw=0, marker="o",
                        markersize=5.5, markeredgecolor="white", markeredgewidth=0.7,
                        label=f"vs. {opponent}", zorder=3)
            ax.set_xticks(sorted(panel["iteration"].unique()))
            ax.set_ylim(-limit, limit)
            ax.grid(True, color=GRID, lw=0.6)
            ax.tick_params(colors=MUTED, labelsize=pt(TICK, 15), length=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#c3c2b7")
            if r == 0:
                ax.set_title(f"f{fn}", fontsize=pt(PANEL, 15), color=INK)
            if c == 0:
                ax.set_ylabel(f"d = {dim}\np-Wert (Holm)", fontsize=pt(LABEL, 15), color=INK)
            if r == len(dims) - 1:
                ax.set_xlabel("Iteration", fontsize=pt(LABEL, 15), color=INK)

    ticks, labels = p_ticks(limit)
    axes[0, 0].set_yticks(ticks, labels)
    for row in axes:
        side_labels(row[-1], reference, True, 15)

    handles, names = axes[0, 0].get_legend_handles_labels()
    label = SCENARIO_LABELS.get(scenario, scenario)
    n_rep = int(sub["n"].max())
    title = (f"Wilcoxon-Vorzeichen-Rang-Test an Checkpoints – {reference} gegen alle Verfahren\n"
                 f"{label}, Stufe {intensity:g}, n = {n_rep} gepaarte Wiederholungen\n"
                 f"Graues Band: p ≥ {ALPHA:g} (kein signifikanter Unterschied) · "
                 f"Holm-korrigiert über Checkpoints × Gegner je Panel")
    fig.tight_layout(w_pad=0.8, h_pad=0.8)
    return finish(fig, title, out_path, 15, handles, names)


def stars(p):
    """Signifikanzsterne zu einem (korrigierten) p-Wert."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < ALPHA else ""


def scenario_title(scenario, intensity):
    """Panel-Titel aus Szenario und Stufe."""
    label = SCENARIO_LABELS.get(scenario, scenario)
    return label if scenario == "nominal" else f"{label}\nStufe {intensity:g}"


LABEL_FILL, LABEL_EDGE = "#efeee9", "#c3c2b7"


CELL_W, CELL_H = 0.44, 0.28       # Zellgroesse in Zoll


def effective_width(n_rows, n_cols, n_cp, height, hspace, wspace, cell_w=CELL_W):
    """Breite, auf die sich die gedruckte Schriftgroesse bezieht: Bildbreite oder, bei hohen
    Bildern, die Breite, bei der die Hoehe gerade noch auf die Seite passt (7,4 Zoll)."""
    width = n_cols * n_cp * cell_w + (n_cols - 1) * wspace + 3.4
    full = n_rows * height * CELL_H + (n_rows - 1) * hspace + 1.6
    # hoechstens so gross, dass "d = 10" noch in eine Zeile der Heatmap passt
    return min(max(width, full * PRINT_WIDTH / 7.4), 15.5)


def draw_row_labels(ax, settings, y_pos, width):
    """Links neben dem Panel: ein Kaestchen je Funktion (ueber ihre Zeilen),
    daneben je Dimension ein eigenes Kaestchen."""
    dim_x0, dim_w = -2.25, 1.65         # in Zellbreiten, links von x = -0.5
    fn_x0, fn_w = dim_x0 - 1.2, 1.15
    pad = 0.06
    style = dict(lw=0.6, facecolor=LABEL_FILL, edgecolor=LABEL_EDGE, clip_on=False)
    for fn in dict.fromkeys(fn for fn, _ in settings):
        rows = [i for i, (f, _) in enumerate(settings) if f == fn]
        top, bottom = y_pos[rows[0]] - 0.5, y_pos[rows[-1]] + 0.5
        ax.add_patch(Rectangle((fn_x0, top + pad), fn_w, bottom - top - 2 * pad, **style))
        ax.text(fn_x0 + fn_w / 2, (top + bottom) / 2, f"f{fn}", ha="center", va="center",
                fontsize=pt(LABEL, width), color=INK, clip_on=False)
        for i in rows:
            ax.add_patch(Rectangle((dim_x0, y_pos[i] - 0.5 + pad), dim_w, 1 - 2 * pad, **style))
            ax.text(dim_x0 + dim_w / 2, y_pos[i], f"d = {settings[i][1]}", ha="center",
                    va="center", fontsize=pt(TICK, width) * 0.95, color=MUTED, clip_on=False)


def settings_layout(table, gap=0.6):
    """Zeilen (Funktion, Dimension) und ihre y-Positionen; zwischen den Funktionen
    eine Luecke von gap Zellen."""
    settings = (table[["function", "dimension"]].drop_duplicates()
                .sort_values(["function", "dimension"]))
    settings = list(settings.itertuples(index=False, name=None))
    functions = [fn for fn, _ in settings]
    block = np.cumsum([0] + [functions[i] != functions[i - 1] for i in range(1, len(settings))])
    y_pos = np.arange(len(settings)) + gap * block
    return settings, y_pos, y_pos[-1] + 1


def draw_effect_panel(ax, sub, settings, y_pos, height, norm, width):
    """Ein Heatmap-Panel: Zeilen = Funktion x Dimension, Spalten = Checkpoint,
    Farbe = r_rb, Sterne = Holm-korrigierte Signifikanz."""
    checkpoints = sorted(sub["iteration"].unique())
    for row in sub.itertuples(index=False):
        i, j = settings.index((row.function, row.dimension)), checkpoints.index(row.iteration)
        if np.isnan(row.r_rb):
            continue
        ax.add_patch(Rectangle((j - 0.5, y_pos[i] - 0.5), 1, 1, lw=0,
                               facecolor=EFFECT_CMAP(norm(row.r_rb))))
        if stars(row.p_holm):
            ax.text(j, y_pos[i], stars(row.p_holm), ha="center", va="center_baseline",
                    fontsize=pt(NOTE, width),
                    color="white" if abs(row.r_rb) > 0.6 else INK)
    ax.set_xlim(-0.5, len(checkpoints) - 0.5)
    ax.set_ylim(height - 0.5, -0.5)
    ax.set_xticks(range(len(checkpoints)), checkpoints)
    ax.set_yticks([])
    ax.tick_params(colors=MUTED, labelsize=pt(TICK, width), length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_wilcoxon_heatmap_by_scenario(table, scenario, out_path, reference=REFERENCE):
    """Ein Bild pro Szenario: Spalten-Panels = Gegner, Zeilen-Bloecke = Intensitaeten
    (nominal: ein Block, gestoerte Szenarien: ein Block je Stufe).
    Je Panel: Zeilen = Funktion x Dimension, Spalten = Checkpoint."""
    sub = table[table["scenario"] == scenario]
    intensities = sorted(sub["intensity"].unique())
    opponents = [o for o in OPPONENT_COLORS if o in sub["B"].unique()]
    opponents += [o for o in sub["B"].unique() if o not in opponents]
    settings, y_pos, height = settings_layout(table)
    norm = Normalize(vmin=-1, vmax=1)
    n_cp = sub["iteration"].nunique()

    hspace, wspace = 1.15, 0.24
    width = effective_width(len(intensities), len(opponents), n_cp, height, hspace, wspace)
    fig, axes, cax = inch_grid(len(intensities), len(opponents), n_cp * CELL_W, height * CELL_H,
                               wspace, hspace)
    for r, intensity in enumerate(intensities):
        for c, opponent in enumerate(opponents):
            ax = axes[r][c]
            panel = sub[(sub["intensity"] == intensity) & (sub["B"] == opponent)]
            draw_effect_panel(ax, panel, settings, y_pos, height, norm, width)
            if c == 0:
                draw_row_labels(ax, settings, y_pos, width)
                block = "Nominal" if scenario == "nominal" else f"Stufe {intensity:g}"
                ax.text(-4.0, (height - 1) / 2, block, fontsize=pt(PANEL, width), color=INK,
                        rotation=90, ha="center", va="center", clip_on=False)
            ax.set_title(f"{reference} vs. {opponent}", fontsize=pt(LABEL, width), color=INK)
            ax.set_xlabel("Iteration", fontsize=pt(LABEL, width), color=INK)

    image = ScalarMappable(norm=norm, cmap=EFFECT_CMAP)
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.set_label(f"Effektstärke r_rb\n← {reference} besser   ·   {reference} schlechter →",
                   fontsize=pt(LABEL, width), color=INK, linespacing=1.35)
    cbar.ax.tick_params(colors=MUTED, labelsize=pt(TICK, width), length=0)
    cbar.outline.set_visible(False)

    n_min, n_max = int(sub["n"].min()), int(sub["n"].max())
    n_text = f"{n_max}" if n_min == n_max else f"{n_min}–{n_max}"
    heading = (f"Wilcoxon-Vorzeichen-Rang-Test an Checkpoints – "
                 f"{SCENARIO_LABELS.get(scenario, scenario)}\n{reference} gegen jedes Verfahren, "
                 f"n = {n_text} gepaarte Wiederholungen\n"
                 f"Holm-korrigiert je Setting: * p < 0,05 · ** p < 0,01 · *** p < 0,001")
    return finish(fig, heading, out_path, width)


def plot_wilcoxon_heatmap(table, out_path, reference=REFERENCE):
    """Verfahrensvergleich: Zeilen-Panels = Gegner, blau = Referenz besser."""
    opponents = [o for o in OPPONENT_COLORS if o in table["B"].unique()]
    opponents += [o for o in table["B"].unique() if o not in opponents]
    return plot_checkpoint_heatmap(
        table, out_path, row_key="B", row_values=opponents,
        row_title=lambda o: f"{reference} vs. {o}",
        colorbar_label=f"Effektstärke r_rb\n← {reference} besser   ·   {reference} schlechter →",
        title=f"Wilcoxon-Vorzeichen-Rang-Test an Checkpoints – {reference} gegen jedes Verfahren")


def plot_checkpoint_heatmap(table, out_path, row_key, row_values, row_title, colorbar_label,
                            title, transpose=False):
    """Uebersicht aller Checkpoint-Tests in einem Bild.

    Spalten-Panels = Szenario x Intensitaet, Zeilen-Panels = Werte von row_key.
    transpose=True dreht das um: Zeilen-Panels = Szenario x Intensitaet,
    Spalten-Panels = Werte von row_key.
    Je Panel: Zeilen = Funktion x Dimension, Spalten = Checkpoint.
    Farbe = Effektstaerke r_rb (blau = d < 0, rot = d > 0),
    Sterne = Holm-korrigierte Signifikanz.
    """
    stages = (table[["scenario", "intensity"]].drop_duplicates()
              .sort_values(["scenario", "intensity"]))
    # nominal zuerst, danach die gestoerten Szenarien
    stages = pd.concat([stages[stages["scenario"] == "nominal"],
                        stages[stages["scenario"] != "nominal"]])
    stages = list(stages.itertuples(index=False, name=None))
    settings, y_pos, height = settings_layout(table)
    norm = Normalize(vmin=-1, vmax=1)

    n_cp = table.groupby(["scenario", "intensity"])["iteration"].nunique().max()
    # Panel-Raster: Liste der Zeilen- und Spalten-Eintraege, je (Filter, Titel)
    value_items = [((row_value,), row_title(row_value)) for row_value in row_values]
    stage_items = [((scenario, intensity), scenario_title(scenario, intensity))
                   for scenario, intensity in stages]
    rows, cols = (stage_items, value_items) if transpose else (value_items, stage_items)
    hspace, wspace = 0.6, 0.26
    # hohe Gesamtbilder: breitere Zellen, sonst bliebe seitlich Platz ungenutzt
    cell_w = 0.56 if len(rows) > 2 else 0.46
    width = effective_width(len(rows), len(cols), n_cp, height, hspace, wspace, cell_w)
    fig, axes, cax = inch_grid(len(rows), len(cols), n_cp * cell_w, height * CELL_H,
                               wspace, hspace)
    for r, (row_key_val, row_label) in enumerate(rows):
        for c, (col_key_val, col_label) in enumerate(cols):
            ax = axes[r][c]
            (scenario, intensity), (value,) = ((row_key_val, col_key_val) if transpose
                                               else (col_key_val, row_key_val))
            sub = table[(table["scenario"] == scenario) & (table["intensity"] == intensity)
                        & (table[row_key] == value)]
            draw_effect_panel(ax, sub, settings, y_pos, height, norm, width)
            if r == 0:
                ax.set_title(col_label, fontsize=pt(LABEL, width), color=INK)
            if c == 0:
                draw_row_labels(ax, settings, y_pos, width)
                # links neben den Beschriftungs-Kaestchen
                ax.text(-3.6, (height - 1) / 2, row_label, fontsize=pt(PANEL, width),
                        color=INK, rotation=90, ha="right", va="center", clip_on=False)
            if r == len(rows) - 1:
                ax.set_xlabel("Iteration", fontsize=pt(LABEL, width), color=INK)

    image = ScalarMappable(norm=norm, cmap=EFFECT_CMAP)
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.set_label(colorbar_label, fontsize=pt(LABEL, width), color=INK, linespacing=1.35)
    cbar.ax.tick_params(colors=MUTED, labelsize=pt(TICK, width), length=0)
    cbar.outline.set_visible(False)

    n_min, n_max = int(table["n"].min()), int(table["n"].max())
    n_text = f"{n_max}" if n_min == n_max else f"{n_min}–{n_max}"
    heading = (f"{title}{', ' if chr(10) in title else chr(10)}n = {n_text} gepaarte Wiederholungen\n"
                 f"Holm-korrigiert je Setting: * p < 0,05 · ** p < 0,01 · *** p < 0,001")
    return finish(fig, heading, out_path, width)


if __name__ == "__main__":
    # Aufruf aus benchmark/: python -m postprocessing.wilcoxon_iterations [csv] [metrik]
    #   oder mit fertiger Tabelle (ohne Neuberechnung):
    #   python -m postprocessing.wilcoxon_iterations --table <wilcoxon_checkpoints_*.csv>
    if len(sys.argv) > 2 and sys.argv[1] == "--table":
        table_path = Path(sys.argv[2])
        table = pd.read_csv(table_path)
        stem = table_path.stem.removeprefix("wilcoxon_checkpoints_")
        run = config.run_name_from_table(table_path, "wilcoxon_checkpoints_")
        stem = stem.removeprefix(run + "_")  # bleibt: Metrik, wie beim normalen Aufruf
        out_dir = config.run_figures_dir(run, "checkpoints")
        print(plot_wilcoxon_heatmap(table, out_dir / f"wilcoxon_checkpoints_heatmap_{stem}.png"))
        for scenario in table["scenario"].unique():
            print(plot_wilcoxon_heatmap_by_scenario(
                table, scenario, out_dir / f"wilcoxon_checkpoints_heatmap_{scenario}_{stem}.png"))
        sys.exit()

    csv = sys.argv[1] if len(sys.argv) > 1 else config.latest_results_csv()
    metric = sys.argv[2] if len(sys.argv) > 2 else "simple_regret"

    table = wilcoxon_per_iteration(load_all_iterations(csv, metric), metric)
    print(save_table(table, f"wilcoxon_checkpoints_{Path(csv).stem}_{metric}"))
    out_dir = config.run_figures_dir(csv, "checkpoints")
    print(plot_wilcoxon_heatmap(table, out_dir / f"wilcoxon_checkpoints_heatmap_{metric}.png"))
    # Variante: ein Bild je Szenario, Spalten = Gegner, Bloecke = Intensitaeten
    for scenario in table["scenario"].unique():
        print(plot_wilcoxon_heatmap_by_scenario(
            table, scenario, out_dir / f"wilcoxon_checkpoints_heatmap_{scenario}_{metric}.png"))
    for (scenario, intensity), _ in table.groupby(["scenario", "intensity"]):
        print(plot_wilcoxon_over_iterations(
            table, scenario, intensity,
            out_dir /
            f"wilcoxon_checkpoints_{scenario}_{intensity:g}_{metric}.png"))
