# postprocessing/convergence_plots.py
#
# Konvergenzplots (Mean Optimization Path) mit 95%-Konfidenzintervallen.
# Aufruf aus benchmark/: python postprocessing/convergence_plots.py [csv]
#   (ohne Argument: neueste CSV in results/raw/)
#
# Eingabe: Ergebnis-CSV mit einer Zeile je Lauf und Iteration (nur status == "ok" zaehlt).
# Ausgabe: PNG-Dateien im Abbildungsordner des Laufs, Unterordner "konvergenz":
#   - plot_convergence_by_function:   Vergleich der Verfahren in einem Szenario
#   - plot_convergence_per_algorithm: ein Verfahren, nominal gegen die Stoerstufen
# Zwei Optiken: "standard" (Linie mit Band) und "rodemann" (Linie mit Fehlerbalken).

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# benchmark/ in den Suchpfad aufnehmen, damit "preprocessing" beim Direktaufruf gefunden wird
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing import config

# Farben wie OPPONENT_COLORS in wilcoxon_iterations.py, PROBO zusaetzlich orange.
# Die Reihenfolge bestimmt auch die Reihenfolge in der Legende; Verfahren ohne Daten
# in der CSV werden uebersprungen.
ALGO_COLORS = {"GP_BO": "#2a78d6", "PROBO": "#eb6834", "STABLEOPT": "#2e9e5b",
               "RP_BO": "#8a5cc2", "AIRBO": "#1a9fb3"}


# ----------------------------------------------------------------------------
# Konvergenz mit 95%-Konfidenzintervallen
# ----------------------------------------------------------------------------
# Optik "standard" mit ARITHMETIC_MEAN = False: Der Simple Regret streut ueber mehrere
# Groessenordnungen, daher wird auf der log10-Skala gemittelt: Linie = 10^mean(log10 r) (geometrisches Mittel),
# Band = 10^(mean +/- t_{0.975, n-1} * sd / sqrt(n)) ueber die Wiederholungen.
# Optik "rodemann": arithmetisches Mittel wie der Mean Optimization Path (MOP,
# Rodemann & Augustin 2024, Def. 6), KI = mean +/- t_{0.975, n-1} * sd / sqrt(n).

# Reihenfolge und Beschriftung der Szenarien; "nominal" muss an erster Stelle stehen,
# weil SCENARIO_ORDER[1:] als Liste der Stoerszenarien verwendet wird
SCENARIO_ORDER = ["nominal", "prior_error", "stochastic_input"]
SCENARIO_LABELS = {"nominal": "Nominal", "prior_error": "Prior-Fehler",
                   "stochastic_input": "Stochastischer Input"}
# Linienstile (Farbe, Linienart) der Intensitaetsstufen pro Verfahren: nominal = grauer
# Referenzfall, Stoerstufen als geordnete Blau-Stufen (hell = schwach, dunkel = stark).
# Es werden hoechstens so viele Stufen gezeichnet, wie hier Stile stehen.
LEVEL_STYLES = [("#3987e5", "-"), ("#104281", "-")]
NOMINAL_STYLE = ("#898781", "--")
# Farben fuer Text, Achsenbeschriftung und Gitter der Standard-Optik
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
# Schriftgroessen: Bildtitel, Funktionsname ueber den Spalten, Legende. Die Bilder sind
# rund 21 Zoll breit und werden in der Arbeit stark verkleinert, daher groesser als ueblich.
SUPTITLE_SIZE, FUNCTION_SIZE, LEGEND_SIZE = 16, 17, 17

# Robustheitsmetrik -> Achsenbeschriftung (M1-M6 siehe postprocessing/metrics.py)
ROBUST_METRIC_LABELS = {
    "M1": "M1 Nominaler Regret",
    "M2": "M2 Erwartete Performance",
    "M3": "M3 Worst-Case-Performance",
    "M4": "M4 Shift-Performance",
    "M5": "M5 DRO-Performance",
    "M6": "M6 CVaR",
}
# Spalte in der Ergebnis-CSV -> Achsenbeschriftung; legt auch fest, welche Metriken
# geladen und geplottet werden koennen.
# M1-M6 liegen je Empfehlungsregel vor: _BO = best observed, _POM = posterior mean,
# _ROBUST = robuster Kandidat (nur STABLEOPT)
METRIC_LABELS = {
    "simple_regret": "Simple Regret",
    "instantaneous_regret": "Instantaneous Regret",
    "cumulative_regret": "Cumulative Regret",
    **{f"{m}_{rule}": f"{label} ({rule})" for rule in ("BO", "POM", "ROBUST")
       for m, label in ROBUST_METRIC_LABELS.items()},
}

# Optik "rodemann": angelehnt an die Konvergenzplots in Rodemann & Augustin (2024)
# (ggplot-Stil: dunkelgraues Panel, weisses Gitter, Mittelwert mit Fehlerbalken
# pro Iteration statt Band). PROBO gruen, GP_BO hellgrau wie im Paper.
RODEMANN_COLORS = {"GP_BO": "#e6e6e6", "PROBO": "#1fa37f", "STABLEOPT": "#f2c14e",
                   "RP_BO": "#c9a4f0", "AIRBO": "#7fd6e3"}
RODEMANN_PANEL = "#5e5e5e"


def ci_curve(runs, metric, geometric=True):
    """Mittel und 95%-KI pro Iteration ueber die Wiederholungen.

    geometric=True: geometrisches Mittel (auf log10 gemittelt),
    geometric=False: arithmetisches Mittel = Mean Optimization Path (Rodemann).

    Parameter:
        runs:   Zeilen genau einer Einstellung (Verfahren, Funktion, Dimension, Szenario, Stufe)
        metric: Name der auszuwertenden Spalte

    Rueckgabe: (Iterationen, Mittelwert, untere KI-Grenze, obere KI-Grenze).
    Bei nur einer Wiederholung ist das KI nicht definiert (NaN).
    """
    # Zeilen = Iterationen, Spalten = Wiederholungen
    curves = runs.pivot_table(index="iteration", columns="repetition", values=metric)
    if geometric:
        # Werte <= 0 haben keinen Logarithmus -> vorher auf 1e-12 anheben
        curves = np.log10(curves.clip(lower=1e-12))
    # n je Iteration zaehlen, falls einzelne Wiederholungen dort keinen Wert haben
    n = curves.notna().sum(axis=1)
    mean = curves.mean(axis=1)
    # halbe KI-Breite: t-Quantil * Standardfehler (Stichproben-Standardabweichung, ddof=1)
    half = stats.t.ppf(0.975, n - 1) * curves.std(axis=1, ddof=1) / np.sqrt(n)
    if geometric:
        # zurueck auf die Originalskala; das Band ist dort asymmetrisch um das Mittel
        return curves.index.values, 10 ** mean, 10 ** (mean - half), 10 ** (mean + half)
    # untere KI-Grenze kann negativ werden -> fuer die log-Achse nach unten begrenzen
    return curves.index.values, mean, (mean - half).clip(lower=1e-12), mean + half


# True: auch in der Standard-Optik arithmetisches Mittel (MOP, Rodemann & Augustin 2024)
# statt geometrischem Mittel; die Optik "rodemann" ist immer arithmetisch
ARITHMETIC_MEAN = True


def geometric(optik):
    """True, wenn in dieser Optik das geometrische Mittel verwendet wird.

    Das ist nur in der Standard-Optik mit ARITHMETIC_MEAN = False der Fall.
    """
    return optik != "rodemann" and not ARITHMETIC_MEAN


def mean_label(optik):
    """Bezeichnung des verwendeten Mittelwerts fuer den Bildtitel."""
    return "geometrisches Mittel" if geometric(optik) else "arithmetisches Mittel (MOP)"


def style_axis(ax, optik="standard"):
    """Gestaltet ein Panel: log-Skala, untere Grenze der y-Achse, Gitter und Rahmen.

    Erst nach dem Zeichnen der Kurven aufrufen, weil die untere Grenze der y-Achse
    aus den bereits vorhandenen Linien bestimmt wird.

    Parameter:
        ax:    Matplotlib-Achse des Panels
        optik: "standard" oder "rodemann"
    """
    ax.set_yscale("log")
    if not geometric(optik):
        # Arithmetisches KI reicht oft unter 0 -> Achse nicht an den Baendern/Fehlerbalken,
        # sondern an den Mittelwertkurven ausrichten (auch ueber sharey-Nachbarn);
        # Intervalle mit unterer Grenze <= 0 enden dann am unteren Rand
        # (nur beschriftete Linien: die Kappen der Fehlerbalken sind ebenfalls Line2D)
        lines = [ln for a in ax.get_shared_y_axes().get_siblings(ax) for ln in a.get_lines()
                 if not ln.get_label().startswith("_")]
        ys = np.concatenate([np.asarray(ln.get_ydata(), dtype=float) for ln in lines] or [[]])
        lows = ys[ys > 0]
        if lows.size:
            ax.set_ylim(bottom=min(lows) / 3)
    # ggplot-Stil: dunkles Panel, weisses Gitter, kein Rahmen
    if optik == "rodemann":
        ax.set_facecolor(RODEMANN_PANEL)
        ax.grid(True, which="major", color="white", lw=0.6, alpha=0.6)
        ax.grid(True, which="minor", axis="x", color="white", lw=0.3, alpha=0.3)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#3a3a3a", labelsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        return
    # Standard-Optik: helles Gitter, Rahmen nur links und unten
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")


def draw(ax, runs, metric, color, ls, label, optik="standard"):
    """Zeichnet eine Mittelwertkurve mit 95%-KI in ein Panel.

    Parameter:
        ax:        Matplotlib-Achse des Panels
        runs:      Zeilen genau einer Einstellung (siehe ci_curve)
        metric:    Name der auszuwertenden Spalte
        color, ls: Farbe und Linienart (ls wird in der Optik "rodemann" nicht verwendet)
        label:     Name in der Legende
        optik:     "standard" (KI als Band) oder "rodemann" (KI als Fehlerbalken)
    """
    x, m, lo, hi = ci_curve(runs, metric, geometric=geometric(optik))
    if optik == "rodemann":
        # errorbar erwartet Abstaende zum Mittelwert, keine absoluten Grenzen
        ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor=color,
                    elinewidth=0.9, capsize=1.5, capthick=0.6, alpha=0.75)
        ax.plot(x, m, color=color, lw=1.6, label=label)
        return
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(x, m, color=color, ls=ls, lw=2, label=label)


def fig_legend(fig, axes, optik="standard"):
    """Eine Legende fuer das ganze Bild unter den Panels, aus allen Panels gesammelt
    (so fehlt kein Verfahren, auch wenn es im ersten Panel keine Daten hat).

    Parameter:
        fig:   Matplotlib-Figure
        axes:  Array aller Panels
        optik: derzeit ohne Einfluss auf die Legende
    """
    # Name -> Linie; setdefault behaelt je Name nur den ersten Eintrag
    handles = {}
    for ax in np.ravel(axes):
        for h, name in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(name, h)
    legend = fig.legend(list(handles.values()), list(handles), loc="lower center",
                        ncol=len(handles), frameon=False, fontsize=LEGEND_SIZE,
                        bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=2.5)
    # Linien nur in der Legende dicker, die Kurven bleiben unveraendert
    for line in legend.get_lines():
        line.set_linewidth(4)
    # unten Platz fuer die Legende freihalten (0.5 Zoll, unabhaengig von der Bildhoehe)
    fig.tight_layout(rect=(0, 0.5 / fig.get_figheight(), 1, 1))


def load(csv_path):
    """Laedt die Ergebnis-CSV und behaelt nur erfolgreiche Laeufe (status == "ok").

    Parameter:
        csv_path: Pfad zur Ergebnis-CSV

    Rueckgabe: DataFrame mit den Einstellungs- und Metrikspalten.
    """
    # Nur vorhandene Spalten laden (aeltere CSVs haben noch M1-M6 ohne Regel-Suffix)
    wanted = {"algorithm", "function", "dimension", "scenario", "intensity",
              "repetition", "iteration", "status", *METRIC_LABELS}
    df = pd.read_csv(csv_path, usecols=lambda c: c in wanted, low_memory=False)
    return df[df["status"] == "ok"]


def plot_convergence_per_algorithm(csv_path, out_dir=None, metric="simple_regret", optik="standard"):
    """Pro Verfahren und Stoerszenario: Wirkung der Stoerstufen, nominal als Referenz.

    Ein Bild je (Verfahren, Szenario). Zeilen = Dimensionen, Spalten = BBOB-Funktionen,
    Linien = nominal (Stufe 0) + Intensitaetsstufen. Jede Zelle enthaelt genau eine
    Funktion -> gemittelt wird nur ueber die Wiederholungen (MOP pro Funktion).

    Parameter:
        csv_path: Pfad zur Ergebnis-CSV
        out_dir:  Zielordner (Standard: "konvergenz/pro_verfahren" des Laufs)
        metric:   Spalte aus METRIC_LABELS
        optik:    "standard" oder "rodemann"

    Rueckgabe: Liste der geschriebenen Dateien.
    """
    df = load(csv_path)
    # nur Verfahren und Stoerszenarien, die in der CSV vorkommen, in fester Reihenfolge
    algorithms = [a for a in ALGO_COLORS if a in df["algorithm"].unique()]
    scenarios = [s for s in SCENARIO_ORDER[1:] if s in df["scenario"].unique()]
    functions = sorted(df["function"].unique())
    dims = sorted(df["dimension"].unique())
    n_rep = df["repetition"].nunique()
    out_dir = Path(out_dir) if out_dir else config.run_figures_dir(csv_path, "konvergenz/pro_verfahren")
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = []
    for algo in algorithms:
        for scen in scenarios:
            # kein sharey: f1 und f11 liegen Groessenordnungen auseinander, daher je Panel eigene y-Achse
            fig, axes = plt.subplots(len(dims), len(functions),
                                     figsize=(4.2 * len(functions), 2.9 * len(dims)),
                                     sharex=True, squeeze=False)
            for r, dim in enumerate(dims):
                for c, fn in enumerate(functions):
                    ax = axes[r, c]
                    sub = df[(df["algorithm"] == algo) & (df["dimension"] == dim)
                             & (df["function"] == fn)]
                    nominal = sub[sub["scenario"] == "nominal"]
                    if not nominal.empty:
                        draw(ax, nominal, metric, *NOMINAL_STYLE, "nominal (Stufe 0)", optik)
                    # Stoerstufen aufsteigend, passend zu den Stilen von hell nach dunkel
                    levels = sorted(sub.loc[sub["scenario"] == scen, "intensity"].unique())
                    for (color, ls), level in zip(LEVEL_STYLES, levels):
                        draw(ax, sub[(sub["scenario"] == scen) & (sub["intensity"] == level)],
                              metric, color, ls, f"Stufe {level:g}", optik)
                    style_axis(ax, optik)
                    # Beschriftung nur am Rand: Funktion oben, Dimension links, Iteration unten
                    if r == 0:
                        ax.set_title(f"f{fn}", fontsize=FUNCTION_SIZE, fontweight="bold", color=INK)
                    if c == 0:
                        ax.set_ylabel(f"d = {dim}\n{METRIC_LABELS[metric]} (log)", fontsize=9, color=INK)
                    if r == len(dims) - 1:
                        ax.set_xlabel("Iteration", fontsize=9, color=INK)
            fig.suptitle(f"{METRIC_LABELS[metric]}: {algo} – {SCENARIO_LABELS[scen]} vs. nominal\n"
                         f"{mean_label(optik)} über {n_rep} Wiederholungen, "
                         f"{'Fehlerbalken' if optik == 'rodemann' else 'Band'} = 95%-KI",
                         fontsize=SUPTITLE_SIZE, color=INK)
            fig_legend(fig, axes, optik)
            optik_suffix = "_rodemann" if optik == "rodemann" else ""
            out_path = out_dir / f"{metric}_{algo}_{scen}{optik_suffix}.png"
            fig.savefig(out_path, dpi=200)
            plt.close(fig)
            paths.append(out_path)
    return paths


def plot_convergence_by_function(csv_path, out_path=None, metric="simple_regret",
                                 scenario="nominal", intensity=0.0, optik="standard"):
    """Vergleich der Verfahren pro Funktion in einem Szenario.

    Zeilen = Dimensionen, Spalten = BBOB-Funktionen, Linien = Verfahren.

    Parameter:
        csv_path:  Pfad zur Ergebnis-CSV
        out_path:  Zieldatei (Standard: Ordner "konvergenz" des Laufs)
        metric:    Spalte aus METRIC_LABELS
        scenario:  Szenario aus SCENARIO_ORDER
        intensity: Stoerstufe des Szenarios (nominal: 0)
        optik:     "standard" oder "rodemann"

    Rueckgabe: Pfad der geschriebenen Datei.
    """
    df = load(csv_path)
    df = df[(df["scenario"] == scenario) & (df["intensity"] == intensity)]
    functions = sorted(df["function"].unique())
    dims = sorted(df["dimension"].unique())
    n_rep = df["repetition"].nunique()

    # kein sharey: f1 und f11 liegen Groessenordnungen auseinander, daher je Panel eigene y-Achse
    fig, axes = plt.subplots(len(dims), len(functions), figsize=(4.2 * len(functions), 2.9 * len(dims)),
                             sharex=True, squeeze=False)
    for r, dim in enumerate(dims):
        for c, fn in enumerate(functions):
            ax = axes[r, c]
            sub = df[(df["dimension"] == dim) & (df["function"] == fn)]
            colors = RODEMANN_COLORS if optik == "rodemann" else ALGO_COLORS
            for algo, color in colors.items():
                runs = sub[sub["algorithm"] == algo]
                if not runs.empty:
                    draw(ax, runs, metric, color, "-", algo, optik)
            style_axis(ax, optik)
            # Beschriftung nur am Rand: Funktion oben, Dimension links, Iteration unten
            if r == 0:
                ax.set_title(f"f{fn}", fontsize=FUNCTION_SIZE, fontweight="bold", color=INK)
            if c == 0:
                ax.set_ylabel(f"d = {dim}\n{METRIC_LABELS[metric]} (log)", fontsize=9, color=INK)
            if r == len(dims) - 1:
                ax.set_xlabel("Iteration", fontsize=9, color=INK)
    fig.suptitle(f"{METRIC_LABELS[metric]} pro Funktion – {SCENARIO_LABELS[scenario]} (Stufe {intensity:g})\n"
                 f"{mean_label(optik)} über {n_rep} Wiederholungen, "
                 f"{'Fehlerbalken' if optik == 'rodemann' else 'Band'} = 95%-KI", fontsize=SUPTITLE_SIZE, color=INK)
    fig_legend(fig, axes, optik)
    optik_suffix = "_rodemann" if optik == "rodemann" else ""
    out_path = out_path or config.run_figures_dir(csv_path, "konvergenz") / f"{metric}_dim_x_funktion_{scenario}_{intensity:g}{optik_suffix}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


# False: im Hauptaufruf nur die Regret-Verlaeufe plotten, M1-M6 auslassen
INCLUDE_ROBUST_METRICS = False


if __name__ == "__main__":
    # Ohne Argument: neueste CSV in results/raw/ (nach Aenderungsdatum)
    csv = sys.argv[1] if len(sys.argv) > 1 else config.latest_results_csv()
    # nur die Kopfzeile lesen, um die vorhandenen Spalten zu kennen
    columns = pd.read_csv(csv, nrows=0).columns
    # _ROBUST-Spalten sind leer, solange kein Verfahren robuste Kandidaten liefert (STABLEOPT)
    robust_cols = [c for c in columns if c.endswith("_ROBUST")]
    filled = (pd.read_csv(csv, usecols=robust_cols, low_memory=False).notna().any()
              if robust_cols and INCLUDE_ROBUST_METRICS else pd.Series(dtype=bool))
    # vorhandene Metriken, ohne leere _ROBUST-Spalten (nicht gepruefte Spalten gelten als gefuellt)
    metrics = [m for m in METRIC_LABELS if m in columns and filled.get(m, True)]
    if not INCLUDE_ROBUST_METRICS:
        # nur die Regret-Verlaeufe (MOP), keine M1-M6-Robustheitsmetriken
        metrics = [m for m in metrics if not m.startswith("M")]
    out_dir = config.run_figures_dir(csv, "konvergenz")
    # alle vorkommenden Paare (Szenario, Stufe), sortiert nach SCENARIO_ORDER und Stufe
    settings = (pd.read_csv(csv, usecols=["scenario", "intensity", "status"], low_memory=False)
                .query("status == 'ok'")[["scenario", "intensity"]].drop_duplicates()
                .assign(o=lambda d: d["scenario"].map(SCENARIO_ORDER.index))
                .sort_values(["o", "intensity"]))
    for metric in metrics:
        # Aufbau wie die Gewinnrate: ein Bild pro Szenario und Stufe,
        # Zeilen = Dimension, Spalten = Funktion, Linien = Verfahren
        for scenario, intensity in settings[["scenario", "intensity"]].itertuples(index=False):
            print(plot_convergence_by_function(
                csv, out_dir / f"konvergenz_{scenario}_{intensity:g}_{metric}.png",
                metric=metric, scenario=scenario, intensity=intensity))
        # zusaetzlich ein Bild pro Verfahren und Stoerszenario: nominal vs. Stoerstufen
        for path in plot_convergence_per_algorithm(csv, metric=metric):
            print(path)
