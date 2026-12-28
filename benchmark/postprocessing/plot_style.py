# postprocessing/plot_style.py
#
# Gemeinsame Schriftgroessen und Anordnung aller Abbildungen. Die Bilder werden im
# LaTeX-Dokument auf die Textbreite (rund 6,3 Zoll) verkleinert. Deshalb stehen hier
# die Groessen, die GEDRUCKT herauskommen sollen; pt() rechnet sie auf die Bildbreite um.

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

PRINT_WIDTH = 6.3                 # Textbreite im Dokument in Zoll
TITLE, SUBTITLE = 8.6, 7.2        # Ueberschrift, zweite Zeile (Erlaeuterung)
PANEL, LEGEND = 8.6, 8.2          # Funktions-/Verfahrensname ueber den Spalten, Legende
LABEL, TICK, NOTE = 7.2, 6.4, 5.6 # Achsenbeschriftung, Zahlen, Hinweise im Panel
INK, MUTED = "#0b0b0b", "#52514e"


def pt(printed, fig_width):
    """Schriftgroesse im Bild, damit sie bei voller Textbreite 'printed' pt gross ist."""
    return printed * fig_width / PRINT_WIDTH


def side_labels(ax, reference, better_top, fig_width):
    """Richtung rechts neben der Zeile statt im Panel, damit keine Kurve verdeckt wird."""
    top, bottom = (("besser", "schlechter") if better_top else ("schlechter", "besser"))
    for x, y, va, text in ((1.03, 1, "top", f"{reference} {top} →"),
                           (1.12, 0, "bottom", f"← {reference} {bottom}")):
        ax.text(x, y, text, transform=ax.transAxes, rotation=90, ha="left", va=va,
                fontsize=pt(NOTE, fig_width), color=MUTED)


def left_label(fig, text, fig_width):
    """Eine gemeinsame y-Beschriftung links neben allen Zeilen (nach tight_layout aufrufen)."""
    fig.align_ylabels()
    fig.canvas.draw()
    w, h = fig.get_size_inches()
    top, bottom = fig.axes[0].get_position().y1, fig.axes[-1].get_position().y0
    fig.text((fig.get_tightbbox().x0 - 0.12) / w, (top + bottom) / 2, text, rotation=90,
             ha="right", va="center", fontsize=pt(LABEL, fig_width), color=INK)


def _short_number(value, _):
    """0.5, 20, 1000 ausgeschrieben, sehr grosse/kleine Werte als 2·10^7."""
    if 1e-3 <= value < 1e4:
        return f"{value:g}"
    exponent = int(np.floor(np.log10(value) + 1e-9))
    factor = round(value / 10.0 ** exponent)
    return f"$10^{{{exponent}}}$" if factor == 1 else f"${factor}{{\\cdot}}10^{{{exponent}}}$"


def log_ticks(ax, fig_width):
    """Lesbare log-Achse: Zehnerpotenzen; bei weniger als zwei Zehnerpotenzen 1-2-5-Schritte."""
    low, high = np.log10(ax.get_ylim())
    ax.yaxis.set_minor_formatter(NullFormatter())
    if high - low < 2:
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(_short_number))
    else:
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
    ax.tick_params(labelsize=pt(TICK, fig_width))


def _wrapped(fig, x, y, line, size, color, max_width):
    """Text setzen und auf max_width (Zoll) umbrechen, Zeilen moeglichst gleich lang."""
    text = fig.text(x, y, line, fontsize=size, color=color, ha="center", va="bottom",
                    linespacing=1.25)
    width = lambda: text.get_window_extent().width / fig.dpi
    # bevorzugt an " · " trennen, sonst an Leerzeichen
    for n_lines in (1, 2, 3, 4):
        if n_lines > 1:
            words = line.split(" ")
            target, lines, current = len(line) / n_lines, [], ""
            for word in words:
                if current and len(lines) < n_lines - 1 and len(current) + len(word) / 2 > target:
                    lines.append(current)
                    current = word
                else:
                    current = f"{current} {word}".strip()
            text.set_text("\n".join(l.strip("· ") for l in lines + [current]))
        if width() <= max_width:
            break
    return text


def finish(fig, title, out_path, fig_width, handles=None, names=None, line_width=None):
    """Ueberschrift dicht ueber und Legende dicht unter die fertigen Panels setzen, speichern.

    title: erste Zeile = Ueberschrift, weitere Zeilen = kleinere Erlaeuterung."""
    fig.canvas.draw()
    box = fig.get_tightbbox()
    w, h = fig.get_size_inches()
    center, gap = (box.x0 + box.x1) / 2 / w, 0.012 * fig_width
    if handles:
        legend = fig.legend(handles, names, loc="upper center", ncol=len(names), frameon=False,
                            fontsize=pt(LEGEND, fig_width), handlelength=1.6, columnspacing=1.6,
                            handletextpad=0.6, borderaxespad=0, borderpad=0,
                            bbox_to_anchor=(center, (box.y0 - gap) / h))
        for line in legend.get_lines():
            if line_width:
                line.set_linewidth(line_width)
            else:
                line.set_markersize(line.get_markersize() * 1.6)
    head, *rest = title.split("\n")
    y = (box.y1 + gap) / h
    for line in reversed(rest):
        t = _wrapped(fig, center, y, line, pt(SUBTITLE, fig_width), MUTED, box.width)
        y = t.get_window_extent().y1 / fig.dpi / h + 0.05 / h
    _wrapped(fig, center, y, head, pt(TITLE, fig_width), INK, box.width)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out_path


def inch_grid(n_rows, n_cols, panel_w, panel_h, wspace, hspace, bar_width=0.26, bar_gap=0.2,
              bar_share=0.7):
    """Panels mit festen Massen in Zoll plus Achse fuer die Farbskala rechts daneben."""
    grid_w = n_cols * panel_w + (n_cols - 1) * wspace
    grid_h = n_rows * panel_h + (n_rows - 1) * hspace
    w, h = grid_w + bar_gap + bar_width, grid_h
    fig = plt.figure(figsize=(w, h))
    axes = [[fig.add_axes([c * (panel_w + wspace) / w,
                           (grid_h - (r + 1) * panel_h - r * hspace) / h, panel_w / w, panel_h / h])
             for c in range(n_cols)] for r in range(n_rows)]
    bar_h = min(grid_h * bar_share, 7.5)
    cax = fig.add_axes([(grid_w + bar_gap) / w, (grid_h - bar_h) / 2 / h, bar_width / w, bar_h / h])
    return fig, axes, cax
