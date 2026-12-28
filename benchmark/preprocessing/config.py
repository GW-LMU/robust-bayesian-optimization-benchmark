# preprocessing/config.py
#
# Zentrale Einstellungen des Benchmarks (Verfahren, Funktionen, Szenarien, Budget, Seeds)
# und Ablageorte der Ergebnisse.

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw"

FIGURES_DIR = RESULTS_DIR / "figures"


def run_figures_dir(run, kind):
    """Abbildungsordner results/figures/<Lauf>/<kind>, wird bei Bedarf angelegt."""
    path = FIGURES_DIR / Path(run).stem / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_name_from_table(table_path, prefix):
    """Laufname aus dem Dateinamen einer Ergebnistabelle (ohne Praefix und Metrik)."""
    import re
    stem = Path(table_path).stem.removeprefix(prefix)
    return re.sub(r"_(simple_regret|instantaneous_regret|cumulative_regret|M\d_(BO|POM|ROBUST))$",
                  "", stem)


def latest_results_csv():
    """Neueste Ergebnis-CSV in results/raw/ (nach Aenderungsdatum) - Standard der Auswerteskripte.
    Erfasst lokale (results_*.csv) und von AWS gesammelte Laeufe (<RUN_NAME>.csv)."""
    candidates = [p for p in RAW_DIR.glob("*.csv") if not p.name.startswith("experiment_plan_")]
    if not candidates:
        raise SystemExit(f"Keine Ergebnis-CSV in {RAW_DIR} gefunden - Pfad als Argument angeben.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


# Einstellungen je Verfahren. "surrogate_model" und "acquisition" waehlen das Verfahren,
# alle uebrigen Eintraege werden vom Runner als Keyword-Argumente an die run_*()-Funktion
# des Verfahrens uebergeben (siehe experiment_runner.select_and_run_variant).
# Kernel der BoTorch-Verfahren (GP_BO, RP_BO, STABLEOPT): "RBF_ARD", "Matern52_ARD"
# oder "Matern32_ARD", jeweils mit dimensionsskaliertem LogNormal-Prior (Hvarfner et al. 2024).
# Surrogat-Kernel einheitlich Matern-3/2, damit Unterschiede nicht von der Kernel-Familie kommen.
# Abweichungen (methodisch bedingt, siehe docs/VERFAHREN.md):
#   PROBO: Matern-3/2 mit ARD wie die anderen, aber mit Outputscale und ohne Rauschen.
#          PROBO fuer dim > 1 (Paper: nur dim = 1) baut auf Rodemanns unveroeffentlichtem
#          Notebook homo_bo_compare_af.ipynb auf; ARD und Matern-3/2 in R^d sind ergaenzt.
#   AIRBO: Surrogat ist der MMD-Kernel ueber Punktwolken mit RBF-Basiskernel (Yang et al. 2023),
#          als Kern des Verfahrens bewusst unveraendert.
ALGORITHM_CONFIGS = {

    "GP_BO": {
        "surrogate_model": "GP_BO",
        "acquisition": "LCB",            
        "kernel": "Matern32_ARD",
        "beta": 1.0,                    
        "num_restarts": 10,             
        "raw_samples": 512,
    },

    "PROBO": {
        "surrogate_model": "PROBO",
        "acquisition": "GLCB",
        "kernel": "Matern32",           # "Matern32" oder "RBF" (uncertainty_aware_bo); ARD, eine Laengenskala je Dimension
        # Imprecision-Parameter. c = 1 statt 50 (Default in uncertainty_aware_bo): Auf standardisierten
        # y ist die Credal-Set-Breite 2c/S_k * |w(x)| dann in derselben Groessenordnung
        # wie Mittelwert- und Standardabweichungsterm. Bei c = 50 dominiert sie um Faktor 50-100,
        # GLCB wird fast reine Exploration und ueberdeckt einen Prior-Fehler delta.
        "c": 1.0,
        # True: Prior-Mittelwert c_hat, length_scale und outputscale werden in jeder
        # Iteration per Marginal Likelihood gefittet, wie bei GP_BO/StableOpt/RP_BO
        # und wie km in Rodemanns R-Code (im Szenario prior_error danach erneut unter
        # dem eingefrorenen Mittelwert c_hat + delta, siehe scenarios/prior_error.py).
        # False: die festen Werte unten werden verwendet, c_hat analytisch (GLS).
        "fit_hyperparameters": True,
        "length_scale": 1.0,            # nur bei fit_hyperparameters = False (gilt fuer alle Dimensionen)
        "outputscale": 1.0,             # nur bei fit_hyperparameters = False
        "prior_mean_max": 5.0,          # Prior-Mittelwert-Menge M in [-5, 5]
        "n_prior_means": 250,           # Anzahl M-Kandidaten je Vorzeichen
        "tau": 1.0,                     # Gewicht der Standardabweichung (wie sqrt(beta) bei den anderen)
        "rho": 1.0,                     # Gewicht der Credal-Set-Breite (nur GLCB)
        "focus_points": 1000,           # Focus Search (Rodemann & Augustin 2024)
        "focus_maxit": 5,
        "focus_restarts": 5,
    },

    "RP_BO": {
        "surrogate_model": "RP_BO",
        "acquisition": "LCB",            # wie GP_BO, nur Ausreisser-Likelihood anders
        "kernel": "Matern32_ARD",
        "beta": 1.0,                    # nur fuer LCB
        "num_restarts": 10,
        "raw_samples": 512,
    },

    "STABLEOPT": {
        "surrogate_model": "STABLEOPT",
        "acquisition": "LCB",           # robuste Min-Max-LCB (Bogunovic et al. 2018, Minimierungs-Form)
        "kernel": "Matern32_ARD",
        "beta": 1.0,
        "epsilon": None,                # Stabilitaetsradius; None = METRIC_EPSILON (wie M3)
        "norm": "linf",                 # "linf" = eps-Wuerfel (wie M3), "l2" = eps-Kugel (Paper-Beispiel)
        "n_delta_candidates": 64,       # Zufallspunkte der Stoerungsmenge (+ delta=0 und 2*dim Achsenpunkte)
        "num_restarts": 10,             # optimize_acqf, wie GP_BO
        "raw_samples": 512,
    },

    "AIRBO": {
        "surrogate_model": "AIRBO",
        "acquisition": "LCB",           # LCB auf dem MMD-GP (Yang et al. 2023, Minimierungs-Form); Kernel fest MMD mit RBF-Basis
        "beta": 1.0,
        "noise_std": None,              # Eingabeunsicherheit P_x; None = stochastic_input-Intensitaet bzw. METRIC_SIGMA
        "n_cloud_samples": 50,
        "use_nystrom": True,
        "sub_samp_size": 20,            # Nystroem-Rang h
        "num_restarts": 10,             # optimize_acqf (L-BFGS-B wie im Paper), wie GP_BO
        "raw_samples": 512,
        "fit_max_iter": 100,            # L-BFGS-Iterationen fuer die Hyperparameter (Laengenskalen, alpha, Outputscale, Rauschen)
    },
}


# Verfahren, die tatsaechlich gerechnet werden (muessen in ALGORITHM_CONFIGS stehen).
ALGORITHMS = ["GP_BO",
              "PROBO",
              "STABLEOPT",
              "AIRBO",
              "RP_BO",
              ]


FUNCTIONS = [1, 6, 11, 16, 21]
DIMENSIONS = [2, 5, 10]
INSTANCES = [1]                    

N_START_SAMPLES = 10
N_WIEDERHOLUNG = 30
EVALUATION_BUDGET = 100                                     # Auswertungen gesamt, inkl. Startpunkte
N_ITERATIONS = EVALUATION_BUDGET - N_START_SAMPLES          # BO-Iterationen pro Lauf
MASTER_SEED = 42


N_JOBS = 10
THREADS_PER_JOB = 1                 # Torch/BLAS-Threads pro Prozess (1 vermeidet Ueberbelegung)

PRIOR_SIGMAS = [0.0, 0.5, 2.0]      # Intensitaeten prior_error (0.0 = nominal, wird entfernt)
INPUT_SIGMAS = [0.0, 0.25, 0.5]     # Intensitaeten stochastic_input (0.0 = nominal, wird entfernt)

# Szenarien, die gerechnet werden. Die Seeds haengen nur von der Wiederholung ab, deshalb
# sind auch getrennt gerechnete Szenarien gepaart vergleichbar.
SCENARIOS = ["nominal", "prior_error", "stochastic_input"]

BOUNDS = [-5.0, 5.0]                # Suchraum je Dimension, vorgegeben durch die BBOB-Suite

# Parameter der Robustheitsmetriken (postprocessing/metrics.py).
# Bewusst FEST und fuer alle Szenarien gleich, damit die Metriken vergleichbar sind.
# M1-M6 werden mitgerechnet, in der Arbeit aber nicht ausgewertet. METRIC_EPSILON ist zugleich
# der Stabilitaetsradius von STABLEOPT, METRIC_SIGMA die Annahme von AIRBO ohne Eingaberauschen.
METRIC_SIGMA = 0.25                 # Std. des Eingaberauschens (M2, M4, M5, M6)
METRIC_EPSILON = 0.25               # Radius des Worst-Case-Wuerfels (M3)
METRIC_SHIFT = 0.3                  # Verschiebung des Rausch-Mittelwerts (M4)
METRIC_DRO_RHO = 0.1                # KL-Radius der Ambiguitaetsmenge (M5)
METRIC_CVAR_ALPHA = 0.9             # CVaR-Niveau (M6)
METRIC_N_MC = 500                   # Monte-Carlo-Stichproben
METRIC_N_WORST_CASE = 500           # Kandidaten der Worst-Case-Suche
METRIC_N_RESTARTS = 3               # lokale Verfeinerungen der Worst-Case-Suche
METRIC_N_SHIFT_DIRECTIONS = 8       # Richtungen fuer den Shift
