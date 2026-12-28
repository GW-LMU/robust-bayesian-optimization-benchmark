# main_processing/scenarios/prior_error.py

import numpy as np
import torch

from main_processing.scenarios.nominal import build_tensor   # gemeinsames Startdesign
from preprocessing import config
from preprocessing import seed_manager as sdm


# Szenario "Prior-Fehler" nach Rodemann & Augustin (2024), Imprecise Bayesian
# Optimization, Knowledge-Based Systems 300, 112186.
#
# Die Trainingsdaten bleiben UNVERAENDERT. Gestoert wird das Vorwissen des
# Surrogatmodells: der konstante Prior-Mittelwert m(x) = c des GP.
#
# Definition (in jeder Iteration, fuer alle Verfahren gleich):
#   1) Das Modell schaetzt c frei per Marginal Likelihood -> c_hat (Empirical Bayes,
#      wie im nominalen Szenario und wie in den Original-Codes: BoTorch ConstantMean,
#      Rodemanns km, AIRBO ConstantMean).
#   2) nominal:     das Modell rechnet mit c_hat weiter.
#      prior_error: c wird auf c_hat + delta gesetzt und eingefroren, danach werden
#                   die uebrigen Hyperparameter (Laengenskalen, Rauschen, Outputscale)
#                   erneut gefittet - unter dem falschen Prior.
# delta = 0 ist damit genau das nominale Szenario. delta ist der Abstand zu dem Wert,
# den die Daten nahelegen, gemessen in Standardabweichungen der aktuellen y
# (alle Verfahren standardisieren y in jeder Iteration).
#
# Warum nicht relativ zu 0 (dem Mittelwert der Daten): Der gelernte Wert c_hat liegt
# auf den BBOB-Funktionen typischerweise 1 bis 5 Standardabweichungen UEBER dem
# Datenmittel (das Modell sieht ein Tal als Teil einer grossen Welle). Ein Fehler
# relativ zu 0 waere je nach Funktion unterschiedlich gross und in der Richtung
# verzerrt ("pessimistisch" waere oft in Wahrheit weniger optimistisch).
#
# Richtung (Minimierung, das Surrogat sieht y = f, kleiner = besser):
#   delta < 0 = optimistisch  -> Modell erwartet in unbekannten Regionen bessere (kleinere) Werte
#   delta > 0 = pessimistisch -> Modell erwartet in unbekannten Regionen schlechtere (groessere) Werte


def build_prior_offsets(intensity, direction="alternating"):
    """Prior-Fehler delta je Wiederholung (Vorzeichen x Intensitaet)."""
    # direction:
    #   "alternating" (Standard): gerade Wiederholung optimistisch, ungerade pessimistisch
    #                 -> bei 30 Wiederholungen genau 15/15, beide Richtungen getrennt auswertbar
    #   "random":     Richtung pro Wiederholung zufaellig (alte Version, Seed 42 -> 19/11)
    #   "optimistic" / "pessimistic": alle Wiederholungen in eine Richtung
    offsets = np.empty(config.N_WIEDERHOLUNG, dtype=np.float64)

    for i in range(config.N_WIEDERHOLUNG):
        # sign +1 = optimistisch (Konvention der alten Maximierungs-Version).
        # Fuer y = f wird das Vorzeichen unten umgedreht.
        if direction == "alternating":
            sign = 1.0 if i % 2 == 0 else -1.0
        elif direction == "random":
            rng = sdm.get_rng("prior", i)  # eigener Seed pro Wiederholung
            sign = rng.choice([-1.0, 1.0])
        elif direction == "optimistic":
            sign = 1.0
        elif direction == "pessimistic":
            sign = -1.0
        else:
            raise ValueError(f"Unbekannte Prior-Richtung: {direction}")

        offsets[i] = -sign * intensity      # optimistisch -> niedriger Prior-Mittelwert

    return offsets


def evaluate_prior_error_function(next_x, intensity, objective, rng):
    """Ungestoerte Auswertung, gestoert ist nur der Prior."""
    return objective(next_x)                    # Daten ungestoert, nur der Prior ist falsch

def run_prior_error_function(scenario, intensity, direction="alternating"):
    """Startdesign und Prior-Fehler: (tensor, prior_offsets)."""
    tensor = build_tensor()                                 # saubere Startpunkte, identisch zu nominal
    prior_offsets = build_prior_offsets(intensity, direction)  # ein Wert pro Wiederholung

    return tensor, prior_offsets          # 2 Werte, wie bei nominal

def apply_prior_error(model, prior_mean):
    """
    Setzt den konstanten Prior-Mittelwert eines BoTorch-GP (z. B. SingleTaskGP
    mit Standardize) auf prior_mean und friert ihn ein.
    MUSS vor fit_gpytorch_mll(...) aufgerufen werden, sonst schaetzt der Fit
    den Wert sofort wieder weg.
    """

    mean_module = model.mean_module

    with torch.no_grad():
        mean_module.raw_constant.fill_(float(prior_mean))
    mean_module.raw_constant.requires_grad_(False)

    return model


def fit_with_prior_error(model, prior_offset):
    """
    Fittet einen BoTorch-GP mit ConstantMean nach der Definition oben:
      1) alles frei fitten (inkl. Mittelwert) -> c_hat
      2) prior_offset None (nominal, stochastic_input): fertig, Mittelwert = c_hat
         sonst: Mittelwert auf c_hat + prior_offset einfrieren und neu fitten
         (Startwerte = Ergebnis des freien Fits)
    prior_offset: delta der aktuellen Wiederholung (prior_offsets[repetition]) oder None.
    Rueckgabe: (c_hat, verwendeter Mittelwert) auf der standardisierten y-Skala.
    """
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood

    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    c_hat = float(model.mean_module.constant.detach())
    if prior_offset is None:
        return c_hat, c_hat

    apply_prior_error(model, c_hat + float(prior_offset))
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll)
    return c_hat, float(model.mean_module.constant.detach())
