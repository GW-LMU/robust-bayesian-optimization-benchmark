# preprocessing/seed_manager.py
#
# Zentrale Zufallssteuerung. Jeder Seed haengt nur vom Master-Seed, dem Zweck (z. B.
# "initial_design") und der Wiederholung ab, nicht vom Verfahren oder Szenario. Damit
# erhalten alle Verfahren dieselben Zufallsbedingungen (Common Random Numbers).

import hashlib
import numpy as np

from preprocessing.config import MASTER_SEED, N_WIEDERHOLUNG


def make_seed(purpose, repetition):
    """Leitet per SHA-256 einen 64-Bit-Seed aus (MASTER_SEED, purpose, repetition) ab."""
    key = f"{MASTER_SEED}|{purpose}|{repetition}"

    digest = hashlib.sha256(
        key.encode("utf-8")
    ).digest()

    return int.from_bytes(
        digest[:8],
        byteorder="little")


# Erstellt einen unabhaengigen NumPy-Generator
def get_rng(purpose, repetition):
    """Unabhaengiger NumPy-Generator fuer Zweck und Wiederholung."""
    return np.random.default_rng(make_seed(purpose, repetition))


# Liefert die Seeds aller Wiederholungen fuer einen Zweck.
def get_seeds(purpose):
    """Seeds aller Wiederholungen fuer einen Zweck."""
    return [make_seed(purpose, i) for i in range(N_WIEDERHOLUNG)]


# Feste Seed-Listen pro Zweck, Index = Wiederholung.
# Eingaberauschen (und die Prior-Richtung nur bei direction="random") holen sich ihren
# Generator direkt ueber get_rng("input_noise" | "prior", repetition).
START_SAMPLE_SEEDS = get_seeds("initial_design")
ALGORITHM_SEEDS = get_seeds("algorithm")
