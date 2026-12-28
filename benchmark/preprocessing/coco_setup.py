# preprocessing/coco_setup.py
#
# Anbindung an die BBOB-Suite der COCO-Plattform (Paket cocoex).

import glob
import re
import shutil
import uuid
from functools import lru_cache
import cocoex
import numpy as np

cocoex.log_level("warning")      # keine "COCO INFO"-Zeilen pro f_opt-Abfrage

@lru_cache(maxsize=1)
def get_suite():
    """BBOB-Suite, einmal je Prozess geladen."""
    # Eine BBOB-Suite fuer den ganzen Prozess (ohne Observer -> keine COCO-Logs)
    return cocoex.Suite("bbob", "", "")


def get_problem(funktion, dimension, instance=1, suite=None):
    """BBOB-Problem zu Funktion, Dimension und Instanz."""
    suite = get_suite() if suite is None else suite
    return suite.get_problem_by_function_dimension_instance(
        function=funktion, dimension=dimension, instance=instance
    )

# Exakter Optimalwert f_opt einer BBOB-Funktion (Minimum, nicht negiert).
# cocoex stellt f_opt nicht direkt bereit. Deshalb wird die Funktion einmal mit einem
# COCO-Observer ausgewertet und f_opt aus der Kopfzeile der .dat-Datei gelesen; der
# temporaere Ordner exdata/fopt_probe_* wird danach geloescht.
# (Idee und grosse Teile dieser Funktion stammen von Claude.)
@lru_cache(maxsize=None)
def get_bbob_fopt_exact(funktion, dimension, instance=1):
    """Exakter Optimalwert f_opt."""
    suite = cocoex.Suite("bbob", "", "")
    problem = suite.get_problem_by_function_dimension_instance(
        function=funktion, dimension=dimension, instance=instance)

    result_folder = f"fopt_probe_{funktion}_{dimension}_{instance}_{uuid.uuid4().hex[:8]}"
    observer = cocoex.Observer("bbob", f"result_folder: {result_folder}")
    try:
        problem.observe_with(observer)
        problem(np.zeros(dimension))  # ein einziger Dummy-Aufruf reicht, um das Log zu erzeugen
    finally:
        problem.free()

    dat_files = glob.glob(f"exdata/{result_folder}/data_f{funktion}/*.dat")
    if not dat_files:
        raise RuntimeError(
            f"COCO-Observer hat keine .dat-Datei fuer Funktion {funktion}, "
            f"Dimension {dimension} erzeugt (erwartet unter exdata/{result_folder}/)."
        )
    with open(dat_files[0]) as fh:
        first_line = fh.readline()
    match = re.search(r"Fopt \(([-\d.eE+]+)\)", first_line)
    if match is None:
        raise RuntimeError(
            f"Konnte 'Fopt (...)' nicht aus der .dat-Kopfzeile lesen: {first_line!r}"
        )
    fopt_raw = float(match.group(1))

    shutil.rmtree(f"exdata/{result_folder}", ignore_errors=True)

    return fopt_raw



def evaluate_bbob_function(x, problem):
    """Rauschfreier Funktionswert an x."""
    x_numpy = np.asarray(x, dtype=float).reshape(-1)
    return float(problem(x_numpy))
