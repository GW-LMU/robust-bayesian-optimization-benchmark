
# preprocessing/experiment_design.py
#
# Erstellt den Versuchsplan: vollstaendige Kombination aus Szenario, Verfahren, Funktion,
# Dimension, Instanz, Stoerungsstufe und Wiederholung (Werte aus config.py).

from itertools import product
from preprocessing import config
from preprocessing.coco_setup import get_bbob_fopt_exact

# Intensitaetsstufen je Szenario (aus config); nominal hat nur Stufe 0.0
def get_scenario_intensities(scenario):
    """Stoerungsstufen eines Szenarios."""
    if scenario == "nominal":
        return [0.0]
    if scenario == "prior_error":
        return config.PRIOR_SIGMAS
    if scenario == "stochastic_input":
        return config.INPUT_SIGMAS
    raise ValueError(f"Unbekanntes Szenario: {scenario}")


# Staerke der beiden Stoerungen: (prior_sigma, input_sigma), 0.0 = Stoerung nicht aktiv
def get_scenario_sigmas(scenario, intensity):
    """(prior_sigma, input_sigma) zu Szenario und Stufe."""
    return (intensity if scenario == "prior_error" else 0.0,
            intensity if scenario == "stochastic_input" else 0.0)


def create_experiment_table():
    """Versuchsplan als Liste von Dicts, ein Eintrag je Optimierungslauf.

    Enthaelt auch die Stufe 0.0 der Stoerszenarien; diese entspricht dem nominalen Fall
    und wird mit remove_duplicate_nominal_runs() entfernt.
    """
    experiments = []

    for scenario in config.SCENARIOS:

        intensities = get_scenario_intensities(scenario)

        for (
            algorithm,
            function,
            dimension,
            instance,
            intensity,
            repetition
        ) in product(
            config.ALGORITHMS,
            config.FUNCTIONS,
            config.DIMENSIONS,
            config.INSTANCES,
            intensities,
            range(config.N_WIEDERHOLUNG)
        ):

            prior_sigma, input_sigma = get_scenario_sigmas(scenario, intensity)

            task_id = (
                f"{algorithm}"
                f"_f{function}"
                f"_d{dimension}"
                f"_i{instance}"
                f"_{scenario}"
                f"_level{intensity:g}"
                f"_r{repetition:02d}"
            )

            experiment = {
                "task_id": task_id,
                "algorithm": algorithm,
                "surrogate_model": config.ALGORITHM_CONFIGS[algorithm]["surrogate_model"],
                "acquisition_func": config.ALGORITHM_CONFIGS[algorithm]["acquisition"],
                "function": function,
                "dimension": dimension,
                "instance": instance,
                "scenario": scenario,
                "intensity": float(intensity),
                "prior_sigma": float(prior_sigma),
                "input_sigma": float(input_sigma),
                "repetition": repetition,
                "n_start_samples": config.N_START_SAMPLES,
                "budget": config.EVALUATION_BUDGET,
                "f_opt": get_bbob_fopt_exact(function, dimension, instance),   # roh, Minimierung
            }

            experiments.append(experiment)

    return experiments


# Intensität 0.0 bei einem Störungsszenario entspricht dem nominalen Fall.
# Diese Läufe werden entfernt, damit der nominale Fall nur einmal gerechnet wird.
def remove_duplicate_nominal_runs(experiments):
    """Entfernt Stufe 0.0 der Stoerszenarien (entspricht nominal)."""
    filtered_experiments = [
        experiment
        for experiment in experiments
        if experiment["scenario"] == "nominal" or experiment["intensity"] != 0.0]
    return filtered_experiments
