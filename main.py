# Start aus dem Hauptordner, wie in Anhang E der Arbeit beschrieben.
# Leitet an benchmark/main.py weiter, alle Optionen sind gleich:
#     python main.py                      # kompletter Plan (11.250 Läufe)
#     python main.py --max-experiments 3  # kurzer Testlauf
# Relative Pfade (z. B. bei --output) beziehen sich auf den Ordner benchmark/.

import os
import runpy
import sys
from pathlib import Path

BENCHMARK_DIR = Path(__file__).resolve().parent / "benchmark"

if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("Hinweis: Es startet der vollstaendige Versuchsplan, aus den in der Config erstellten Parametern\n"
              "Kurzer Test: python main.py --max-experiments 3   |   Abbrechen: Strg+C",
              flush=True)
    os.chdir(BENCHMARK_DIR)
    sys.path.insert(0, str(BENCHMARK_DIR))
    runpy.run_path(str(BENCHMARK_DIR / "main.py"), run_name="__main__")
