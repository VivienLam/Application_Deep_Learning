import os
import subprocess
import sys
import time
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent
BRIQUES = ["classification.py", "localisation.py", "defauts_rares.py", "pompes.py"]

(DOSSIER / "resultats").mkdir(exist_ok=True)
env = {**os.environ, "PYTHONIOENCODING": "utf-8"}   # pour les accents sous Windows
debut = time.perf_counter()
for brique in BRIQUES:
    t = time.perf_counter()
    print(f"\n===== {brique} =====", flush=True)
    with open(DOSSIER / "resultats" / brique.replace(".py", ".txt"), "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, str(DOSSIER / brique)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", env=env)
        for ligne in p.stdout:
            print(ligne, end="", flush=True)
            f.write(ligne)
        p.wait()
    if p.returncode != 0:
        sys.exit(f"{brique} a échoué (voir projet/resultats/{brique.replace('.py', '.txt')})")
    print(f"--> {brique} : {time.perf_counter() - t:.0f} s")

print(f"\nTotal : {(time.perf_counter() - debut) / 60:.1f} min")