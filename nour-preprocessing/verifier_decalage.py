"""Vérifier à l'œil (et en chiffres) le décalage EEG <-> lunettes sur un participant.

Usage (depuis la racine du projet) :
    python nour-preprocessing/verifier_decalage.py                      -> P001 (sample), bloc gauche-droite
    python nour-preprocessing/verifier_decalage.py data/CURATED/P002/P002_day-1_task-artefact_multimodal.bdf
    python nour-preprocessing/verifier_decalage.py <fichier.bdf> haut-bas       -> Fp1/Fp2 contre gaze_y
    python nour-preprocessing/verifier_decalage.py <fichier.bdf> clignements    -> Fp1/Fp2 contre la pupille

Pour P001 avec un autre bloc : remplace <fichier.bdf> par sample/CURATED/P001/P001_day-1_task-artefact_multimodal.bdf

Idée : pendant le bloc « bouger les yeux gauche-droite » (marqueurs 10008 -> 10009),
le mouvement doit apparaître AU MÊME MOMENT dans l'EEG (F9 - F10) et dans le regard (gaze_x).
"""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

warnings.filterwarnings("ignore")
# Racine du projet = le premier dossier parent qui contient starting_notebooks/
#   (le script marche donc à la racine OU dans un sous-dossier comme nour-preprocessing/)
HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "starting_notebooks").is_dir())
sys.path.insert(0, str(ROOT / "starting_notebooks"))
from bdf_loader import load_bdf  # noqa: E402

FS = 1000
bdf = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sample/CURATED/P001/P001_day-1_task-artefact_multimodal.bdf"
bloc = sys.argv[2] if len(sys.argv) > 2 else "gauche-droite"

# Pour chaque bloc : marqueurs de début/fin, signal EEG, signal des lunettes, noms pour la figure.
# Dans les trois cas les deux signaux sont EN MIROIR :
#  - gauche-droite : regard à gauche -> F9 - F10 monte, gaze_x descend
#  - haut-bas      : regard en haut  -> Fp1/Fp2 monte (l'avant de l'œil se rapproche du front),
#                    gaze_y descend (en pixels, y = 0 est en haut de l'image)
#  - clignements   : la paupière descend -> grand pic vers le haut sur Fp1/Fp2,
#                    la pupille est cachée -> son diamètre chute
BLOCS = {
    "gauche-droite": ("10008", "10009", "F9 - F10", "gaze_x (px)"),
    "haut-bas": ("10010", "10011", "moyenne Fp1/Fp2", "gaze_y (px)"),
    "clignements": ("10006", "10007", "moyenne Fp1/Fp2", "pupille gauche (mm)"),
}
if bloc not in BLOCS:
    sys.exit(f"Bloc inconnu : {bloc}. Choix possibles : {', '.join(BLOCS)}")
code_debut, code_fin, nom_eeg, nom_lunettes = BLOCS[bloc]
raw, df, _ = load_bdf(bdf)
t = np.arange(len(df)) / FS

# 1. Les marqueurs du bloc choisi
onsets = {a["description"]: a["onset"] for a in raw.annotations}
debut, fin = onsets[code_debut], onsets[code_fin]
print(f"Marqueurs : le bloc '{bloc}' va de {debut:.2f} s à {fin:.2f} s")

# 2. Les deux signaux à comparer (filtrés sous 5 Hz : les mouvements des yeux sont lents)
b, a = butter(2, 5, btype="low", fs=FS)
if bloc == "gauche-droite":
    brut_eeg, brut_lunettes = df["F9"] - df["F10"], df["gaze_x"]
elif bloc == "haut-bas":
    brut_eeg, brut_lunettes = (df["Fp1"] + df["Fp2"]) / 2, df["gaze_y"]
else:
    brut_eeg, brut_lunettes = (df["Fp1"] + df["Fp2"]) / 2, df["pupildiameter_le"]
eeg = filtfilt(b, a, brut_eeg.to_numpy())
gaze = filtfilt(b, a, pd.Series(brut_lunettes).interpolate(limit_direction="both").to_numpy())

# 3. On fait « glisser » le regard dans le temps (de -20 s à +20 s)
#    et on garde le décalage où il ressemble le plus à l'EEG pendant le bloc (± 5 s autour).
#    Attention au sens : quand on regarde à GAUCHE, F9 - F10 MONTE (l'avant de l'œil, chargé +,
#    se rapproche de F9) alors que gaze_x DESCEND (moins de pixels). Les deux signaux sont en miroir :
#    on cherche donc la corrélation la plus NÉGATIVE.
def z(x):
    return (x - x.mean()) / x.std()

i0, i1 = int((debut - 5) * FS), int((fin + 5) * FS)
morceau_eeg = z(eeg[i0:i1:10])
decalages = np.arange(-20, 20.01, 0.01)
ressemblance = []
for d in decalages:
    j0, j1 = i0 + int(round(d * FS)), i1 + int(round(d * FS))
    ressemblance.append(-np.mean(morceau_eeg * z(gaze[j0:j1:10])))  # signe - : signaux en miroir
ressemblance = np.array(ressemblance)
decalage = decalages[ressemblance.argmax()]
print(f"=> décalage : {decalage:+.2f} s (positif = les lunettes sont en retard), "
      f"ressemblance = {ressemblance.max():.2f} (1 = identique)")
if ressemblance.max() < 0.6:
    print("   ATTENTION : ressemblance faible, le chiffre n'est pas fiable -> regarde la figure")

# 4. La figure : si les lunettes sont en retard, leur mouvement tombe dans le cadre pointillé
zone = (t > min(debut, debut + decalage) - 5) & (t < max(fin, fin + decalage) + 5)
fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
ax[0].plot(t[zone], eeg[zone]); ax[0].set_ylabel(f"EEG {nom_eeg} (µV)")
ax[1].plot(t[zone], gaze[zone], color="tab:orange"); ax[1].set_ylabel(nom_lunettes)
for a_ in ax:
    a_.axvspan(debut, fin, color="red", alpha=0.12)
ax[1].axvspan(debut + decalage, fin + decalage, color="none", ec="k", ls="--", lw=1.5)
ax[1].set_xlabel("temps (s)")
fig.suptitle(f"{bdf.stem[:4]} — zone rouge = consigne '{bloc}' ; "
             f"cadre pointillé = la consigne décalée de {decalage:+.1f} s")
plt.tight_layout()
plt.show()