# Décalage entre l'EEG et les lunettes — Team22 (track Prétraitement)



Pendant la tâche **artefact**, on demande aux participants de bouger les yeux de gauche à droite (zone rouge).

- **En haut, l'EEG (F9 − F10)** capte le mouvement **pendant** la consigne.
- **En bas, les lunettes (`gaze_x`)** montrent le **même** mouvement **environ 8 s plus tard** (cadre pointillé).

Les deux courbes sont en miroir (regard à gauche : F9 − F10 monte, `gaze_x` descend), c'est normal.
Le décalage change d'un participant à l'autre (environ 3 à 20 s).

## Commandes

Depuis la racine du projet :

```powershell
# P001 (fourni dans sample/)
python nour-preprocessing/verifier_decalage.py

# Un autre participant, bloc gauche-droite
python nour-preprocessing/verifier_decalage.py data/CURATED/P002/P002_day-1_task-artefact_multimodal.bdf

# Bloc haut-bas (Fp1/Fp2 contre gaze_y)
python nour-preprocessing/verifier_decalage.py data/CURATED/P002/P002_day-1_task-artefact_multimodal.bdf haut-bas
```

## Lire le résultat

- **décalage positif** : les lunettes sont en retard sur l'EEG (en secondes) ;
- **ressemblance** (0 à 1) : au-dessus de 0,6, la mesure est fiable ; en dessous, regarder la figure.