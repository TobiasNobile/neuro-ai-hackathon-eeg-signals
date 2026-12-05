# Nettoyage classique de l'EEG — `nettoyage_classique.py`

## Installation (une seule fois)

```powershell
pip install mne-icalabel onnxruntime python-picard
```

Mettre `nettoyage_classique.py` dans `nour-preprocessing/`.

## Lancer (depuis la racine du projet)

```powershell
# un participant (tâche artefact + tâche vidéo du jour 1)
python nour-preprocessing/nettoyage_classique.py data/CURATED/P002

# tous les participants téléchargés
python nour-preprocessing/nettoyage_classique.py data/CURATED

# une seule tâche
python nour-preprocessing/nettoyage_classique.py data/CURATED/P002 --tache artefact
```

Durée : environ 10 s pour une tâche artefact, environ 1 à 2 min pour une tâche vidéo.

## Les étapes (et pourquoi)

| # | Étape | Pourquoi |
|---|---|---|
| 1 | Garder les 64 électrodes EEG + leur position (montage) | l'interpolation et l'ICA ont besoin des positions |
| 2 | **Détecter les muscles** à 1 000 Hz (MNE `annotate_muscle_zscore`, 105–120 Hz) | les muscles se voient surtout au-dessus de 100 Hz, que le filtre va enlever ; 105–120 Hz évite le secteur à 100 et 125 Hz |
| 3 | Filtre 1–100 Hz + coupe-bande à 50, 75, 100 Hz | enlève les dérives lentes et le secteur (présent à tous les multiples de 25 Hz) |
| 4 | Rééchantillonnage à 250 Hz | 4 fois moins de points : l'ICA va beaucoup plus vite |
| 5 | **Mauvaises électrodes** (plates, ou écart-type > 3,5 écarts robustes) → interpolation | une électrode défectueuse fausse la référence moyenne et l'ICA |
| 6 | **Référence moyenne** | standard pour l'ICA et ICLabel ; faite après la réparation des électrodes |
| 7 | **ICA** (Picard, 30 sources) + **ICLabel** : on retire les sources yeux, muscles, cœur, secteur, bruit dont la probabilité ≥ 0,75 | enlève les artefacts sans jeter de données |
| 8 | Filtre final 1–45 Hz | comme les organisateurs (48 Hz) |

Tous les réglages sont en haut du script (seuils ICLabel, nombre de sources, seuil « vidéo polluée »…).

## Ce qui est produit (`resultats_nettoyage/`)

**Pour chaque enregistrement** (`<P>_<jour>_<tache>/`) :
- `spectre_avant_apres.png` : le spectre de chaque électrode, brut puis nettoyé
- `composantes_ica.csv` et `composantes_retirees_*.png` : la classe ICLabel de chaque source, et les sources retirées

**Tâche artefact (vérité terrain)** :
- `verification_consignes.csv` : % du temps détecté « muscle » pendant chaque consigne (repos, clignements, yeux, tête, mâchoire, avaler)
- `extrait_clignements.png`, `extrait_machoire.png`, `extrait_tete_gauche_droite.png` : avant / après nettoyage

**Tâche vidéo (pour le classifieur)** :
- `videos.csv` : une ligne par vidéo (début, émotion, valence, arousal, % muscles, `pollue_muscles`)
- `videos_brut-epo.fif`, `videos_nettoye-epo.fif` : une époque de 10 s par vidéo (MNE)
- `mesures_brut.csv`, `mesures_nettoye.csv` : la log-puissance par bande (delta → gamma) et par électrode pour chaque vidéo, avec les notes. **Prêt pour un classifieur.**
- `muscles_par_video.png`, `extrait_video_la_plus_polluee.png`

**Les 3 versions pour le classifieur** :
1. `mesures_brut.csv` → EEG brut (filtre + référence : la baseline de Delorme 2023)
2. `mesures_nettoye.csv` → EEG nettoyé
3. `mesures_nettoye.csv` en gardant seulement `pollue_muscles == False` → nettoyé sans les vidéos polluées

**Résumé** : `resume_nettoyage.csv` (une ligne par enregistrement : électrodes réparées, sources retirées par classe, % de muscles…).

## Premier résultat (P001, tâche artefact)

- Mauvaises électrodes : Fz, FC1, PO8
- ICA : 3 sources retirées, toutes des **yeux** ; **aucune source musculaire** retirée (la seule source « muscle » avait une probabilité de 0,63 < 0,75)
- Détecteur de muscles : mâchoire 100 % du temps, avaler 75 %, tête haut-bas 49 %, repos 6 %, clignements et yeux 0 % → il détecte bien les muscles, et seulement eux
- Sur les figures : les clignements et les mouvements des yeux **disparaissent** après nettoyage, mais l'activité des muscles pendant la consigne « mâchoire » (T8, F8) **reste**. **Le nettoyage classique enlève les yeux, pas les muscles.**

## Limites

- Les seuils des mauvaises électrodes et du détecteur de muscles sont des repères simples, à présenter comme tels.
- 30 sources d'ICA : rapide, mais les muscles, très étalés, se capturent mal avec peu de sources.
- Le marqueur de repos (10000) apparaît deux fois : le script prend la première occurrence.
