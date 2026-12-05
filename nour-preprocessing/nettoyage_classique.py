"""Nettoyage classique de l'EEG + repérage des muscles + découpage par vidéo.

POUR CHAQUE PARTICIPANT (jour 1), le script :

  Tâche ARTEFACT (pour vérifier que le nettoyage et le détecteur de muscles marchent) :
    nettoie l'EEG, puis regarde ce qui reste pendant les consignes connues
    (clignements, mâchoire, tête…). C'est notre « vérité terrain ».

  Tâche VIDÉO (pour le classifieur de Théo) :
    nettoie l'EEG, repère les moments pollués par les muscles, découpe une époque de 10 s par vidéo,
    et écrit les 3 versions demandées :
      1. « brut »      : seulement filtré + référence moyenne (la baseline de Delorme 2023)
      2. « nettoye »   : nettoyage classique complet (mauvaises électrodes + ICA)
      3. « nettoye_sans_muscles » : la version 2, sans les vidéos trop polluées par les muscles
                                     (colonne `pollue_muscles` du fichier des vidéos)

LES ÉTAPES DU NETTOYAGE (dans l'ordre, et pourquoi) :
  1. Garder les 64 électrodes EEG, leur donner leur position sur la tête (montage).
  2. Détecter les MUSCLES sur le signal à 1 000 Hz, avant de filtrer : les muscles se voient surtout
     au-dessus de 100 Hz, que le filtre va enlever. (MNE : annotate_muscle_zscore, bande 105-120 Hz,
     choisie pour éviter les pics du secteur à 100 et 125 Hz.)
  3. Filtrer de 1 à 100 Hz et couper le secteur (50, 75, 100 Hz) : enlève les dérives lentes
     et le bruit électrique.
  4. Rééchantillonner à 250 Hz : 4 fois moins de points, calculs (surtout l'ICA) beaucoup plus rapides.
  5. Repérer les MAUVAISES ÉLECTRODES (plates ou beaucoup trop bruitées par rapport aux autres)
     et les reconstruire à partir de leurs voisines (interpolation).
  6. Passer en RÉFÉRENCE MOYENNE : chaque électrode est mesurée par rapport à la moyenne de toutes.
  7. ICA : séparer le signal en sources indépendantes ; ICLabel dit si chaque source est du cerveau,
     des yeux, des muscles, du cœur, du secteur ou du bruit. On retire les sources non cérébrales
     dont la probabilité dépasse le SEUIL (réglable en haut du fichier).
  8. Filtrer à 45 Hz pour la version finale (comme les organisateurs, qui coupent à 48 Hz).

Usage (depuis la racine du projet) :
    python nour-preprocessing/nettoyage_classique.py data/CURATED/P002
    python nour-preprocessing/nettoyage_classique.py data/CURATED          (tous les participants)
    python nour-preprocessing/nettoyage_classique.py data/CURATED/P002 --tache artefact
Sorties dans resultats_nettoyage/<P>_<jour>_<tache>/ et resultats_nettoyage/resume_nettoyage.csv

Il faut :  pip install mne-icalabel onnxruntime python-picard
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "starting_notebooks").is_dir())
sys.path.insert(0, str(ROOT / "starting_notebooks"))
from bdf_loader import load_bdf  # noqa: E402

# ------------------------------------------------------------------ réglages (modifiables)
FS_FINAL = 250                       # fréquence après rééchantillonnage
FILTRE_ICA = (1.0, 100.0)            # filtre utilisé pour l'ICA (ICLabel est entraîné sur 1-100 Hz)
FILTRE_FINAL = (1.0, 45.0)           # filtre de la version finale
SECTEUR = [50, 75, 100]              # pics du secteur à couper (multiples de 25 Hz vus dans ces données)
N_COMPOSANTES = 30                   # nombre de sources pour l'ICA
SEUILS_ICLABEL = {                   # on retire une source si ICLabel en est sûr à ce point
    "eye blink": 0.75, "muscle artifact": 0.75, "heart beat": 0.75,
    "line noise": 0.75, "channel noise": 0.75,
}                                    # (les organisateurs : 0,75 pour les yeux, 0,90 pour le reste)
MUSCLE_Z = 4.0                       # seuil du détecteur de muscles (z-score)
MUSCLE_POLLUE = 0.20                 # une vidéo est « polluée » si plus de 20 % de son temps est musculaire
DUREE_VIDEO = 10.0
BANDES = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
CONSIGNES = {"repos": ("10000", "10001"), "clignements": ("10006", "10007"),
             "yeux_gauche_droite": ("10008", "10009"), "yeux_haut_bas": ("10010", "10011"),
             "tete_gauche_droite": ("10012", "10013"), "tete_haut_bas": ("10014", "10015"),
             "machoire": ("10016", "10017"), "avaler": ("10018", "10019")}
SORTIE = ROOT / "resultats_nettoyage"


# ------------------------------------------------------------------ outils
def premiers_marqueurs(raw):
    """Instant de la PREMIÈRE occurrence de chaque marqueur (le marqueur de repos apparaît deux fois)."""
    debut = {}
    for a in raw.annotations:
        debut.setdefault(str(a["description"]), float(a["onset"]))
    return debut


def videos(bdf, raw):
    """Début (s), émotion et notes de chaque vidéo, d'après metadata.json."""
    participant, jour = bdf.name.split("_")[:2]
    tache = bdf.name.split("_task-")[1].replace("_multimodal.bdf", "")
    meta = json.loads((bdf.parent / f"{participant}_{jour}_metadata.json").read_text(encoding="utf-8"))
    origine = meta["dataset_export"]["segments"][tache]["metadata_time_origin_s"]
    ev = pd.DataFrame(meta["events"])
    ev = ev[ev.trial_type == "emotion_video"].copy()
    ev["debut_s"] = ev["onset_s"] - origine
    ev = ev[(ev.debut_s >= 0) & (ev.debut_s + DUREE_VIDEO <= raw.times[-1])]
    garde = ["debut_s", "emotion_label", "valence_score", "arousal_score", "media_file", "marker_id"]
    return ev[[c for c in garde if c in ev.columns]].reset_index(drop=True)


def montage(raw):
    for nom in ["standard_1005", "colin27_1005"]:
        try:
            raw.set_montage(nom, on_missing="ignore")
            return
        except Exception:
            continue


def mauvaises_electrodes(raw):
    """Électrodes plates ou beaucoup plus bruitées que les autres.
    On mesure l'écart-type de chaque électrode par fenêtres de 1 s, et on prend la MÉDIANE des fenêtres :
    les clignements et les mouvements des yeux, courts et fréquents, ne gonflent alors pas les électrodes
    de devant (Fp1, Fp2, AF7, AF8…), qui sont normalement les plus touchées par les yeux.
    Une électrode est mauvaise si elle est plate (< 0,5 µV) ou si son niveau habituel dépasse de plus de
    4 écarts robustes celui des autres électrodes."""
    x = raw.copy().filter(1, 40).get_data() * 1e6           # en µV
    fs = int(raw.info["sfreq"])
    n = x.shape[1] // fs
    fen = x[:, :n * fs].reshape(x.shape[0], n, fs).std(axis=2)
    ecart = np.median(fen, axis=1)
    log = np.log(ecart + 1e-9)
    med, mad = np.median(log), 1.4826 * np.median(np.abs(log - np.median(log)))
    z = (log - med) / (mad + 1e-9)
    noms = np.array(raw.ch_names)
    plates = noms[ecart < 0.5]
    bruitees = noms[z > 4]
    return sorted(set(plates) | set(bruitees)), {c: round(float(v), 1) for c, v in zip(noms, z)}


def part_muscle(annot, t0, t1):
    """Part du temps entre t0 et t1 annotée « muscle »."""
    total = 0.0
    for a in annot:
        if a["description"] != "BAD_muscle":
            continue
        d0, d1 = a["onset"], a["onset"] + a["duration"]
        total += max(0.0, min(d1, t1) - max(d0, t0))
    return total / (t1 - t0)


def puissances(epochs):
    """log-puissance par bande et par électrode, pour chaque époque (table prête pour un classifieur)."""
    psd = epochs.compute_psd(method="welch", fmin=1, fmax=45, n_fft=int(2 * FS_FINAL))
    p, f = psd.get_data(return_freqs=True)
    cols = {}
    for nom, (lo, hi) in BANDES.items():
        m = np.log10(p[:, :, (f >= lo) & (f < hi)].mean(axis=2) * 1e12)   # en log10(µV²/Hz)
        for j, ch in enumerate(epochs.ch_names):
            cols[f"{ch}_{nom}"] = m[:, j]
    return pd.DataFrame(cols)


# ------------------------------------------------------------------ nettoyage d'un fichier
def nettoyer(bdf, dossier):
    raw0, _, _ = load_bdf(bdf)
    debut = premiers_marqueurs(raw0)
    eeg = [c for c, t in zip(raw0.ch_names, raw0.get_channel_types()) if t == "eeg"]
    raw = raw0.copy().pick(eeg).load_data()
    montage(raw)
    infos = {"electrodes": len(eeg), "duree_min": round(raw.times[-1] / 60, 1)}

    # 2. Muscles, détectés à 1 000 Hz avant tout filtre
    annot_muscle, score_muscle = mne.preprocessing.annotate_muscle_zscore(
        raw, ch_type="eeg", threshold=MUSCLE_Z, min_length_good=0.2, filter_freq=(105, 120))
    infos["muscle_pct_du_temps"] = round(100 * sum(annot_muscle.duration) / raw.times[-1], 1)

    # 3-4. Filtre, secteur, rééchantillonnage
    raw.notch_filter(SECTEUR)
    raw.filter(*FILTRE_ICA)
    raw.resample(FS_FINAL)
    brut = raw.copy()                                      # gardé pour la version « brut »

    # 5. Mauvaises électrodes
    mauvaises, z = mauvaises_electrodes(raw)
    raw.info["bads"] = mauvaises
    if mauvaises:
        raw.interpolate_bads(reset_bads=True)
    infos["mauvaises_electrodes"] = " ".join(mauvaises)
    infos["nb_mauvaises"] = len(mauvaises)

    # 6. Référence moyenne (après avoir réparé les mauvaises électrodes)
    raw.set_eeg_reference("average")
    brut.set_eeg_reference("average")

    # 7. ICA + ICLabel
    from mne_icalabel import label_components
    ica = mne.preprocessing.ICA(n_components=min(N_COMPOSANTES, len(eeg) - len(mauvaises) - 1),
                                method="picard", fit_params=dict(ortho=False, extended=True),
                                random_state=97, max_iter="auto")
    ica.fit(raw)
    lab = label_components(raw, ica, method="iclabel")
    noms, probas = lab["labels"], lab["y_pred_proba"]
    retirees = [i for i, (n, pr) in enumerate(zip(noms, probas)) if n in SEUILS_ICLABEL and pr >= SEUILS_ICLABEL[n]]
    ica.exclude = retirees
    nettoye = ica.apply(raw.copy())
    comp = pd.DataFrame({"composante": range(len(noms)), "classe": noms,
                         "probabilite": np.round(probas, 2), "retiree": [i in retirees for i in range(len(noms))]})
    comp.to_csv(dossier / "composantes_ica.csv", index=False)
    for classe in SEUILS_ICLABEL:
        infos[f"ica_retirees_{classe.replace(' ', '_')}"] = int(((comp.classe == classe) & comp.retiree).sum())
    infos["ica_retirees_total"] = len(retirees)

    # 8. Filtre final
    brut.filter(*FILTRE_FINAL)
    nettoye.filter(*FILTRE_FINAL)
    for r in (brut, nettoye):
        r.set_annotations(annot_muscle + raw0.annotations)

    # Figures communes
    fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for a, r, titre in [(ax[0], brut, "brut (filtre + référence)"), (ax[1], nettoye, "nettoyé (+ électrodes + ICA)")]:
        psd = r.compute_psd(fmin=1, fmax=45)
        p, f = psd.get_data(return_freqs=True)
        a.semilogy(f, (p * 1e12).T, color="grey", alpha=.25, lw=.6)
        a.semilogy(f, np.median(p * 1e12, axis=0), color="black", lw=2, label="médiane")
        a.set(title=titre, xlabel="fréquence (Hz)")
    ax[0].set_ylabel("puissance (µV²/Hz)")
    ax[0].legend()
    fig.suptitle(f"{dossier.name} : spectre avant / après nettoyage")
    fig.tight_layout()
    fig.savefig(dossier / "spectre_avant_apres.png", dpi=110)
    plt.close(fig)
    if retirees:
        figs = ica.plot_components(picks=retirees, show=False)
        figs = figs if isinstance(figs, list) else [figs]
        for k, fg in enumerate(figs):
            for ax_, i in zip(fg.axes, retirees[k * 20:(k + 1) * 20]):
                ax_.set_title(f"ICA{i:02d}\n{noms[i]} {probas[i]:.2f}", fontsize=8)
            fg.savefig(dossier / f"composantes_retirees_{k}.png", dpi=110)
            plt.close(fg)
    return raw0, debut, brut, nettoye, annot_muscle, infos


def figure_extrait(brut, nettoye, t0, t1, titre, fichier, canaux=("Fp1", "Fp2", "F7", "F8", "T7", "T8", "C3", "Cz", "Pz", "O1", "O2")):
    canaux = [c for c in canaux if c in brut.ch_names]
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for a, r, nom in [(ax[0], brut, "brut"), (ax[1], nettoye, "nettoyé")]:
        x, t = r.copy().crop(t0, t1).get_data(picks=canaux, return_times=True)
        for k, c in enumerate(canaux):
            a.plot(t + t0, x[k] * 1e6 - 100 * k, lw=.6, color="black")
        a.set(title=nom, xlabel="temps (s)", yticks=[-100 * k for k in range(len(canaux))], yticklabels=canaux)
    fig.suptitle(titre + " (100 µV entre deux électrodes)")
    fig.tight_layout()
    fig.savefig(fichier, dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ programme principal
def main():
    global SORTIE
    ap = argparse.ArgumentParser()
    ap.add_argument("dossiers", nargs="*", default=[str(ROOT / "sample/CURATED/P001")])
    ap.add_argument("--tache", choices=["emotion-video", "artefact", "les-deux"], default="les-deux")
    ap.add_argument("--jour", default="day-1")
    args = ap.parse_args()
    taches = ["artefact", "emotion-video"] if args.tache == "les-deux" else [args.tache]
    matplotlib.use("Agg")
    SORTIE.mkdir(exist_ok=True)

    fichiers = []
    for d in map(Path, args.dossiers):
        for t in taches:
            fichiers += sorted(d.glob(f"*_{args.jour}_task-{t}_multimodal.bdf"))
            fichiers += sorted(d.glob(f"P*/*_{args.jour}_task-{t}_multimodal.bdf"))
    fichiers = list(dict.fromkeys(f.resolve() for f in fichiers))
    if not fichiers:
        sys.exit("Aucun fichier trouvé : vérifie le dossier et le --jour.")

    resume_path = SORTIE / "resume_nettoyage.csv"
    resume = pd.read_csv(resume_path).to_dict("records") if resume_path.exists() else []
    for bdf in fichiers:
        participant, jour = bdf.name.split("_")[:2]
        tache = bdf.name.split("_task-")[1].replace("_multimodal.bdf", "")
        nom = f"{participant}_{jour}_{tache}"
        dossier = SORTIE / nom
        dossier.mkdir(exist_ok=True)
        print(f"\n{nom} : nettoyage…", flush=True)
        raw0, debut, brut, nettoye, annot_muscle, infos = nettoyer(bdf, dossier)
        ligne = {"participant": participant, "jour": jour, "tache": tache, **infos}
        print(f"   mauvaises électrodes : {infos['mauvaises_electrodes'] or 'aucune'}")
        print(f"   ICA : {infos['ica_retirees_total']} sources retirées "
              f"(yeux {infos['ica_retirees_eye_blink']}, muscles {infos['ica_retirees_muscle_artifact']}, "
              f"cœur {infos['ica_retirees_heart_beat']}, secteur {infos['ica_retirees_line_noise']}, "
              f"bruit {infos['ica_retirees_channel_noise']})")
        print(f"   muscles : {infos['muscle_pct_du_temps']} % du temps")

        if tache == "artefact":
            # Vérité terrain : part du temps « muscle » pendant chaque consigne
            verif = []
            for consigne, (c0, c1) in CONSIGNES.items():
                if c0 in debut and c1 in debut:
                    verif.append({"consigne": consigne, "debut_s": round(debut[c0], 1), "fin_s": round(debut[c1], 1),
                                  "muscle_pct": round(100 * part_muscle(annot_muscle, debut[c0], debut[c1]), 1)})
            V = pd.DataFrame(verif)
            V.to_csv(dossier / "verification_consignes.csv", index=False)
            print("   détecteur de muscles, % du temps par consigne : " +
                  ", ".join(f"{r.consigne} {r.muscle_pct:.0f}" for r in V.itertuples()))
            for consigne in ["machoire", "repos"]:
                m = V[V.consigne == consigne]
                if len(m):
                    ligne[f"muscle_pct_{consigne}"] = float(m.muscle_pct.iloc[0])
            for consigne in ["clignements", "machoire", "tete_gauche_droite"]:
                if consigne in CONSIGNES and CONSIGNES[consigne][0] in debut:
                    t0 = debut[CONSIGNES[consigne][0]] - 1
                    figure_extrait(brut, nettoye, t0, t0 + 7, f"{nom} — consigne « {consigne} »",
                                   dossier / f"extrait_{consigne}.png")

        else:
            # Vidéos : époques de 10 s, 3 versions, mesures prêtes pour le classifieur
            vids = videos(bdf, raw0)
            vids["muscle_pct"] = [round(100 * part_muscle(annot_muscle, t, t + DUREE_VIDEO), 1) for t in vids.debut_s]
            vids["pollue_muscles"] = vids.muscle_pct > 100 * MUSCLE_POLLUE
            ev = np.column_stack([(vids.debut_s * FS_FINAL).round().astype(int), np.zeros(len(vids), int),
                                  np.arange(len(vids))])
            for version, r in [("brut", brut), ("nettoye", nettoye)]:
                ep = mne.Epochs(r, ev, tmin=0, tmax=DUREE_VIDEO - 1 / FS_FINAL, baseline=None,
                                reject_by_annotation=False, preload=True)
                ep.save(dossier / f"videos_{version}-epo.fif", overwrite=True)
                feats = puissances(ep)
                pd.concat([vids, feats], axis=1).to_csv(dossier / f"mesures_{version}.csv", index=False)
            vids.to_csv(dossier / "videos.csv", index=False)
            ligne.update({"videos": len(vids), "videos_polluees": int(vids.pollue_muscles.sum())})
            print(f"   {len(vids)} vidéos, dont {int(vids.pollue_muscles.sum())} polluées par les muscles "
                  f"(> {int(100 * MUSCLE_POLLUE)} % du temps)")
            if len(vids):
                k = int(vids.muscle_pct.idxmax())
                t0 = float(vids.debut_s[k])
                figure_extrait(brut, nettoye, t0, t0 + DUREE_VIDEO,
                               f"{nom} — la vidéo la plus polluée ({vids.emotion_label[k]}, {vids.muscle_pct[k]:.0f} % muscles)",
                               dossier / "extrait_video_la_plus_polluee.png")
                fig, a = plt.subplots(figsize=(11, 3.5))
                a.bar(range(len(vids)), vids.muscle_pct, color=np.where(vids.pollue_muscles, "tab:red", "tab:grey"))
                a.axhline(100 * MUSCLE_POLLUE, color="red", ls="--", lw=1)
                a.set(xlabel="vidéo", ylabel="% du temps musculaire", title=f"{nom} : muscles par vidéo (rouge = polluée)")
                fig.tight_layout()
                fig.savefig(dossier / "muscles_par_video.png", dpi=110)
                plt.close(fig)

        resume = [r for r in resume if not (r["participant"] == participant and r["jour"] == jour and r["tache"] == tache)]
        resume.append(ligne)
        pd.DataFrame(resume).to_csv(resume_path, index=False)

    print(f"\nTerminé. Résultats dans {SORTIE}")


if __name__ == "__main__":
    main()
