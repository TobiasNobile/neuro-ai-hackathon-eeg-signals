"""Nettoyage classique de l'EEG + comparaison avec le nettoyage HABS (travail de Nour).

Reprise de la branche `Nour-exploration` (nour-preprocessing/process_nour.py,
nettoyage_classique.py et comparer_habs.py) réunie dans le point d'entrée du
hackathon `process(data_dir, out_dir)`. Les calculs sont identiques ; seuls les
`main()` en ligne de commande sont devenus des fonctions avec paramètres.

Étapes pour chaque enregistrement (tâche artefact et tâche vidéo du jour 1) :
 1. 64 électrodes EEG + montage
 2. détection des muscles à 1 000 Hz (MNE annotate_muscle_zscore, 105-120 Hz)
 3. coupe-bande 50/75/100 Hz, filtre 1-100 Hz, rééchantillonnage à 250 Hz
 4. mauvaises électrodes (plates ou trop bruitées) -> interpolation
 5. référence moyenne
 6. ICA (Picard, 30 sources) + ICLabel : sources yeux, muscles, cœur, secteur,
    bruit retirées si probabilité >= 0,75
 7. filtre final 1-45 Hz
 8. tâche vidéo : une époque de 10 s par vidéo et log-puissance par bande
    (mesures_brut.csv / mesures_nettoye.csv, prêtes pour un classifieur)

Puis, si data_dir/PREPROCESSED existe, comparaison des 3 versions
brut / HABS / nous sur la tâche artefact (et vidéo si disponible).

Résultats dans out_dir/nettoyage/ et out_dir/nettoyage/comparaison_habs/.
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "starting_notebooks"))
from bdf_loader import load_bdf  # noqa: E402

PARTICIPANTS_MAX = 5

# ─── Réglages du nettoyage ────────────────────────────────────────────────
FS_FINAL = 250
FILTRE_ICA = (1.0, 100.0)
FILTRE_FINAL = (1.0, 45.0)
SECTEUR = [50, 75, 100]
N_COMPOSANTES = 30
SEUILS_ICLABEL = {
    "eye blink": 0.75, "muscle artifact": 0.75, "heart beat": 0.75,
    "line noise": 0.75, "channel noise": 0.75,
}
MUSCLE_Z = 4.0
MUSCLE_POLLUE = 0.20
DUREE_VIDEO = 10.0
BANDES = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
CONSIGNES = {"repos": ("10000", "10001"), "clignements": ("10006", "10007"),
             "yeux_gauche_droite": ("10008", "10009"), "yeux_haut_bas": ("10010", "10011"),
             "tete_gauche_droite": ("10012", "10013"), "tete_haut_bas": ("10014", "10015"),
             "machoire": ("10016", "10017"), "avaler": ("10018", "10019")}

# ─── Réglages de la comparaison avec HABS ─────────────────────────────────
FS = FS_FINAL
YEUX = ["Fp1", "Fp2", "AF7", "AF8", "F9", "F10"]
SANS = ["T9", "T10"]
VERSIONS = ["brut", "HABS", "nous"]
COULEURS = {"brut": "#9e9e9e", "HABS": "#e07a1f", "nous": "#1f5fbf"}


# ═══════════════════════════════════════════════════════════════════════════
#  Nettoyage classique (nettoyage_classique.py)
# ═══════════════════════════════════════════════════════════════════════════

def premiers_marqueurs(raw):
    debut = {}
    for a in raw.annotations:
        debut.setdefault(str(a["description"]), float(a["onset"]))
    return debut


def videos(bdf, raw):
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
    x = raw.copy().filter(1, 40).get_data() * 1e6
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
    total = 0.0
    for a in annot:
        if a["description"] != "BAD_muscle":
            continue
        d0, d1 = a["onset"], a["onset"] + a["duration"]
        total += max(0.0, min(d1, t1) - max(d0, t0))
    return total / (t1 - t0)


def puissances(epochs):
    psd = epochs.compute_psd(method="welch", fmin=1, fmax=45, n_fft=int(2 * FS_FINAL))
    p, f = psd.get_data(return_freqs=True)
    cols = {}
    for nom, (lo, hi) in BANDES.items():
        m = np.log10(p[:, :, (f >= lo) & (f < hi)].mean(axis=2) * 1e12)
        for j, ch in enumerate(epochs.ch_names):
            cols[f"{ch}_{nom}"] = m[:, j]
    return pd.DataFrame(cols)


def nettoyer(bdf, dossier):
    raw0, _, _ = load_bdf(bdf)
    debut = premiers_marqueurs(raw0)
    eeg = [c for c, t in zip(raw0.ch_names, raw0.get_channel_types()) if t == "eeg"]
    raw = raw0.copy().pick(eeg).load_data()
    montage(raw)
    infos = {"electrodes": len(eeg), "duree_min": round(raw.times[-1] / 60, 1)}

    annot_muscle, score_muscle = mne.preprocessing.annotate_muscle_zscore(
        raw, ch_type="eeg", threshold=MUSCLE_Z, min_length_good=0.2, filter_freq=(105, 120))
    infos["muscle_pct_du_temps"] = round(100 * sum(annot_muscle.duration) / raw.times[-1], 1)

    raw.notch_filter(SECTEUR)
    raw.filter(*FILTRE_ICA)
    raw.resample(FS_FINAL)
    brut = raw.copy()

    mauvaises, z = mauvaises_electrodes(raw)
    raw.info["bads"] = mauvaises
    if mauvaises:
        raw.interpolate_bads(reset_bads=True)
    infos["mauvaises_electrodes"] = " ".join(mauvaises)
    infos["nb_mauvaises"] = len(mauvaises)

    raw.set_eeg_reference("average")
    brut.set_eeg_reference("average")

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

    brut.filter(*FILTRE_FINAL)
    nettoye.filter(*FILTRE_FINAL)
    for r in (brut, nettoye):
        r.set_annotations(annot_muscle + raw0.annotations)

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


def nettoyage_classique(dossiers, sortie: Path, tache="les-deux", jour="day-1"):
    """Ancien main() de nettoyage_classique.py : nettoie la ou les tâches de chaque participant."""
    taches = ["artefact", "emotion-video"] if tache == "les-deux" else [tache]
    matplotlib.use("Agg")
    sortie.mkdir(exist_ok=True)

    fichiers = []
    for d in map(Path, dossiers):
        for t in taches:
            fichiers += sorted(d.glob(f"*_{jour}_task-{t}_multimodal.bdf"))
            fichiers += sorted(d.glob(f"P*/*_{jour}_task-{t}_multimodal.bdf"))
    fichiers = list(dict.fromkeys(f.resolve() for f in fichiers))
    if not fichiers:
        sys.exit("Aucun fichier trouvé : vérifie le dossier et le jour.")

    resume_path = sortie / "resume_nettoyage.csv"
    resume = pd.read_csv(resume_path).to_dict("records") if resume_path.exists() else []
    for bdf in fichiers:
        participant, jour_ = bdf.name.split("_")[:2]
        tache_ = bdf.name.split("_task-")[1].replace("_multimodal.bdf", "")
        nom = f"{participant}_{jour_}_{tache_}"
        dossier = sortie / nom
        dossier.mkdir(exist_ok=True)
        print(f"\n{nom} : nettoyage…", flush=True)
        raw0, debut, brut, nettoye, annot_muscle, infos = nettoyer(bdf, dossier)
        ligne = {"participant": participant, "jour": jour_, "tache": tache_, **infos}
        print(f"   mauvaises électrodes : {infos['mauvaises_electrodes'] or 'aucune'}")
        print(f"   ICA : {infos['ica_retirees_total']} sources retirées "
              f"(yeux {infos['ica_retirees_eye_blink']}, muscles {infos['ica_retirees_muscle_artifact']}, "
              f"cœur {infos['ica_retirees_heart_beat']}, secteur {infos['ica_retirees_line_noise']}, "
              f"bruit {infos['ica_retirees_channel_noise']})")
        print(f"   muscles : {infos['muscle_pct_du_temps']} % du temps")

        if tache_ == "artefact":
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

        resume = [r for r in resume if not (r["participant"] == participant and r["jour"] == jour_ and r["tache"] == tache_)]
        resume.append(ligne)
        pd.DataFrame(resume).to_csv(resume_path, index=False)

    print(f"\nTerminé. Résultats dans {sortie}")


# ═══════════════════════════════════════════════════════════════════════════
#  Comparaison brut / HABS / nous (comparer_habs.py)
# ═══════════════════════════════════════════════════════════════════════════

def eeg_seulement(raw):
    eeg = [c for c, t in zip(raw.ch_names, raw.get_channel_types()) if t == "eeg" and c not in SANS]
    return raw.copy().pick(eeg).load_data()


def version_brut(bdf):
    raw0, _, _ = load_bdf(bdf)
    r = eeg_seulement(raw0)
    r.notch_filter([50]).filter(0.5, 48).set_eeg_reference("average").resample(FS)
    return r, premiers_marqueurs(raw0)


def version_habs(bdf_pre):
    raw0, _, _ = load_bdf(bdf_pre)
    r = eeg_seulement(raw0)
    r.resample(FS)
    return r, premiers_marqueurs(raw0)


def version_nous(bdf, dossier):
    raw0, debut, _, nettoye, _, infos = nettoyer(bdf, dossier)
    nettoye.pick([c for c in nettoye.ch_names if c not in SANS])
    return nettoye, debut, infos


def puissance(raw, canaux, t0, t1, bas, haut):
    canaux = [c for c in canaux if c in raw.ch_names]
    x = raw.get_data(picks=canaux, tmin=t0, tmax=t1)
    psd, f = mne.time_frequency.psd_array_welch(x, FS, fmin=bas, fmax=haut, n_fft=FS, verbose=False)
    return float(psd.mean())


def puissance_par_canal(raw, t0, t1, bas, haut):
    x = raw.get_data(tmin=t0, tmax=t1)
    psd, f = mne.time_frequency.psd_array_welch(x, FS, fmin=bas, fmax=haut, n_fft=FS, verbose=False)
    return pd.Series(psd.mean(axis=1), index=raw.ch_names)


def fenetre(debut, consigne):
    c0, c1 = CONSIGNES[consigne]
    if consigne == "repos":
        return debut[c0] + 20, debut[c0] + 50
    return debut[c0], debut[c1]


def comparer_habs(dossiers, sortie: Path, jour="day-1"):
    """Ancien main() de comparer_habs.py : compare brut / HABS / nous pour chaque participant."""
    matplotlib.use("Agg")
    sortie.mkdir(parents=True, exist_ok=True)

    fichiers = []
    for d in map(Path, dossiers):
        fichiers += sorted(d.glob(f"*_{jour}_task-artefact_multimodal.bdf"))
        fichiers += sorted(d.glob(f"P*/*_{jour}_task-artefact_multimodal.bdf"))
    fichiers = list(dict.fromkeys(f.resolve() for f in fichiers))
    resume = []
    for bdf in fichiers:
        participant, jour_ = bdf.name.split("_")[:2]
        pre = Path(str(bdf).replace("CURATED", "PREPROCESSED"))
        if not pre.exists():
            print(f"{participant} : PREPROCESSED introuvable ({pre.name}), ignoré")
            continue
        print(f"\n{participant} {jour_} : 3 versions de la tâche artefact…", flush=True)
        dossier = sortie / f"{participant}_{jour_}"
        dossier.mkdir(exist_ok=True)
        V, D = {}, {}
        V["brut"], D["brut"] = version_brut(bdf)
        V["HABS"], D["HABS"] = version_habs(pre)
        V["nous"], D["nous"], infos = version_nous(bdf, dossier)
        if "10016" not in D["brut"]:
            print("   pas de bloc mâchoire, ignoré")
            continue

        r0, r1 = fenetre(D["brut"], "repos")
        m0, m1 = fenetre(D["brut"], "machoire")
        rapport = puissance_par_canal(V["brut"], m0, m1, 30, 40) / puissance_par_canal(V["brut"], r0, r1, 30, 40)
        muscles = list(rapport.sort_values(ascending=False).index[:6])

        lignes = []
        for v in VERSIONS:
            rep = fenetre(D[v], "repos")
            ref_yeux = puissance(V[v], YEUX, *rep, 1, 4)
            ref_mus = puissance(V[v], muscles, *rep, 30, 40)
            for consigne, mesure in [("clignements", "yeux"), ("yeux_gauche_droite", "yeux"),
                                     ("machoire", "muscles"), ("avaler", "muscles")]:
                if CONSIGNES[consigne][0] not in D[v]:
                    continue
                t0, t1 = fenetre(D[v], consigne)
                val = (puissance(V[v], YEUX, t0, t1, 1, 4) / ref_yeux if mesure == "yeux"
                       else puissance(V[v], muscles, t0, t1, 30, 40) / ref_mus)
                lignes.append({"version": v, "consigne": consigne, "mesure": mesure, "rapport": round(val, 2)})
        T = pd.DataFrame(lignes)
        T.to_csv(dossier / "artefact_rapports.csv", index=False)
        tab = T.pivot(index="consigne", columns="version", values="rapport")[VERSIONS]
        print(f"   électrodes « muscles » : {', '.join(muscles)}")
        print("   rapport consigne / repos (1 = l'artefact a disparu) :")
        print(tab.to_string().replace("\n", "\n      "))

        ligne = {"participant": participant, "jour": jour_, "electrodes_muscles": " ".join(muscles),
                 "ica_nous_yeux": infos.get("ica_retirees_eye_blink"),
                 "ica_nous_muscles": infos.get("ica_retirees_muscle_artifact")}
        for (consigne, v), val in tab.stack().items():
            ligne[f"{consigne}_{v}"] = val

        fig, ax = plt.subplots(figsize=(10, 4.5))
        consignes = [c for c in ["clignements", "yeux_gauche_droite", "machoire", "avaler"] if c in tab.index]
        x = np.arange(len(consignes))
        for k, v in enumerate(VERSIONS):
            ax.bar(x + (k - 1) * 0.27, tab.loc[consignes, v], 0.27, label=v, color=COULEURS[v])
        ax.axhline(1, color="black", lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(["clignements\n(yeux)", "yeux gauche-droite\n(yeux)", "mâchoire\n(muscles)", "avaler\n(muscles)"][:len(consignes)])
        ax.set_ylabel("consigne / repos (échelle log)\n1 = l'artefact a disparu")
        ax.set_title(f"{participant} : ce que chaque nettoyage enlève")
        ax.legend()
        fig.tight_layout()
        fig.savefig(dossier / "artefact_comparaison.png", dpi=120)
        plt.close(fig)

        canaux = [c for c in ["Fp1", "F7", "F8", muscles[0], muscles[1], "C3", "Pz", "O1"] if c in V["brut"].ch_names]
        canaux = list(dict.fromkeys(canaux))
        fig, ax = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)
        for a, v in zip(ax, VERSIONS):
            t0 = fenetre(D[v], "machoire")[0] - 1
            x_, t = V[v].get_data(picks=canaux, tmin=t0, tmax=t0 + 7, return_times=True)
            for k, c in enumerate(canaux):
                a.plot(t, x_[k] * 1e6 - 100 * k, lw=.6, color=COULEURS[v] if v != "brut" else "black")
            a.set(title=v, xlabel="temps (s)", yticks=[-100 * k for k in range(len(canaux))], yticklabels=canaux)
        fig.suptitle(f"{participant} — consigne « mâchoire » dans les 3 versions (100 µV entre deux électrodes)")
        fig.tight_layout()
        fig.savefig(dossier / "machoire_3_versions.png", dpi=110)
        plt.close(fig)

        vid = Path(str(bdf).replace("task-artefact", "task-emotion-video"))
        vid_pre = Path(str(vid).replace("CURATED", "PREPROCESSED"))
        if vid.exists() and vid_pre.exists():
            print("   tâche vidéo : 3 versions…", flush=True)
            W = {"brut": version_brut(vid)[0], "HABS": version_habs(vid_pre)[0],
                 "nous": version_nous(vid, dossier)[0]}
            raw0, _, _ = load_bdf(vid)
            vids = videos(vid, raw0)
            debut_pre = premiers_marqueurs(load_bdf(vid_pre)[0])
            debut_cur = premiers_marqueurs(raw0)
            commun = next((m for m in debut_cur if m in debut_pre), None)
            decal = (debut_pre[commun] - debut_cur[commun]) if commun else 0.0
            g = {v: [] for v in VERSIONS}
            for t in vids.debut_s:
                for v in VERSIONS:
                    tt = t + (decal if v == "HABS" else 0.0)
                    g[v].append(np.log(puissance(W[v], muscles, tt, tt + DUREE_VIDEO, 30, 40)))
            G = pd.DataFrame(g)
            G.insert(0, "emotion", vids.emotion_label.values)
            G.to_csv(dossier / "videos_gamma_3_versions.csv", index=False)
            for v in ["HABS", "nous"]:
                ligne[f"videos_corr_brut_{v}"] = round(spearmanr(G.brut, G[v])[0], 2)
                ligne[f"videos_baisse_gamma_{v}_pct"] = round(100 * (1 - np.exp(np.median(G[v] - G.brut))), 1)
            print(f"   vidéos : corrélation du gamma « muscles » avec le brut : HABS {ligne['videos_corr_brut_HABS']}, "
                  f"nous {ligne['videos_corr_brut_nous']} (proche de 1 = les muscles sont restés)")
            fig, ax = plt.subplots(figsize=(6, 5))
            for v in ["HABS", "nous"]:
                ax.scatter(G.brut, G[v], label=f"{v} (r = {ligne[f'videos_corr_brut_{v}']})", color=COULEURS[v], alpha=.7)
            lim = [min(G.min(numeric_only=True)), max(G.max(numeric_only=True))]
            ax.plot(lim, lim, "k--", lw=1, label="rien enlevé")
            ax.set(xlabel="gamma 30-40 Hz, brut (log)", ylabel="gamma 30-40 Hz, nettoyé (log)",
                   title=f"{participant} : les muscles pendant les vidéos")
            ax.legend()
            fig.tight_layout()
            fig.savefig(dossier / "videos_gamma.png", dpi=120)
            plt.close(fig)

        resume.append(ligne)
        pd.DataFrame(resume).to_csv(sortie / "resume_comparaison.csv", index=False)

    if resume:
        R = pd.DataFrame(resume)
        print("\n=== Résumé (médiane sur les participants, rapport consigne / repos) ===")
        cols = [c for c in R.columns if any(c.startswith(k) for k in ["clignements_", "yeux_gauche", "machoire_", "avaler_"])]
        print(R[cols].median().round(2).to_string())
        print(f"\nRésultats dans {sortie}")


# ═══════════════════════════════════════════════════════════════════════════
#  Point d'entrée du hackathon (process_nour.py)
# ═══════════════════════════════════════════════════════════════════════════

def participants_complets(data_dir: Path, jour: str = "day-1"):
    complets = []
    for dossier in sorted((data_dir / "CURATED").glob("P*")):
        p = dossier.name
        if (dossier / f"{p}_{jour}_task-artefact_multimodal.bdf").exists():
            complets.append(dossier)
    avec_video = [d for d in complets if (d / f"{d.name}_{jour}_task-emotion-video_multimodal.bdf").exists()]
    return avec_video or complets


def process(data_dir: Path, out_dir: Path) -> None:
    """Read recordings from data_dir, write your results into out_dir.

    data_dir is the dataset root (data_dir/CURATED/P001/..., and
    data_dir/PREPROCESSED/... for the HABS comparison). Works on sample/ too.
    """
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dossiers = participants_complets(data_dir)[:PARTICIPANTS_MAX]
    print(f"{len(dossiers)} participant(s) : {', '.join(d.name for d in dossiers)}")
    if not dossiers:
        print("Aucun participant avec la tâche artefact du jour 1.")
        return

    sortie = out_dir / "nettoyage"
    nettoyage_classique(dossiers, sortie, tache="les-deux")

    if (data_dir / "PREPROCESSED").is_dir():
        comparer_habs(dossiers, sortie / "comparaison_habs")
    else:
        print("Pas de dossier PREPROCESSED : comparaison avec HABS ignorée.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage : python process.py <dossier_donnees> <dossier_sortie>")
    process(Path(sys.argv[1]), Path(sys.argv[2]))
