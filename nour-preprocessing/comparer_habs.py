"""Comparer 3 versions de l'EEG : brut, nettoyé par HABS (PREPROCESSED) et nettoyé par nous.

Question : chaque nettoyage enlève-t-il les YEUX ? Et les MUSCLES ?

Les 3 versions (mêmes électrodes partout : T9 et T10 sont retirées, puisqu'elles n'existent pas dans PREPROCESSED) :
  « brut »   : CURATED, coupe-bande 50 Hz + filtre 0,5-48 Hz + référence moyenne (comme HABS, mais sans ICA)
  « HABS »   : PREPROCESSED, le nettoyage des organisateurs (filtre, référence moyenne, ICA + ICLabel)
  « nous »   : notre nettoyage classique (nettoyage_classique.py)

Comment on mesure, sur la tâche artefact (on sait quand il y a un artefact) :
  YEUX    = puissance 1-4 Hz sur les électrodes de devant (Fp1, Fp2, AF7, AF8, F9, F10),
            pendant « clignements » et « yeux gauche-droite », divisée par la même chose au repos ;
  MUSCLES = puissance 30-40 Hz sur les 6 électrodes les plus touchées par la mâchoire (choisies sur le brut),
            pendant « mâchoire » et « avaler », divisée par la même chose au repos.
  Un rapport de 1 = comme au repos : l'artefact a disparu. Plus il est grand, plus il en reste.
  (30-40 Hz : la seule bande commune aux 3 versions, puisque PREPROCESSED est coupé à 48 Hz et le nôtre à 45 Hz.)

Sur la tâche vidéo (si elle est téléchargée en CURATED et PREPROCESSED) :
  pour chaque vidéo, puissance 30-40 Hz sur les électrodes « muscles », dans chaque version.
  Si un nettoyage enlevait les muscles, ses valeurs ne suivraient plus celles du brut :
  une corrélation proche de 1 entre « brut » et une version nettoyée = les muscles sont restés.

Usage (depuis la racine du projet ; le fichier PREPROCESSED doit être téléchargé au même endroit,
avec PREPROCESSED à la place de CURATED) :
    python nour-preprocessing/comparer_habs.py data/CURATED/P002
    python nour-preprocessing/comparer_habs.py data/CURATED          (tous)
Sorties dans resultats_nettoyage/comparaison_habs/
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nettoyage_classique as nc  # noqa: E402  (nos fonctions de nettoyage)

FS = nc.FS_FINAL
YEUX = ["Fp1", "Fp2", "AF7", "AF8", "F9", "F10"]
SANS = ["T9", "T10"]
SORTIE = nc.SORTIE / "comparaison_habs"
VERSIONS = ["brut", "HABS", "nous"]
COULEURS = {"brut": "#9e9e9e", "HABS": "#e07a1f", "nous": "#1f5fbf"}


def eeg_seulement(raw):
    eeg = [c for c, t in zip(raw.ch_names, raw.get_channel_types()) if t == "eeg" and c not in SANS]
    return raw.copy().pick(eeg).load_data()


def version_brut(bdf):
    raw0, _, _ = nc.load_bdf(bdf)
    r = eeg_seulement(raw0)
    r.notch_filter([50]).filter(0.5, 48).set_eeg_reference("average").resample(FS)
    return r, nc.premiers_marqueurs(raw0)


def version_habs(bdf_pre):
    raw0, _, _ = nc.load_bdf(bdf_pre)
    r = eeg_seulement(raw0)
    r.resample(FS)
    return r, nc.premiers_marqueurs(raw0)


def version_nous(bdf, dossier):
    raw0, debut, _, nettoye, _, infos = nc.nettoyer(bdf, dossier)
    nettoye.pick([c for c in nettoye.ch_names if c not in SANS])
    return nettoye, debut, infos


def puissance(raw, canaux, t0, t1, bas, haut):
    """Puissance moyenne entre bas et haut Hz sur les canaux donnés, de t0 à t1 (s)."""
    canaux = [c for c in canaux if c in raw.ch_names]
    x = raw.get_data(picks=canaux, tmin=t0, tmax=t1)
    psd, f = mne.time_frequency.psd_array_welch(x, FS, fmin=bas, fmax=haut, n_fft=FS, verbose=False)
    return float(psd.mean())


def puissance_par_canal(raw, t0, t1, bas, haut):
    x = raw.get_data(tmin=t0, tmax=t1)
    psd, f = mne.time_frequency.psd_array_welch(x, FS, fmin=bas, fmax=haut, n_fft=FS, verbose=False)
    return pd.Series(psd.mean(axis=1), index=raw.ch_names)


def fenetre(debut, consigne):
    c0, c1 = nc.CONSIGNES[consigne]
    if consigne == "repos":
        return debut[c0] + 20, debut[c0] + 50
    return debut[c0], debut[c1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dossiers", nargs="*", default=[str(nc.ROOT / "sample/CURATED/P001")])
    ap.add_argument("--jour", default="day-1")
    args = ap.parse_args()
    matplotlib.use("Agg")
    SORTIE.mkdir(parents=True, exist_ok=True)

    fichiers = []
    for d in map(Path, args.dossiers):
        fichiers += sorted(d.glob(f"*_{args.jour}_task-artefact_multimodal.bdf"))
        fichiers += sorted(d.glob(f"P*/*_{args.jour}_task-artefact_multimodal.bdf"))
    fichiers = list(dict.fromkeys(f.resolve() for f in fichiers))
    resume = []
    for bdf in fichiers:
        participant, jour = bdf.name.split("_")[:2]
        pre = Path(str(bdf).replace("CURATED", "PREPROCESSED"))
        if not pre.exists():
            print(f"{participant} : PREPROCESSED introuvable ({pre.name}), ignoré")
            continue
        print(f"\n{participant} {jour} : 3 versions de la tâche artefact…", flush=True)
        dossier = SORTIE / f"{participant}_{jour}"
        dossier.mkdir(exist_ok=True)
        V, D = {}, {}
        V["brut"], D["brut"] = version_brut(bdf)
        V["HABS"], D["HABS"] = version_habs(pre)
        V["nous"], D["nous"], infos = version_nous(bdf, dossier)
        if "10016" not in D["brut"]:
            print("   pas de bloc mâchoire, ignoré")
            continue

        # Électrodes « muscles » : les 6 plus touchées par la mâchoire, choisies une fois sur le brut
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
                if nc.CONSIGNES[consigne][0] not in D[v]:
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

        ligne = {"participant": participant, "jour": jour, "electrodes_muscles": " ".join(muscles),
                 "ica_nous_yeux": infos.get("ica_retirees_eye_blink"),
                 "ica_nous_muscles": infos.get("ica_retirees_muscle_artifact")}
        for (consigne, v), val in tab.stack().items():
            ligne[f"{consigne}_{v}"] = val

        # Figure : barres par consigne et par version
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

        # Figure : la consigne « mâchoire » dans les 3 versions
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

        # Vidéos (si les deux versions sont téléchargées)
        vid = Path(str(bdf).replace("task-artefact", "task-emotion-video"))
        vid_pre = Path(str(vid).replace("CURATED", "PREPROCESSED"))
        if vid.exists() and vid_pre.exists():
            print("   tâche vidéo : 3 versions…", flush=True)
            W = {"brut": version_brut(vid)[0], "HABS": version_habs(vid_pre)[0],
                 "nous": version_nous(vid, dossier)[0]}
            raw0, _, _ = nc.load_bdf(vid)
            vids = nc.videos(vid, raw0)
            debut_pre = nc.premiers_marqueurs(nc.load_bdf(vid_pre)[0])
            debut_cur = nc.premiers_marqueurs(raw0)
            # PREPROCESSED est recoupé : on recale ses temps sur un marqueur commun
            commun = next((m for m in debut_cur if m in debut_pre), None)
            decal = (debut_pre[commun] - debut_cur[commun]) if commun else 0.0
            g = {v: [] for v in VERSIONS}
            for t in vids.debut_s:
                for v in VERSIONS:
                    tt = t + (decal if v == "HABS" else 0.0)
                    g[v].append(np.log(puissance(W[v], muscles, tt, tt + nc.DUREE_VIDEO, 30, 40)))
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
        pd.DataFrame(resume).to_csv(SORTIE / "resume_comparaison.csv", index=False)

    if resume:
        R = pd.DataFrame(resume)
        print("\n=== Résumé (médiane sur les participants, rapport consigne / repos) ===")
        cols = [c for c in R.columns if any(c.startswith(k) for k in ["clignements_", "yeux_gauche", "machoire_", "avaler_"])]
        print(R[cols].median().round(2).to_string())
        print(f"\nRésultats dans {SORTIE}")


if __name__ == "__main__":
    main()
