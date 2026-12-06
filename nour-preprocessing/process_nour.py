import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))

PARTICIPANTS_MAX = 5


def participants_complets(data_dir: Path, jour: str = "day-1"):
    complets = []
    for dossier in sorted((data_dir / "CURATED").glob("P*")):
        p = dossier.name
        if (dossier / f"{p}_{jour}_task-artefact_multimodal.bdf").exists():
            complets.append(dossier)
    avec_video = [d for d in complets if (d / f"{d.name}_{jour}_task-emotion-video_multimodal.bdf").exists()]
    return avec_video or complets


def process(data_dir: Path, out_dir: Path) -> None:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    import nettoyage_classique as nc
    import comparer_habs as ch

    dossiers = participants_complets(data_dir)[:PARTICIPANTS_MAX]
    print(f"{len(dossiers)} participant(s) : {', '.join(d.name for d in dossiers)}")
    if not dossiers:
        print("Aucun participant avec la tâche artefact du jour 1.")
        return

    nc.SORTIE = out_dir / "nettoyage"
    sys.argv = ["nettoyage_classique", *map(str, dossiers), "--tache", "les-deux"]
    nc.main()

    if (data_dir / "PREPROCESSED").is_dir():
        ch.SORTIE = nc.SORTIE / "comparaison_habs"
        sys.argv = ["comparer_habs", *map(str, dossiers)]
        ch.main()
    else:
        print("Pas de dossier PREPROCESSED : comparaison avec HABS ignorée.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage : python nour-preprocessing/process_nour.py <dossier_donnees> <dossier_sortie>")
    process(Path(sys.argv[1]), Path(sys.argv[2]))
