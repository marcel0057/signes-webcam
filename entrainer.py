"""Évalue le modèle séance par séance, puis l'entraîne sur toutes les données."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from signes.donnees import DOSSIER, RIEN, charger, preparer
from signes.modele import FICHIER, entrainer, predire, sauver


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--donnees", type=Path, default=DOSSIER)
    options.add_argument("--modele", type=Path, default=FICHIER)
    options.add_argument("--resultats", type=Path, default=Path("resultats"))
    options.add_argument("--passages", type=int, default=80)
    args = options.parse_args()

    exemples = charger(args.donnees)
    comptes = Counter(e.mot for e in exemples)
    if len(comptes) < 2:
        raise SystemExit("Il faut au moins deux mots. Lance d'abord enregistrer.py.")
    if RIEN not in comptes:
        raise SystemExit(f"Il manque la classe « {RIEN} » : sans elle, tout geste serait un mot.")
    mots = sorted(set(comptes) - {RIEN}) + [RIEN]
    seances = np.array([e.seance for e in exemples])
    print(f"{len(exemples)} exemples, {len(set(seances))} séances :",
          ", ".join(f"{m} {comptes[m]}" for m in mots))

    if len(set(seances)) < 2:
        print("Une seule séance : impossible de mesurer un score honnête.\n"
              "Enregistre-en une autre, un autre jour ou avec une autre personne.")
    else:
        evaluer(exemples, mots, seances, args)

    print("Entraînement final sur toutes les données...")
    sauver(entrainer(exemples, mots, args.passages), mots, args.modele)
    print("Modèle enregistré :", args.modele)


def evaluer(exemples, mots, seances, args):
    """Chaque séance est prédite par un modèle qui ne l'a jamais vue."""
    vrais = np.array([mots.index(e.mot) for e in exemples])
    plats = np.stack([preparer(e).ravel() for e in exemples])
    gru, base = np.empty_like(vrais), np.empty_like(vrais)
    for appris, test in LeaveOneGroupOut().split(plats, vrais, seances):
        reseau = entrainer([exemples[i] for i in appris], mots, args.passages)
        gru[test] = predire(reseau, [exemples[i] for i in test])
        simple = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
        base[test] = simple.fit(plats[appris], vrais[appris]).predict(plats[test])
        print(f"  séance {seances[test[0]]} : {accuracy_score(vrais[test], gru[test]):.0%}")

    numeros = range(len(mots))
    print(classification_report(vrais, gru, labels=numeros, target_names=mots, zero_division=0))
    scores = {
        nom: {"exactitude": round(accuracy_score(vrais, p), 3),
              "f1_macro": round(f1_score(vrais, p, average="macro"), 3)}
        for nom, p in (("gru", gru), ("regression_logistique", base))
    }
    print("Comparaison :", json.dumps(scores, ensure_ascii=False))
    args.resultats.mkdir(parents=True, exist_ok=True)
    (args.resultats / "scores.json").write_text(json.dumps(
        {"exemples": len(exemples), "seances": len(set(seances)), **scores},
        ensure_ascii=False, indent=2), encoding="utf-8")
    ConfusionMatrixDisplay.from_predictions(vrais, gru, labels=numeros, display_labels=mots,
                                            cmap="Blues", xticks_rotation=45)
    plt.xlabel("Mot prédit")
    plt.ylabel("Mot signé")
    plt.tight_layout()
    plt.savefig(args.resultats / "matrice_confusion.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
