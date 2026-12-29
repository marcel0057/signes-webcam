"""Enregistre des exemples à la webcam. Aucune image n'est gardée, juste des points.

Un mot s'affiche, un décompte part, et tu signes pendant deux secondes.
Espace : pause.  R : refaire le précédent.  Q : arrêter (tout est déjà sauvé).
"""

import argparse
import random
from datetime import datetime

import cv2
import numpy as np

from signes.donnees import DOSSIER, RIEN, Exemple, enregistrer, lire_mots, nom_de_dossier
from signes.ecran import BLANC, ORANGE, ROUGE, dessiner_points, ecrire, images
from signes.points import DUREE, Extracteur, main_visible

PREPARATION = 1.5


def main():
    options = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--personne", required=True, help="qui signe, par exemple : marcel")
    options.add_argument("--nombre", type=int, default=10, help="exemples par mot (défaut : 10)")
    options.add_argument("--mots", nargs="*", help="seulement ces mots")
    options.add_argument("--source", default="0")
    args = options.parse_args()

    connus = lire_mots()
    mots = args.mots or connus
    if inconnus := set(mots) - set(connus):
        raise SystemExit(f"Absent de mots.txt : {', '.join(sorted(inconnus))}")

    # L'ordre est mélangé pour que la fatigue ou la lumière ne collent pas à un mot.
    file = [mot for mot in mots for _ in range(args.nombre)]
    random.shuffle(file)
    seance = f"{nom_de_dossier(args.personne)}-{datetime.now():%Y%m%d-%H%M%S}"
    extracteur = Extracteur()
    print("Chargement...")

    fait, total, dernier, message = 0, len(file), None, ""
    pause, depart, suite, temps = True, 0.0, [], []
    for image, instant in images(args.source):
        points = extracteur.extraire(image)
        vue = dessiner_points(image, points)
        mot = file[0]
        consigne = "Bouge librement" if mot == RIEN else f"Signe : {mot}"
        ecoule = instant - depart

        if pause:
            textes = [("Espace pour commencer", 10, 10, ORANGE, 24)]
        elif ecoule < PREPARATION:
            textes = [(f"{consigne}   dans {PREPARATION - ecoule:.1f} s", 10, 10, BLANC, 26)]
        elif ecoule < PREPARATION + DUREE or len(suite) < 2:
            suite.append(points)
            temps.append(instant)
            textes = [(consigne, 10, 10, ROUGE, 30)]
        else:
            tableau = np.stack(suite)
            if mot != RIEN and main_visible(tableau).mean() < 0.4:
                message = "Mains mal visibles, on recommence"
            else:
                fait += 1
                exemple = Exemple(mot, seance, tableau, np.array(temps) - temps[0])
                dernier = (mot, enregistrer(exemple, fait, DOSSIER))
                file.pop(0)
                message = ""
            suite, temps, depart = [], [], instant
            if not file:
                break
            textes = []

        textes += [(f"{fait}/{total}  {message}", 10, image.shape[0] - 35, BLANC, 18)]
        cv2.imshow("Enregistrement", ecrire(vue, textes))
        touche = cv2.waitKey(1) & 0xFF
        if touche in (27, ord("q")):
            break
        if touche == ord(" ") or (touche == ord("r") and dernier):
            if touche == ord("r"):
                mot, fichier = dernier
                fichier.unlink()
                file.insert(0, mot)
                fait, dernier, pause = fait - 1, None, False
            else:
                pause = not pause
            suite, temps, depart = [], [], instant
    cv2.destroyAllWindows()
    print(f"{fait} exemples enregistrés dans {DOSSIER}/ (séance {seance})")


if __name__ == "__main__":
    main()
