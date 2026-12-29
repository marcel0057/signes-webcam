"""Démo webcam. E : effacer la phrase.  Q ou Échap : quitter."""

import argparse
from pathlib import Path

import cv2

from signes.direct import Reconnaissance
from signes.donnees import RIEN
from signes.ecran import BLANC, VERT, dessiner_points, ecrire, images
from signes.modele import FICHIER, ouvrir
from signes.points import Extracteur


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--source", default="0", help="numéro de caméra ou fichier vidéo")
    options.add_argument("--modele", type=Path, default=FICHIER)
    options.add_argument("--seuil", type=float, default=0.80, help="confiance minimale")
    options.add_argument("--sans-fenetre", action="store_true")
    args = options.parse_args()
    if not args.modele.exists():
        raise SystemExit("Pas encore de modèle : lance enregistrer.py puis entrainer.py.")

    reconnaissance = Reconnaissance(*ouvrir(args.modele), seuil=args.seuil)
    extracteur, phrase = Extracteur(), []
    for image, instant in images(args.source):
        points = extracteur.extraire(image)
        if mot := reconnaissance.ajouter(points, instant):
            phrase.append(mot)
            print(f"{instant:6.1f} s  {mot}")
        if args.sans_fenetre:
            continue
        candidats = [(p, m) for m, p in reconnaissance.probas.items() if m != RIEN]
        meilleurs = sorted(candidats, reverse=True)
        textes = [(f"{m} {p:.0%}", 10, 10 + 32 * i, VERT if p >= args.seuil else BLANC, 18)
                  for i, (p, m) in enumerate(meilleurs[:3])]
        textes.append((" ".join(phrase[-6:]) or "...", 10, image.shape[0] - 50, BLANC, 28))
        cv2.imshow("Langue des signes", ecrire(dessiner_points(image, points), textes))
        touche = cv2.waitKey(1) & 0xFF
        if touche in (27, ord("q")):
            break
        if touche == ord("e"):
            phrase.clear()
    if not args.sans_fenetre:
        cv2.destroyAllWindows()
    print("Phrase :", " ".join(phrase) or "(vide)")


if __name__ == "__main__":
    main()
