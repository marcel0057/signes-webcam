"""Lecture vidéo et affichage."""

import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .points import EPAULE_D, EPAULE_G, MAIN_D, MAIN_G, NEZ

VERT, ORANGE, ROUGE, BLANC = (60, 200, 90), (255, 165, 40), (235, 60, 60), (255, 255, 255)

LIAISONS = mp.solutions.hands.HAND_CONNECTIONS


def ouvrir_source(source: str) -> cv2.VideoCapture:
    """`source` est un numéro de caméra ("0") ou le chemin d'une vidéo."""
    if source.isdigit():
        pilote = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        flux = cv2.VideoCapture(int(source), pilote)
    else:
        flux = cv2.VideoCapture(source)
    if not flux.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la source vidéo « {source} ».")
    return flux


def images(source: str):
    """Produit (image, instant en secondes)."""
    flux = ouvrir_source(source)
    webcam = source.isdigit()
    cadence = flux.get(cv2.CAP_PROP_FPS) or 30
    debut, numero = time.perf_counter(), 0
    try:
        while True:
            lue, image = flux.read()
            if not lue:
                return
            instant = time.perf_counter() - debut if webcam else numero / cadence
            numero += 1
            yield image, instant
    finally:
        flux.release()


@lru_cache
def police(taille: int):
    # DejaVu est livrée avec matplotlib : les accents marchent sur tous les systèmes,
    # alors que cv2.putText ne sait pas les dessiner.
    fichier = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"
    return ImageFont.truetype(str(fichier), taille)


def ecrire(image: np.ndarray, textes: list[tuple]) -> np.ndarray:
    """Écrit des (texte, x, y, couleur RVB, taille) sur fond sombre."""
    toile = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    crayon = ImageDraw.Draw(toile)
    for texte, x, y, couleur, taille in textes:
        x0, y0, x1, y1 = crayon.textbbox((x, y), texte, font=police(taille))
        crayon.rectangle([x0 - 5, y0 - 4, x1 + 5, y1 + 4], fill=(20, 20, 20))
        crayon.text((x, y), texte, fill=couleur, font=police(taille))
    return cv2.cvtColor(np.asarray(toile), cv2.COLOR_RGB2BGR)


def dessiner_points(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Trace les points, puis retourne l'image en miroir : c'est plus naturel."""
    sortie = image.copy()
    pixels = points[:, :2] * image.shape[0]
    for tranche in (MAIN_G, MAIN_D):
        main = pixels[tranche]
        if np.isnan(main).any():
            continue
        for a, b in LIAISONS:
            debut, fin = main[[a, b]].astype(int).tolist()
            cv2.line(sortie, debut, fin, VERT[::-1], 2)
    for i in (NEZ, EPAULE_G, EPAULE_D):
        if not np.isnan(pixels[i]).any():
            cv2.circle(sortie, pixels[i].astype(int).tolist(), 5, ORANGE[::-1], -1)
    return cv2.flip(sortie, 1)
