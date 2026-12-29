"""Des images aux caractéristiques : extraction et normalisation des points."""

import cv2
import mediapipe as mp
import numpy as np

# Chaque image devient 45 points (x, y, z) : nez, épaules, puis les deux mains.
# Une main absente de l'image vaut NaN.
NEZ, EPAULE_G, EPAULE_D = 0, 1, 2
MAIN_G, MAIN_D = slice(3, 24), slice(24, 45)
NB_POINTS = 45

DUREE = 2.0  # secondes observées pour reconnaître un signe
PAS = 30  # nombre d'instants gardés dans cette durée
NB_CARACTERISTIQUES = 138


class Extracteur:
    """MediaPipe Holistic : corps et mains en un seul passage."""

    def __init__(self):
        self.modele = mp.solutions.holistic.Holistic(
            model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def extraire(self, image: np.ndarray) -> np.ndarray:
        resultat = self.modele.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        # x est exprimé en hauteurs d'image, sinon la main s'élargirait
        # selon le format de la webcam (4/3 ou 16/9).
        rapport = image.shape[1] / image.shape[0]
        points = np.full((NB_POINTS, 3), np.nan, np.float32)
        if resultat.pose_landmarks:
            corps = resultat.pose_landmarks.landmark
            for place, numero in ((NEZ, 0), (EPAULE_G, 11), (EPAULE_D, 12)):
                p = corps[numero]
                points[place] = p.x * rapport, p.y, p.z * rapport
        for tranche, main in ((MAIN_G, resultat.left_hand_landmarks),
                              (MAIN_D, resultat.right_hand_landmarks)):
            if main:
                points[tranche] = [(p.x * rapport, p.y, p.z * rapport) for p in main.landmark]
        return points


def main_visible(points: np.ndarray) -> np.ndarray:
    """Pour une suite (T, 45, 3), indique les instants où une main est vue."""
    return ~np.isnan(points[:, [MAIN_G.start, MAIN_D.start], 0]).all(axis=1)


def reechantillonner(points: np.ndarray, temps: np.ndarray, debut: float,
                     duree: float = DUREE) -> np.ndarray:
    """Garde PAS instants réguliers, quelle que soit la cadence de la webcam."""
    voulus = debut + np.linspace(0, duree, PAS)
    droite = np.clip(np.searchsorted(temps, voulus), 1, len(temps) - 1)
    plus_proche = droite - (voulus - temps[droite - 1] < temps[droite] - voulus)
    return points[plus_proche]


def caracteristiques(points: np.ndarray) -> np.ndarray:
    """(PAS, 45, 3) -> (PAS, 138), indépendant de la place et de la distance.

    Le repère est celui des épaules : origine entre les deux, unité égale à
    leur écartement. Pour chaque main, on sépare sa forme (relative au poignet)
    et sa position devant le corps.
    """
    with np.errstate(invalid="ignore"):
        epaules = points[:, [EPAULE_G, EPAULE_D], :2]
        connus = ~np.isnan(epaules).any(axis=(1, 2))
        if not connus.any():
            return np.zeros((len(points), NB_CARACTERISTIQUES), np.float32)
        epaules = np.median(epaules[connus], axis=0)
    centre = epaules.mean(axis=0)
    unite = max(np.linalg.norm(epaules[0] - epaules[1]), 1e-3)

    colonnes = [(points[:, NEZ, :2] - centre) / unite]
    for tranche in (MAIN_G, MAIN_D):
        main = points[:, tranche]
        poignet = main[:, :1]
        forme = main - poignet
        taille = np.linalg.norm(forme, axis=2).max(axis=1)[:, None, None]
        forme = (forme / np.maximum(taille, 1e-6)).reshape(len(points), -1)
        position = (poignet[:, 0, :2] - centre) / unite
        vitesse = np.diff(position, axis=0, prepend=position[:1]) * 5
        vue = (~np.isnan(poignet[:, 0, :1])).astype(np.float32)
        colonnes += [forme, position, vitesse, vue]
    return np.nan_to_num(np.concatenate(colonnes, axis=1)).astype(np.float32)


def miroir(points: np.ndarray) -> np.ndarray:
    """Le même signe fait par un gaucher : x inversé, gauche et droite échangées."""
    inverse = points.copy()
    inverse[..., 0] *= -1
    inverse[:, MAIN_G], inverse[:, MAIN_D] = inverse[:, MAIN_D].copy(), inverse[:, MAIN_G].copy()
    inverse[:, [EPAULE_G, EPAULE_D]] = inverse[:, [EPAULE_D, EPAULE_G]]
    return inverse
