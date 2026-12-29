"""Extraction des points du corps et des mains."""

import cv2
import mediapipe as mp
import numpy as np

# Chaque image devient 45 points (x, y, z) : nez, épaules, puis les deux mains.
# Une main absente de l'image vaut NaN.
NEZ, EPAULE_G, EPAULE_D = 0, 1, 2
MAIN_G, MAIN_D = slice(3, 24), slice(24, 45)
NB_POINTS = 45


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
