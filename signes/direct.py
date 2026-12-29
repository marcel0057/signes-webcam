"""Reconnaissance en continu : décide quand un mot a vraiment été signé."""

from collections import deque

import numpy as np

from .donnees import RIEN
from .modele import ReseauSignes, probabilites
from .points import DUREE, caracteristiques, main_visible, reechantillonner


class Reconnaissance:
    """Fenêtre glissante de deux secondes sur les points reçus.

    Un mot est retenu s'il sort plusieurs fois de suite avec assez de confiance.
    Il faut ensuite repasser par « rien » pour pouvoir le signer à nouveau.
    """

    def __init__(self, reseau: ReseauSignes, mots: list[str], seuil=0.80,
                 intervalle=0.15, confirmations=3):
        self.reseau, self.mots = reseau, mots
        self.seuil, self.intervalle, self.confirmations = seuil, intervalle, confirmations
        self.memoire: deque = deque()
        self.prochain = 0.0
        self.candidat, self.suite, self.dernier = RIEN, 0, RIEN
        self.probas = {m: float(m == RIEN) for m in mots}

    def ajouter(self, points: np.ndarray, instant: float) -> str | None:
        """Renvoie un mot au moment où il est reconnu, sinon None."""
        self.memoire.append((instant, points))
        while instant - self.memoire[0][0] > DUREE + 0.2:
            self.memoire.popleft()
        if instant < self.prochain or instant - self.memoire[0][0] < DUREE * 0.95:
            return None
        self.prochain = instant + self.intervalle

        temps = np.array([t for t, _ in self.memoire])
        suite = np.stack([p for _, p in self.memoire])
        if main_visible(suite).mean() < 0.2:
            valeurs = np.array([float(m == RIEN) for m in self.mots])
        else:
            fenetre = reechantillonner(suite, temps, instant - DUREE)
            valeurs = probabilites(self.reseau, caracteristiques(fenetre)[None])[0]
        self.probas = dict(zip(self.mots, valeurs.tolist(), strict=True))

        mot = self.mots[int(valeurs.argmax())]
        if mot != RIEN and valeurs.max() < self.seuil:
            mot = None  # hésitation : ni un mot, ni un vrai repos
        self.suite = self.suite + 1 if mot == self.candidat else 1
        self.candidat = mot
        if mot is None or self.suite < self.confirmations or mot == self.dernier:
            return None
        self.dernier = mot
        return None if mot == RIEN else mot
