"""Gestes fabriqués par calcul. Ils servent à vérifier le code, pas la qualité
de la reconnaissance : seul un vrai enregistrement peut la mesurer."""

import numpy as np

from signes.donnees import RIEN, Exemple
from signes.points import DUREE, EPAULE_D, EPAULE_G, MAIN_D, NB_POINTS, NEZ

MOTS = ["cercle", "salut", RIEN]
MAIN = np.random.default_rng(1).normal(0, 0.04, (21, 3))
MAIN[0] = 0


def geste(mot, hasard, duree=DUREE, cadence=25, centre=(0.6, 0.5), taille=1.0):
    temps = np.arange(0, duree, 1 / cadence)
    points = np.full((len(temps), NB_POINTS, 3), np.nan)
    points[:, NEZ] = 0, -0.25, 0
    points[:, EPAULE_G], points[:, EPAULE_D] = (0.15, 0, 0), (-0.15, 0, 0)
    phase = 2 * np.pi * temps / DUREE + hasard.normal(0, 0.2)
    if mot == "cercle":
        chemin = np.column_stack([-0.1 + 0.1 * np.cos(phase), 0.1 + 0.1 * np.sin(phase)])
    elif mot == "salut":
        chemin = np.column_stack([-0.15 + 0.08 * np.sin(3 * phase), np.full_like(temps, -0.2)])
    else:
        chemin = np.column_stack([np.full_like(temps, -0.15), np.full_like(temps, 0.45)])
    points[:, MAIN_D] = MAIN
    points[:, MAIN_D, :2] += chemin[:, None]
    points += hasard.normal(0, 0.003, points.shape)
    points *= taille
    points[..., :2] += centre
    return points.astype(np.float32), temps


def jeu(seances=3, par_mot=8):
    hasard = np.random.default_rng(0)
    return [Exemple(mot, f"s{s}", *geste(mot, hasard, taille=0.8 + 0.2 * s))
            for s in range(seances) for mot in MOTS for _ in range(par_mot)]
