"""Lecture et écriture des enregistrements."""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .points import DUREE, caracteristiques, miroir, reechantillonner

DOSSIER = Path("donnees")
RIEN = "rien"  # repos, transitions, gestes quelconques


@dataclass
class Exemple:
    mot: str
    seance: str
    points: np.ndarray  # (T, 45, 3), non normalisés
    temps: np.ndarray  # (T,), en secondes


def lire_mots(fichier: str = "mots.txt") -> list[str]:
    lignes = Path(fichier).read_text(encoding="utf-8").splitlines()
    mots = [ligne.strip() for ligne in lignes if ligne.strip() and not ligne.startswith("#")]
    return [m for m in dict.fromkeys(mots) if m != RIEN] + [RIEN]


def nom_de_dossier(mot: str) -> str:
    """« s'il te plaît » -> « s_il_te_plait »"""
    sans_accent = unicodedata.normalize("NFKD", mot).encode("ascii", "ignore").decode()
    return re.sub(r"\W+", "_", sans_accent).strip("_").lower()


def enregistrer(exemple: Exemple, numero: int, dossier: Path = DOSSIER) -> Path:
    fichier = Path(dossier) / nom_de_dossier(exemple.mot) / f"{exemple.seance}_{numero:03d}.npz"
    fichier.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fichier, mot=exemple.mot, seance=exemple.seance,
                        points=exemple.points, temps=exemple.temps)
    return fichier


def charger(dossier: Path = DOSSIER) -> list[Exemple]:
    exemples = []
    for fichier in sorted(Path(dossier).glob("*/*.npz")):
        with np.load(fichier) as f:
            exemples.append(Exemple(str(f["mot"]), str(f["seance"]), f["points"], f["temps"]))
    return exemples


def preparer(exemple: Exemple) -> np.ndarray:
    return caracteristiques(reechantillonner(exemple.points, exemple.temps, exemple.temps[0]))


def _deformer(points: np.ndarray, hasard: np.random.Generator) -> np.ndarray:
    """Autre main dominante, caméra un peu penchée, mesure moins précise."""
    points = miroir(points) if hasard.random() < 0.5 else points.copy()
    angle = hasard.normal(0, 0.08)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points[..., :2] = points[..., :2] @ rotation.T
    points += hasard.normal(0, 0.003, points.shape)
    return caracteristiques(points)


def varier(exemple: Exemple, hasard: np.random.Generator) -> np.ndarray:
    """Le même geste, à une autre vitesse et un peu décalé dans la fenêtre."""
    duree = DUREE * hasard.uniform(0.8, 1.2)
    debut = exemple.temps[0] + hasard.uniform(-0.3, 0.3)
    return _deformer(reechantillonner(exemple.points, exemple.temps, debut, duree), hasard)
