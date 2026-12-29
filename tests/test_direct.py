import numpy as np
from gestes import MOTS, geste

from signes.direct import Reconnaissance
from signes.points import NB_POINTS


def test_un_mot_tenu_n_est_ecrit_qu_une_fois(monkeypatch):
    # Le modèle est remplacé par une réponse fixe : seule la décision est testée.
    monkeypatch.setattr("signes.direct.probabilites", lambda *_: np.array([[0.9, 0.05, 0.05]]))
    direct = Reconnaissance(None, MOTS)
    points, _ = geste("cercle", np.random.default_rng(0), duree=5)
    trouves = [mot for i, p in enumerate(points) if (mot := direct.ajouter(p, i / 25))]
    assert trouves == ["cercle"]


def test_mains_absentes_ne_donnent_rien(reseau):
    direct = Reconnaissance(reseau, MOTS)
    vide = np.full((NB_POINTS, 3), np.nan, np.float32)
    assert not any(direct.ajouter(vide, i / 25) for i in range(150))
