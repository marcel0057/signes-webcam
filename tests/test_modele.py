import numpy as np
from gestes import MOTS, geste

from signes.donnees import Exemple
from signes.modele import ouvrir, predire, sauver


def test_apprentissage_et_sauvegarde(reseau, tmp_path):
    hasard = np.random.default_rng(99)
    nouveaux = [Exemple(m, "autre", *geste(m, hasard, taille=1.3)) for m in MOTS for _ in range(10)]
    vrais = np.array([MOTS.index(e.mot) for e in nouveaux])
    assert (predire(reseau, nouveaux) == vrais).mean() >= 0.9
    sauver(reseau, MOTS, tmp_path / "m.pt")
    relu, mots = ouvrir(tmp_path / "m.pt")
    assert mots == MOTS and (predire(relu, nouveaux) == predire(reseau, nouveaux)).all()
