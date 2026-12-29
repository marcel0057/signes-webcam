import numpy as np
from gestes import geste

from signes.donnees import Exemple, charger, enregistrer, nom_de_dossier, preparer


def test_ecrire_puis_lire(tmp_path):
    exemple = Exemple("s'il te plaît", "s1", *geste("salut", np.random.default_rng(0)))
    enregistrer(exemple, 1, tmp_path)
    relu, = charger(tmp_path)
    assert relu.mot == exemple.mot and nom_de_dossier(relu.mot) == "s_il_te_plait"
    assert np.allclose(preparer(relu), preparer(exemple))
