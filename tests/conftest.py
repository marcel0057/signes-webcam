import pytest
from gestes import MOTS, jeu

from signes.modele import entrainer


@pytest.fixture(scope="session")
def reseau():
    return entrainer(jeu(), MOTS, passages=40)
