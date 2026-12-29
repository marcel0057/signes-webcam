import numpy as np
from gestes import geste

from signes.points import (
    MAIN_D,
    MAIN_G,
    NB_CARACTERISTIQUES,
    NB_POINTS,
    PAS,
    caracteristiques,
    miroir,
    reechantillonner,
)


def test_forme_des_caracteristiques():
    points, temps = geste("cercle", np.random.default_rng(0))
    assert caracteristiques(reechantillonner(points, temps, 0)).shape == (PAS, NB_CARACTERISTIQUES)


def test_position_et_distance_sans_effet():
    pres = geste("salut", np.random.default_rng(3), centre=(0.4, 0.6), taille=1.5)[0][:PAS]
    loin = geste("salut", np.random.default_rng(3), centre=(1.1, 0.3), taille=0.6)[0][:PAS]
    assert np.allclose(caracteristiques(pres), caracteristiques(loin), atol=1e-3)


def test_cadence_sans_effet():
    temps10, temps50 = np.arange(0, 2, 0.1), np.arange(0, 2, 0.02)
    for temps in (temps10, temps50):
        points = np.broadcast_to(temps[:, None, None], (len(temps), NB_POINTS, 3))
        voulus = np.linspace(0, 1.9, PAS)
        assert np.abs(reechantillonner(points, temps, 0, 1.9)[:, 0, 0] - voulus).max() <= 0.051


def test_deux_miroirs_s_annulent():
    points, _ = geste("cercle", np.random.default_rng(0))
    double = miroir(miroir(points))
    assert np.allclose(double, points, equal_nan=True)
    inverse = miroir(points)
    assert np.isnan(inverse[:, MAIN_D]).all() and not np.isnan(inverse[:, MAIN_G]).any()


def test_personne_absente():
    vide = np.full((PAS, NB_POINTS, 3), np.nan, np.float32)
    assert not caracteristiques(vide).any()
