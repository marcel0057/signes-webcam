"""Réseau récurrent qui classe une suite de points."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .donnees import Exemple, enchainer, preparer, varier
from .points import NB_CARACTERISTIQUES

FICHIER = Path("modele/signes.pt")


class ReseauSignes(nn.Module):
    def __init__(self, nb_mots: int, taille: int = 64):
        super().__init__()
        self.entree = nn.Sequential(
            nn.Linear(NB_CARACTERISTIQUES, taille), nn.ReLU(), nn.Dropout(0.3))
        self.gru = nn.GRU(taille, taille, batch_first=True, bidirectional=True)
        self.sortie = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * taille, nb_mots))

    def forward(self, x):  # x : (lot, temps, caractéristiques)
        etats, _ = self.gru(self.entree(x))
        return self.sortie(torch.cat([etats.mean(dim=1), etats.amax(dim=1)], dim=1))


def entrainer(exemples: list[Exemple], mots: list[str], passages: int = 80,
              graine: int = 0) -> ReseauSignes:
    torch.manual_seed(graine)
    hasard = np.random.default_rng(graine)
    cibles = torch.tensor([mots.index(e.mot) for e in exemples])
    effectifs = torch.bincount(cibles, minlength=len(mots)).clamp(min=1)
    poids = len(exemples) / (len(mots) * effectifs.float())  # mots peu enregistrés

    reseau = ReseauSignes(len(mots))
    optimiseur = torch.optim.AdamW(reseau.parameters(), lr=2e-3, weight_decay=1e-2)
    rythme = torch.optim.lr_scheduler.CosineAnnealingLR(optimiseur, passages)
    perte = nn.CrossEntropyLoss(weight=poids, label_smoothing=0.05)
    # Un enchaînement se fait entre deux gestes d'une même séance.
    voisins = {}
    for e in exemples:
        voisins.setdefault(e.seance, []).append(e)

    for _ in range(passages):
        reseau.train()
        # De nouvelles variantes à chaque passage : le réseau ne revoit jamais
        # deux fois exactement le même geste.
        x, y = [varier(e, hasard) for e in exemples], cibles.tolist()
        for e in exemples:
            suivant = voisins[e.seance][hasard.integers(len(voisins[e.seance]))]
            fenetre, mot = enchainer(e, suivant, hasard)
            x.append(fenetre)
            y.append(mots.index(mot))
        x, y = torch.from_numpy(np.stack(x)), torch.tensor(y)
        for lot in torch.randperm(len(y)).split(32):
            optimiseur.zero_grad()
            perte(reseau(x[lot]), y[lot]).backward()
            nn.utils.clip_grad_norm_(reseau.parameters(), 1.0)
            optimiseur.step()
        rythme.step()
    return reseau.eval()


@torch.no_grad()
def probabilites(reseau: ReseauSignes, sequences: np.ndarray) -> np.ndarray:
    return torch.softmax(reseau(torch.from_numpy(sequences)), dim=1).numpy()


def predire(reseau: ReseauSignes, exemples: list[Exemple]) -> np.ndarray:
    return probabilites(reseau, np.stack([preparer(e) for e in exemples])).argmax(axis=1)


def sauver(reseau: ReseauSignes, mots: list[str], fichier: Path = FICHIER):
    Path(fichier).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mots": mots, "poids": reseau.state_dict()}, fichier)


def ouvrir(fichier: Path = FICHIER) -> tuple[ReseauSignes, list[str]]:
    contenu = torch.load(fichier, weights_only=True)
    reseau = ReseauSignes(len(contenu["mots"]))
    reseau.load_state_dict(contenu["poids"])
    return reseau.eval(), contenu["mots"]
