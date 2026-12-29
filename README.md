# Reconnaissance de signes à la webcam

Ce programme reconnaît quelques mots signés devant une webcam et les affiche les uns après les autres. On choisit les mots, on enregistre ses propres exemples, et le modèle s'entraîne sur le processeur, sans carte graphique.

## Installation

Il faut Python 3.11 ou 3.12 (MediaPipe 0.10.21 n'existe pas pour les versions suivantes). Sous Windows, place le projet dans un dossier dont le chemin ne contient pas d'accent.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

1. Écris les mots voulus dans `mots.txt`, un par ligne. La classe « rien » est ajoutée toute seule.
2. Enregistre au moins deux séances, à des moments différents et si possible avec plusieurs personnes :

   ```powershell
   python enregistrer.py --personne marcel --nombre 10
   ```

   Un mot s'affiche, un décompte part, puis on signe pendant deux secondes. Pour « rien », bouge normalement : gratte-toi la tête, croise les bras, repose les mains.
3. Entraîne et évalue avec `python entrainer.py`.
4. Lance la démo avec `python demo.py`.

Les langues des signes changent d'un pays à l'autre. Avant d'enregistrer, il faut en choisir une, partir d'une source fiable et faire vérifier les gestes par une personne qui la pratique.

## Fonctionnement

MediaPipe Holistic repère le nez, les épaules et 21 points par main. Le programme ne garde que ces points, jamais les images.

Les points sont ensuite exprimés dans le repère des épaules. Un signe donne donc à peu près les mêmes valeurs qu'on soit près ou loin de la caméra, à gauche ou à droite. Pour chaque main, on sépare la forme (les doigts par rapport au poignet), la position devant le corps et la vitesse. Chaque geste devient une suite de 30 instants et 138 valeurs.

Un petit réseau récurrent (GRU bidirectionnel) classe cette suite. Comme on a peu d'exemples, chacun est modifié à chaque passage : vitesse, décalage, inclinaison, et effet miroir pour les gauchers.

La démo regarde une fenêtre glissante de deux secondes. Pendant les transitions entre deux gestes, la première version inventait des mots. L'entraînement comprend donc aussi des fenêtres à cheval sur deux gestes, étiquetées « rien » tant qu'aucun des deux n'occupe les trois quarts du temps. Un mot doit en plus sortir trois fois de suite avec 80 % de confiance pour être affiché.

```
signes/
  points.py    extraction et normalisation des points
  donnees.py   enregistrements et variantes
  modele.py    réseau et entraînement
  direct.py    décision en continu
```

## Évaluation

Chaque séance est prédite par un modèle qui ne l'a jamais vue. Avec un tirage au hasard, des gestes presque identiques, faits à quelques secondes d'écart, se retrouveraient des deux côtés et le score serait trop beau.

`entrainer.py` compare aussi le réseau à une régression logistique. Si elle fait aussi bien, c'est elle qu'il faut garder. Les scores et la matrice de confusion vont dans `resultats/`.

Les tests (`pip install pytest`, puis `python -m pytest`) utilisent des gestes fabriqués par calcul. Ils vérifient le code et ne disent rien de la qualité sur de vrais signes.

## Limites

- Le programme reconnaît quelques mots isolés. Il ne traduit pas une langue des signes, qui a sa grammaire et utilise aussi le visage et le regard.
- Un modèle entraîné sur une seule personne marche surtout avec elle.
- Une main qui en cache une autre est souvent mal repérée.

## Crédits

[MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache 2.0) pour les points du corps et des mains. Le modèle de classification est entraîné ici, avec PyTorch.
