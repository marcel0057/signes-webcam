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
