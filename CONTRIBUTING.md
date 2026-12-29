# Comment je travaille sur ce dépôt

Je suis seul sur ce projet, mais je garde la méthode apprise en cours de versioning avec `gestion-notes` : une issue, une branche, une pull request. Ça m'oblige à découper le travail et à relire chaque changement avant de le fusionner.

## Branches

| Branche | Rôle | Part de | Fusionnée dans |
|---|---|---|---|
| `main` | versions publiées | - | - |
| `develop` | travail en cours | `main` | - |
| `feature/<n°>-<sujet>` | une issue | `develop` | `develop` |
| `fix/<n°>-<sujet>` | un bug | `develop` | `develop` |
| `release/<x.y.z>` | préparation d'une version | `develop` | `main`, puis `develop` |

Le numéro est celui de l'issue. Les fusions se font avec « Create a merge commit », pour garder la trace de chaque branche.

## Commits

Format [Conventional Commits](https://www.conventionalcommits.org/fr/), en français : `type(portée): description`.

Types : `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci`, `chore`.
Portées : `points`, `donnees`, `modele`, `direct`, `demo`, `readme`, `hooks`, `ci`, `release`.

Un commit correspond à une seule modification. Pour un bug, le test qui le reproduit vient avant la correction.

## Mise en route

```bash
git config core.hooksPath .githooks   # vérifie les messages et bloque les fichiers interdits
pip install -r requirements.txt pytest ruff
ruff check .
python -m pytest
```

Les hooks viennent de `gestion-notes`, notre projet de groupe.

## Versions

Numérotation [SemVer](https://semver.org/lang/fr/). Chaque version est un tag `vX.Y.Z` posé sur `main`, qui publie la release automatiquement.
