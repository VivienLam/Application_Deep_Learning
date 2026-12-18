# Projet Usine 4.0 – Application au deep learning (ING3 IA, CY Tech)

**Membre :** Vivien LAMBERT 

Inspection des tôles d'acier (type et position des défauts, défauts rares) et surveillance des pompes
(détection d'anomalies sur les capteurs). Le sujet est dans `projet/SUJET.md`, le rapport dans `projet/rapport.pdf`.

## Installation

1. Installer uv (une fois par ordinateur), puis fermer et rouvrir le terminal :

   ```bash
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   # macOS et Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Cloner le dépôt et créer l'environnement (uv installe aussi la bonne version de Python) :

   ```bash
   git clone https://github.com/VivienLam/Application_Deep_Learning
   cd Application_Deep_Learning
   uv sync
   ```

## Données

- **NEU-DET** (tôles, briques 1, 2 et 4) : à télécharger à la main. Rechercher « NEU-DET » sur Kaggle, prendre
  une version qui contient les images **et** les annotations `.xml`, et tout décompresser dans `donnees/NEU/`.
- **SKAB** (pompes, brique 3) : téléchargé automatiquement au premier lancement.

## Relancer tout le projet

Depuis la racine du dépôt :

```bash
uv run python projet/pipeline.py
```

Durée mesurée : **1,9 min** sur un portable sans GPU (CPU Intel Core Ultra 7 255HX). Les modèles longs à
entraîner sont sauvegardés dans `projet/poids/` et sont rechargés au lieu d'être réentraînés. Pour refaire un
entraînement, il suffit de supprimer le fichier de poids correspondant (l'entraînement YOLO prend alors
environ 15 min sur CPU).

## Organisation

| Fichier | Rôle |
|---|---|
| `projet/pipeline.py` | lance les 4 briques dans l'ordre et enregistre leurs sorties |
| `projet/classification.py` | brique 1 : type de défaut des tôles (HOG + SVM contre EfficientNet-B0) |
| `projet/localisation.py` | brique 2 : position des défauts (écart au fond local contre YOLOv8n) |
| `projet/defauts_rares.py` | brique 4 : un type de défaut réduit à 15 images, et ce qu'on regagne |
| `projet/pompes.py` | brique 3 : anomalies des pompes SKAB (ACP et Isolation Forest contre autoencodeur) |
| `projet/poids/` | poids des modèles retenus |
| `projet/resultats/` | sortie texte de chaque brique (tous les chiffres du rapport) |
| `vivien_lambert/` | mes TD (`.py` complétés et `.html` avec les résultats dans `__marimo__/`) |

Les figures sont enregistrées dans `sorties/` (non versionné, recréé par le pipeline).
Le dossier `outils/` et la configuration (`pyproject.toml`, `uv.lock`) viennent du dépôt du cours.

## Usage des outils d'IA

J'ai essayé de faire les tp le plus possible sans IA, elle ne m'aidait que quand j'étais bloqué. Pour les briques du projet c'était assez rapide comme une grosse partie reprend le TD, mais je me suis aidé de l'IA pour convertir les notebook en py et déboguer. Le README est en partie rédigé par IA