# Classification des relations sémantiques en français

> Projet académique réalisé en classe dans le cadre d’un travail de traitement automatique du langage naturel.

## Présentation du projet

Le projet explore la classification des relations sémantiques exprimées dans des groupes nominaux français de la forme **N de N**. À partir de deux mots, le modèle cherche à prédire leur relation, par exemple une propriété, un lieu, une origine ou une relation de possession.

Le dépôt rassemble plusieurs étapes et variantes du travail : préparation de données, essais de modèles, artefacts d’un modèle et une petite application de démonstration.

## Présentation

Le support présenté en classe est disponible ici : [Présentation du projet](presentation/semantic.pptx).

## Organisation du dépôt

```text
.
├── app.py                         # Interface de démonstration Streamlit
├── inference.py                   # Chargement du modèle et prédictions
├── stransformers.py               # Expérimentation Sentence Transformers
├── jdm_vf.py                      # Expérimentation fondée sur JeuxDeMots
├── data_cleaning_collecting.ipynb # Préparation et fusion des données
├── dataset_global.csv             # Jeu de données consolidé
├── data/                          # Exemples classés par relation
├── artifacts_relation_model/     # Classifieur, encodeur et template d’inférence
├── presentation/
│   └── semantic.pptx              # Support de présentation
├── SEMANTIC_PROJECT/              # Première version et expérimentations
└── SEMANTIC_PROJECT_VF/           # Variante du pipeline JeuxDeMots
```

La version située à la racine contient l’application Streamlit et ses artefacts. Les deux dossiers `SEMANTIC_PROJECT` et `SEMANTIC_PROJECT_VF` conservent les autres versions, leurs notebooks et leurs expérimentations. Les caches, checkpoints et environnements de développement ne sont pas nécessaires à la démonstration.

## Lancer l’application

Le classifieur et son encodeur se trouvent dans `artifacts_relation_model/`. Les poids du modèle de langue (environ 1,3 Gio) ne sont pas inclus dans le dépôt Git : à la première utilisation, l’application les télécharge depuis Hugging Face. Une connexion Internet est donc nécessaire au premier lancement. Pour démarrer la démonstration depuis la racine du dépôt :

```bash
python -m venv .venv
```

Activez l’environnement virtuel selon votre système :

```bash
# Linux / macOS
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Installez les dépendances et démarrez Streamlit :

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit affiche l’adresse locale à ouvrir dans le navigateur, généralement `http://localhost:8501`.

## Données et entraînement

Le notebook `data_cleaning_collecting.ipynb` décrit la préparation des exemples présents dans `data/` et la production du jeu consolidé. Les scripts `stransformers.py` et `jdm_vf.py` correspondent à des pistes d’entraînement explorées pendant le projet. La variante JeuxDeMots interroge une API externe; son utilisation peut donc nécessiter un accès Internet.

Ce dépôt présente un travail académique exploratoire. Les modèles et résultats sont destinés à illustrer les essais du projet et ne constituent pas une validation d’un système prêt pour un usage professionnel.

Les informations de licence et les références aux ressources externes sont regroupées dans [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
