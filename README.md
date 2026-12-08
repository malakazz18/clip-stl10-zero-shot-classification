# CLIP × STL-10 — Classification zero-shot et évaluation de robustesse

Projet universitaire de **Vision-Language Models (VLM)** — 3LIG, parcours Business Intelligence, 2026–2027.

Ce projet étudie la capacité de CLIP à reconnaître des objets à partir de descriptions textuelles, sans réentraînement sur le dataset STL-10.

## Objectifs

- Comprendre l'architecture de CLIP et son apprentissage contrastif.
- Extraire des embeddings visuels et textuels dans un espace commun.
- Calculer la similarité cosinus, la perte contrastive et les scores Softmax.
- Comparer différentes formulations de prompts en classification zero-shot.
- Évaluer la robustesse du modèle face au flou et au bruit.

## Dataset et modèle

| Caractéristique | Valeur |
|---|---|
| Dataset | STL-10 |
| Jeu de test officiel | 8 000 images |
| Échantillon évalué | 300 images (30 par classe) |
| Nombre de classes | 10 |
| Résolution initiale | 96 × 96, RGB |
| Modèle | `openai/clip-vit-base-patch32` |
| Résolution après prétraitement | 224 × 224 |
| Dimension des embeddings | 512 |
| Graine aléatoire | 42 |

Les classes sont : airplane, bird, car, cat, deer, dog, horse, monkey, ship et truck.

## Méthodologie

1. Charger et explorer un échantillon équilibré du jeu de test STL-10.
2. Charger CLIP préentraîné et définir trois formulations de prompts : nom seul, photo générique et description contextualisée.
3. Extraire et normaliser les embeddings image-texte.
4. Calculer les logits à partir de la similarité cosinus et de la température apprise par CLIP (environ 0,01).
5. Implémenter la perte contrastive symétrique et visualiser la matrice de similarité de 10 paires réelles.
6. Évaluer la classification zero-shot avec les métriques Top-1 et Top-5.
7. Tester la robustesse face au flou gaussien (rayon 2) et au bruit gaussien (écart-type 20).
8. Analyser les erreurs de classification et l'effet des prompts.

Les poids de CLIP sont conservés : **aucun fine-tuning ni nouvel entraînement n'est réalisé.**

## Résultats expérimentaux

| Évaluation | Condition | Accuracy Top-1 | Accuracy Top-5 |
|---|---|---:|---:|
| Zero-shot | Nom de classe seul | 96,67 % | 100 % |
| Zero-shot | Photo générique | 97,67 % | 100 % |
| Zero-shot | Prompt contextualisé | **98,33 %** | **100 %** |
| Robustesse | Image originale | 97,67 % | 100 % |
| Robustesse | Flou gaussien | 79,00 % | 98,33 % |
| Robustesse | Bruit gaussien | 93,67 % | 100 % |

Le meilleur prompt permet de reconnaître correctement **295 images sur 300**. À prompt générique constant, le flou entraîne une baisse de 18,67 points de précision Top-1 et le bruit une baisse de 4 points.

### Perte contrastive

| Expérience | Perte |
|---|---:|
| 32 paires aléatoires, température = 1 | 3,4627 |
| Valeur de référence : ln(32) | 3,4657 |
| 10 paires réelles, température apprise | 0,0457 |

Le premier test valide numériquement l'implémentation de la perte. Le second illustre l'alignement des représentations visuelles et textuelles avec le modèle préentraîné. Il ne s'agit pas de résultats obtenus après un entraînement sur STL-10.

## Technologies

Python · PyTorch · Hugging Face Transformers · NumPy · Pandas · Pillow · Matplotlib · scikit-learn · Jupyter Notebook

## Exécution

Ouvrir [CLIP_STL10_Final.ipynb](CLIP_STL10_Final.ipynb) dans Google Colab ou Jupyter Notebook, puis exécuter les cellules dans l'ordre.

La première cellule installe les dépendances manquantes. Le dataset et les poids de CLIP sont téléchargés automatiquement au premier lancement : une connexion Internet est nécessaire. Un GPU est facultatif.

Pour une installation locale avec le fichier `requirements.txt` :

```bash
pip install -r requirements.txt
pip install jupyter
jupyter notebook
```

Les tableaux CSV et les figures produits sont enregistrés dans le dossier `stl10_outputs/`.

## Limites et perspectives

Les résultats portent sur un échantillon équilibré de 300 images et ne garantissent pas les mêmes performances sur l'intégralité du dataset ou sur d'autres domaines. Le linear probe et la recherche image-texte sont étudiés théoriquement, mais ne font pas partie des expériences réalisées.

## Références

- [Article original de CLIP — Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a.html)
- [Modèle CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
- [Dataset STL-10 — Stanford](https://cs.stanford.edu/~acoates/stl10/)
- [Miroir STL-10 utilisé dans le notebook](https://huggingface.co/datasets/tanganke/stl10)
