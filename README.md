# 🎬 CinePulse-Miner

**CinePulse-Miner** est un projet de Data Mining et un simulateur interactif de Box-Office destiné aux films en phase de **pré-production**. À partir du jeu de données **TMDB 5000 Movies**, l'application estime les recettes mondiales potentielles, évalue la probabilité de rentabilité commerciale (**ROI > 2×**) et identifie les **règles d'association multi-genres** correspondantes à l'aide de l'algorithme **Apriori**.

---

## 📋 Table des matières

- [Description du projet](#-description-du-projet)
- [Aperçu du simulateur](#aperçu-du-simulateur)
- [Architecture du dépôt](#-architecture-du-dépôt)
- [Pipeline Data Mining & Performances](#-pipeline-data-mining--performances)
- [Prérequis & Dépendances](#-prérequis--dépendances)
- [Installation](#-installation)
- [Commandes & Utilisation](#-commandes--utilisation)
- [Démo (Exemple de simulation)](#-démo-exemple-de-simulation)
- [Notes techniques](#-notes-techniques)

---

## 🎯 Description du projet

L'originalité de **CinePulse-Miner** repose sur une contrainte stricte de **pré-production (0 % de fuite de données post-sortie)** : seules les caractéristiques connues avant la sortie en salle sont utilisées pour l'entraînement et l'inférence :

- **Budget de production** (`budget`, transformé via `log1p(budget)`)
- **Indice de Hype / Attente du public** (`popularity`)
- **Durée prévue du film** (`runtime`, en minutes)
- **Genres cinématographiques** (`genres`, extraits depuis le JSON brut et encodés en multi-hot via `MultiLabelBinarizer`)

À partir de ces variables, le projet combine :
1. **Régression Linéaire** (`LinearRegression`) pour prédire les recettes mondiales en échelle logarithmique (`log1p(revenue)`), reconverties en dollars via `expm1`.
2. **Régression Logistique** (`LogisticRegression`) pour classifier la rentabilité commerciale (`is_profitable = 1` si `revenue > 2 × budget`, sinon `0`).
3. **Extraction de règles d'association (Apriori)** sur les profils discrétisés (`Budget`, `Popularity`, multi-genres) afin d'expliquer quelles combinaisons mènent historiquement à un succès (`Profitable_Yes`) ou à un échec (`Profitable_No`).

---

## Aperçu du simulateur

### Paramètres de simulation

![Formulaire du simulateur avec le budget de production, la durée prévue, l’indice d’attente du public et les genres du film](images/image1.png)

### Résultats de simulation

![Résultats affichant les recettes mondiales estimées, le verdict de rentabilité et les règles d’association Apriori](images/image2.png)

---

## 📁 Architecture du dépôt

```text
mini-projet/
├── app.py                                   # Application web Streamlit (simulateur interactif)
├── requrements.txt                          # Dépendances Python de l'application (voir note)
├── data/
│   └── tmdb_5000_movies.csv                 # Jeu de données brut TMDB (4 803 films, 20 colonnes)
├── models/
│   ├── modele_lineaire.pkl                  # Modèle de régression linéaire entraîné
│   ├── modele_logistique.pkl                # Modèle de régression logistique entraîné
│   ├── scaler.pkl                           # StandardScaler ajusté sur les features d'entraînement
│   ├── mlb.pkl                              # MultiLabelBinarizer (20 classes de genres)
│   ├── apriori_data.pkl                     # 59 règles Apriori + bornes de discrétisation (budget/popularité)
│   └── apriori_rules.pkl                    # Export intermédiaire des règles Apriori
└── notebook/
    └── CinePulse_Miner_Project_v3.ipynb     # Notebook complet : EDA, nettoyage, ACP, modèles & export
```

---

## 📊 Pipeline Data Mining & Performances

Le notebook [`notebook/CinePulse_Miner_Project_v3.ipynb`](notebook/CinePulse_Miner_Project_v3.ipynb) détaille l'ensemble de la démarche :

1. **Chargement & Audit** : `4 803` films bruts (`1 037` films avec budget nul et `1 427` avec recettes nulles).
2. **Nettoyage & Preuve visuelle (échelle logarithmique)** : suppression des valeurs aberrantes (`budget < 10 000 $` ou `revenue < 10 000 $`) et des lignes incomplètes (`runtime`, `vote_average`), conservant **`3 205` films valides**.
3. **Feature Engineering** : parsing JSON multi-genres, `log1p(budget)`, `log1p(revenue)`, variable cible `is_profitable`, et encodage multi-hot (`23` variables explicatives au total).
4. **Analyse en Composantes Principales (ACP)** : projection 2D après standardisation (`21,99 %` de variance expliquée cumulée sur PC1 + PC2).
5. **Évaluation Train/Test (80 % / 20 %, `2 564` train / `641` test, `random_state=42`)** :
   - **Régression Linéaire** : `RMSE (échelle log) = 1.2914` | `R² = 0.5116`
   - **Régression Logistique** : `Accuracy = 73,17 %` (`F1-score = 0,70` pour la classe `0` et `0,75` pour la classe `1`)
6. **Règles d'association Apriori** (`min_support = 0.05`, `confidence >= 0.5`) : **`59` règles** ciblant `Profitable_Yes` ou `Profitable_No`.

---

## 📦 Prérequis & Dépendances

- **Python** : version `3.10+` recommandée (testé avec **Python `3.13.3`**).
- **Dépendances de l'application (`requrements.txt`)** :
  - `streamlit==1.67.0`
  - `pandas==3.1.1`
  - `numpy==2.5.5`
  - `scikit-learn==1.9.1`
  - `joblib==1.6.0`
  - `scipy==1.18.1`
  - `altair==6.3.0` (et dépendances transitives listées dans [`requrements.txt`](requrements.txt))
- **Dépendances supplémentaires pour ré-exécuter le notebook** (non incluses dans `requrements.txt`) :
  - `matplotlib`, `seaborn`, `mlxtend`, `jupyter`

---

## 🛠️ Installation

### 1. Cloner ou ouvrir le dossier du projet

```bash
cd "mini-projet"
```

### 2. Créer et activer un environnement virtuel

> Si un environnement `.venv` est déjà présent dans le répertoire, passez directement à son activation.

**Sous Windows (PowerShell) :**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Sous Windows (CMD) :**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**Sous macOS / Linux :**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requrements.txt
```

*(Optionnel — uniquement si vous souhaitez exécuter le notebook d'entraînement)* :

```bash
pip install matplotlib seaborn mlxtend jupyter
```

---

## 🚀 Commandes & Utilisation

### Lancer l'application Streamlit

Exécutez la commande **depuis la racine du projet** (où se trouve [`app.py`](app.py)) afin que les chemins relatifs vers `models/*.pkl` soient correctement résolus :

```bash
streamlit run app.py
```

Ou directement via l'interpréteur de l'environnement virtuel sous Windows :

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

L'interface s'ouvre dans le navigateur à l'adresse locale affichée dans le terminal (par défaut `http://localhost:8501`).

### Paramètres disponibles dans le simulateur

| Paramètre | Plage / Options | Valeur par défaut |
| :--- | :--- | :--- |
| **Budget de production ($)** | `10 000 $` à `400 000 000 $` (pas de `1 000 000 $`) | `45 000 000 $` |
| **Durée prévue (minutes)** | `60` à `240` min | `120` min |
| **Indice de Hype / Attente du public** | `1.0` à `150.0` | `50.0` |
| **Genres du film** | Sélection multiple parmi 19 genres TMDB (`Action`, `Adventure`, `Animation`, `Comedy`, `Crime`, `Documentary`, `Drama`, `Family`, `Fantasy`, `Foreign`, `History`, `Horror`, `Music`, `Mystery`, `Romance`, `Science Fiction`, `Thriller`, `War`, `Western`) | `Action`, `Adventure` |

Cliquez sur **« 🚀 Lancer la simulation »** pour afficher :
- les **recettes mondiales estimées** ;
- le **verdict de rentabilité** (`SUCCÈS COMMERCIAL` ou `RISQUE D'ÉCHEC`) et sa probabilité ;
- le **profil discrétisé** du projet et le **tableau des règles Apriori** applicables, triées par `Lift` décroissant.

### Exécuter / explorer le notebook

```bash
jupyter notebook notebook/CinePulse_Miner_Project_v3.ipynb
```

---

## 🖥️ Démo (Exemple de simulation)

En lançant l'application [`app.py`](app.py) avec les valeurs par défaut :
- **Budget** : `45 000 000 $`
- **Durée** : `120` min
- **Indice de Hype** : `50.0`
- **Genres** : `Action`, `Adventure`

Le simulateur produit les résultats suivants :

- **💰 Recettes Mondiales Estimées** : `124,759,592 $`
- **📊 Verdict Rentabilité (ROI > 2x)** : `SUCCÈS COMMERCIAL` (`86.1% de probabilité`)
- **Profil discrétisé** : `Budget_High_Budget` | `Popularity_High_Pop` | Genres : `Action, Adventure`

**Extrait des règles d'association correspondantes (triées par Lift) :**

| Condition (Antécédents) | Résultat (Conséquents) | Confiance | Lift |
| :--- | :--- | :---: | :---: |
| `Adventure, Popularity_High_Pop` | `Budget_High_Budget, Profitable_Yes` | 58.8% | 3.20 |
| `Action, Popularity_High_Pop` | `Budget_High_Budget, Profitable_Yes` | 54.4% | 2.96 |
| `Popularity_High_Pop` | `Profitable_Yes` | 78.7% | 1.40 |
| `Adventure, Popularity_High_Pop` | `Profitable_Yes` | 75.4% | 1.34 |
| `Budget_High_Budget, Popularity_High_Pop` | `Profitable_Yes` | 74.7% | 1.33 |

> **Seuils de discrétisation appris (terciles du jeu nettoyé)** :
> - **Budget** : `Low_Budget` (`≤ 15 M$`), `Medium_Budget` (`15 M$ – 40,6 M$`), `High_Budget` (`> 40,6 M$`)
> - **Popularité** : `Low_Pop` (`≤ 13,94`), `Medium_Pop` (`13,94 – 30,47`), `High_Pop` (`> 30,47`)

---
