# Guide détaillé pour débutants  
## Projet AutoML – Consommation énergétique

Ce document explique **tout** le projet comme si vous n’aviez jamais touché à Docker, MLflow ou H2O.  
Chaque section répond à trois questions :
1. **Quel problème ça résout ?**
2. **Comment le code fonctionne (logique) ?**
3. **Pourquoi on a choisi cette solution ?**

---

# PARTIE 1 – Le problème métier et les données

## 1.1 Le problème résolu

Une entreprise de thermostats intelligents collecte chaque heure :
- la consommation d’énergie totale des clients connectés
- les températures (consigne, intérieure, extérieure)
- la météo
- le nombre de clients et de thermostats actifs
- le jour, l’heure, le week-end, les jours fériés
- des indicateurs d’événements de pointe

**Question métier** :  
« Pour une heure donnée, avec toutes ces informations, **combien d’énergie (kWh) va-t-on consommer ?** »

C’est un problème de **régression** (on prédit un nombre continu) et non de classification (0 ou 1).

## 1.2 Les colonnes importantes

| Colonne | Signification | Type |
|---------|---------------|------|
| `energie_totale_consommee` | **Cible** – énergie consommée (kWh) | float |
| `poste` | Station (A, B ou C) | catégorie |
| `clients_connectes` | Nombre de clients actifs | int |
| `tstats_intelligents_connectes` | Nombre de thermostats connectés | int |
| `temperature_*` | Températures | float |
| `irradiance_solaire_moyenne` | Ensoleillement | float |
| `heure_sin` / `heure_cos` | Encodage cyclique de l’heure | float |
| `mois_sin` / `mois_cos` | Encodage cyclique du mois | float |
| `indicateur_weekend` | 1 si week-end | 0/1 |
| `indicateur_evenement` | 1 si événement de pointe | 0/1 |

**Pourquoi des sin/cos ?**  
L’heure 23 et l’heure 0 sont proches. Si on met juste le numéro 23 et 0, le modèle croit qu’elles sont très différentes.  
`sin` et `cos` placent les heures sur un cercle → le modèle comprend la cyclicité.

---

# PARTIE 2 – Les technologies et pourquoi on les utilise

## 2.1 H2O AutoML – « le robot qui teste des dizaines de modèles »

**Problème résolu** :  
Un data scientist mettrait des jours à tester Random Forest, XGBoost, réseaux de neurones, etc., et à régler les hyperparamètres.

**Solution H2O AutoML** :
- Il essaie automatiquement plusieurs algorithmes (GBM, XGBoost, Deep Learning, Stacked Ensembles…)
- Il évalue chaque modèle avec une validation croisée
- Il choisit le meilleur selon la métrique **RMSE** (Root Mean Squared Error)
- Il produit un **leaderboard** (classement des modèles)

**Logique dans `train.py`** :
```python
aml = H2OAutoML(
    max_models=10,           # on limite pour les labs
    max_runtime_secs=300,    # budget temps
    sort_metric="RMSE",      # critère de choix
    seed=42                  # reproductibilité
)
aml.train(x=predictors, y="energie_totale_consommee", training_frame=main_frame)
leader = aml.leader   # le meilleur modèle
```

Le modèle gagnant est ensuite sauvegardé dans MLflow.

## 2.2 MLflow – « le classeur intelligent des expériences »

**Problème résolu** :
- « Quel modèle ai-je entraîné la semaine dernière ? »
- « Quelles étaient les métriques ? »
- « Comment recharger exactement le même modèle en production ? »

**Ce que fait MLflow** :
- Enregistre chaque run (paramètres + métriques + modèle)
- Offre un **Model Registry** avec des alias (`@champion`)
- Le backend charge toujours `models:/energy-consumption-automl@champion`  
  → on peut changer de version sans toucher au code de l’API.

## 2.3 FastAPI – « le serveur qui répond aux demandes de prédiction »

**Problème résolu** :  
Le modèle est entraîné, mais comment un autre programme (ou une interface web) peut-il lui envoyer des données et recevoir une prédiction ?

**Solution** : une API HTTP.
- `POST /predict` reçoit un fichier CSV
- Le serveur charge le modèle une seule fois au démarrage
- Il aligne les types de colonnes (très important !)
- Il renvoie une liste de nombres (les prédictions)

**Pourquoi aligner les types ?**  
H2O est strict. Si une colonne était `int` à l’entraînement et devient `float` à l’inférence, ça plante.  
La fonction `match_col_types` dans `data_processing.py` force les mêmes types.

## 2.4 Streamlit – « l’interface web en 100 lignes de Python »

**Problème résolu** :  
Personne n’a envie d’envoyer des `curl` pour tester le modèle.

**Streamlit** permet de créer une vraie page web :
- zone d’upload de fichier
- bouton « Lancer la prédiction »
- graphiques (histogramme, nuage de points, résidus)
- métriques (MAE, RMSE, R²) quand on a les vraies valeurs

## 2.5 Docker Compose – « le chef d’orchestre »

**Problème résolu** :
- « Sur mon PC ça marche, sur le tien non »
- « Dans quel ordre démarrer les services ? »
- « Comment s’assurer que MLflow est prêt avant d’entraîner ? »

Docker Compose :
- construit 2 images (backend + frontend)
- lance 4 conteneurs avec un ordre strict grâce aux `depends_on` + healthchecks
- isole tout (même version de Python, de Java, de bibliothèques)

---

# PARTIE 3 – Explication détaillée du code

## 3.1 `backend/train.py` – l’entraînement

1. Lit les arguments (cible, nombre de modèles, fraction de données…)
2. Initialise H2O (moteur Java sous le capot)
3. Charge `train.csv` → convertit en H2OFrame
4. Sauvegarde les types de colonnes dans `train_col_types.json`
5. Définit les prédicteurs = toutes les colonnes sauf la cible
6. Lance AutoML
7. Loggue dans MLflow : paramètres, métriques (RMSE, MAE, R²), le modèle
8. Enregistre le modèle dans le registry et lui donne l’alias `@champion`

## 3.2 `backend/main.py` – l’API

Au démarrage (`@app.on_event("startup")`) :
- se connecte à MLflow
- charge le modèle `@champion`

Quand on appelle `/predict` :
1. Lit le CSV reçu
2. Sépare éventuellement une colonne ID
3. Enlève la colonne cible si elle est présente (fichier labellisé)
4. Aligne les types avec `match_col_types`
5. Appelle `best_model.predict()`
6. Renvoie un JSON (liste ou dictionnaire id → prédiction)

## 3.3 `backend/utils/data_processing.py`

Deux fonctions simples mais critiques :
- `match_col_types` : force les types du training
- `separate_id_col` : enlève une colonne d’identifiant pour ne pas la donner au modèle

## 3.4 `frontend/app.py` – l’interface

1. Affiche une description du projet
2. Zone d’upload
3. Bouton qui envoie le fichier à l’API
4. Affiche :
   - statistiques des prédictions
   - histogramme
   - si le fichier contient la vraie cible → calcul de MAE, RMSE, R² + graphiques de résidus
5. Bouton de téléchargement des résultats

## 3.5 `docker-compose.yml`

Définit les 4 services, les volumes, les variables d’environnement, les healthchecks et les dépendances.  
C’est le « plan de construction » de tout le système.

---

# PARTIE 4 – DVC + Google Drive (versioning des données)

## 4.1 Pourquoi versionner les données ?

Les données changent. Si on ne versionne pas :
- on ne peut plus reproduire un ancien modèle
- on ne sait plus « avec quelles données j’ai obtenu ce RMSE de 12.3 »

Git est mauvais pour les fichiers > quelques Mo.  
DVC stocke les gros fichiers ailleurs (ici Google Drive) et ne met dans Git qu’un petit fichier `.dvc` (quelques lignes).

## 4.2 Workflow de mise à jour des données (à retenir)

```
1. Remplacer / enrichir train.csv
2. dvc add backend/data/processed/train.csv
3. git add backend/data/processed/train.csv.dvc
4. git commit -m "Nouvelles données – mois de septembre"
5. dvc push                    ← envoie sur Google Drive
6. docker compose up --build   ← réentraîne + met à jour le champion
```

Sur une autre machine :
```
git clone ...
dvc pull                       ← récupère les données depuis Google Drive
docker compose up --build
```

---

# PARTIE 5 – Les métriques de régression expliquées simplement

| Métrique | Signification | Idéal |
|----------|---------------|-------|
| **RMSE** | Racine de l’erreur quadratique moyenne. Pénalise fort les grosses erreurs | Le plus bas possible |
| **MAE**  | Erreur absolue moyenne (plus robuste aux outliers) | Le plus bas possible |
| **R²**   | « Quelle proportion de la variance le modèle explique ? » | Proche de 1 (1 = parfait) |

Dans ce projet, AutoML choisit le modèle avec le **RMSE le plus bas**.

---

# PARTIE 6 – Comment aller plus loin (idées pour progresser)

1. Ajouter plus de features (lag de consommation, moyenne mobile…)
2. Tester un budget AutoML plus long (`max_runtime_secs=1800`)
3. Mettre en place un vrai CI/CD (GitHub Actions + DVC)
4. Ajouter un monitoring de dérive (data drift) avec Evidently ou NannyML
5. Déployer le backend sur un vrai serveur (Render, Railway, ou Kubernetes)

---

Vous avez maintenant une vision complète du projet.  
Relisez ce guide en parallèle des fichiers sources : chaque ligne de code aura un sens.
