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
| `consommation_par_client` | Énergie divisée par le nombre de clients | float |
| `energie_lag_1h` / `energie_lag_24h` | Consommation 1 h et 24 h plus tôt (même poste) | float |
| `energie_roll_mean_3h` / `_24h` | Moyenne de la consommation sur les 3 / 24 dernières heures | float |
| `temp_ext_lag_*`, `conso_client_lag_*` | Mêmes décalages pour la température et la conso par client | float |

Ces dernières colonnes ne sont pas dans les données brutes : elles sont **calculées** par
`backend/scripts/feature_engineering.py` (voir 3.6).

**Pourquoi des sin/cos ?**  
L’heure 23 et l’heure 0 sont proches. Si on met juste le numéro 23 et 0, le modèle croit qu’elles sont très différentes.  
`sin` et `cos` placent les heures sur un cercle → le modèle comprend la cyclicité.

**Pourquoi des lags et des moyennes mobiles ?**
La meilleure indication de la consommation de 18 h, c’est souvent… celle de 17 h et celle d’hier à 18 h.
Ces colonnes donnent au modèle une « mémoire » du passé récent. Elles sont calculées **poste par poste**
pour ne pas mélanger l’historique de la station A avec celui de la station B.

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
- monte `params.yaml` dans le conteneur `trainer` : on change les réglages d’AutoML sans reconstruire l’image

---

# PARTIE 3 – Explication détaillée du code

## 3.1 `backend/train.py` – l’entraînement

1. Lit les réglages (cible, nombre de modèles, budget temps, fraction de données, nom du modèle)
2. Initialise H2O (moteur Java sous le capot)
3. Charge `train.csv` (éventuellement un échantillon, selon `sample_frac`) → convertit en H2OFrame
4. Sauvegarde les types de colonnes dans `train_col_types.json`
5. Définit les prédicteurs = toutes les colonnes sauf la cible
6. Lance AutoML
7. Loggue dans MLflow : paramètres, métriques (RMSE, MAE, R²), le modèle et le classement (leaderboard)
8. Écrit aussi les métriques dans `metrics.json` (lu par `dvc metrics show`)
9. Enregistre le modèle dans le registry et lui donne l’alias `@champion`

**D’où viennent les réglages ?** De `params.yaml`, à la racine du projet :

```yaml
automl:
  max_models: 10          # nombre max de modèles essayés
  max_runtime_secs: 300   # budget temps en secondes
  sample_frac: 0.5        # 50 % des données → entraînement plus rapide (1 = tout)
target: energie_totale_consommee
model_name: energy-consumption-automl
model_alias: champion
```

Si un même réglage est donné à plusieurs endroits, c’est le plus « proche » de la commande qui gagne :

```
argument en ligne de commande  >  variable d'environnement  >  params.yaml  >  valeur par défaut
   (--models 7)                    (AUTOML_MAX_MODELS=3)        (max_models: 10)
```

**Pourquoi ?** Un seul fichier à modifier pour la plupart des cas, mais on peut toujours forcer une valeur
ponctuellement (test rapide, CI…) sans toucher au fichier.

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

## 3.6 `backend/scripts/feature_engineering.py` – préparer les données

Transforme le CSV **brut** (`backend/data/raw/consommation-clients-evenements-pointe.csv`) en données prêtes
pour l’entraînement :
1. Calcule la consommation par client
2. Ajoute les lags (1 h, 24 h) et les moyennes mobiles (3 h, 24 h), **par poste**
3. Supprime les valeurs aberrantes extrêmes (outliers)
4. Écrit `processed/train.csv`, plus deux petits fichiers de test : `sample_test.csv` (sans la cible)
   et `sample_test_labeled.csv` (avec la cible, pour mesurer la qualité dans Streamlit)

```powershell
python backend/scripts/feature_engineering.py `
  --input backend/data/raw/consommation-clients-evenements-pointe.csv `
  --output-dir backend/data/processed
```

## 3.7 `backend/scripts/validate_schema.py` – le contrôle qualité

Petit script utilisé par la CI (voir Partie 5) : il ouvre `train.csv` et vérifie que les colonnes
indispensables sont présentes (cible, `poste`, `heure_locale`, lags, moyennes mobiles…).
S’il en manque une, il s’arrête en erreur → la CI devient rouge **avant** qu’on entraîne un modèle sur de mauvaises données.

---

# PARTIE 4 – DVC + Google Drive (versioning des données)

## 4.1 Pourquoi versionner les données ?

Les données changent. Si on ne versionne pas :
- on ne peut plus reproduire un ancien modèle
- on ne sait plus « avec quelles données j’ai obtenu ce RMSE de 12.3 »

Git est mauvais pour les fichiers > quelques Mo.  
DVC stocke les gros fichiers ailleurs (ici Google Drive) et ne met dans Git qu’un petit fichier `.dvc` (quelques lignes).

## 4.2 Workflow de mise à jour des données (à retenir)

Deux types de fichiers sont suivis par DVC :
- les données **brutes** : `backend/data/raw/consommation-clients-evenements-pointe.csv`
- les données **préparées** : `backend/data/processed/train.csv` (+ les échantillons de test)

```
1. Remplacer / enrichir le CSV brut dans backend/data/raw/
2. python backend/scripts/feature_engineering.py ...   ← recalcule train.csv
3. dvc add <CSV brut> backend/data/processed/train.csv backend/data/sample_test*.csv
4. git add **/*.dvc
5. git commit -m "Nouvelles données – mois de septembre"
6. dvc push                    ← envoie les données sur Google Drive
7. git push                    ← déclenche la CI (Partie 5)
8. docker compose up --build   ← réentraîne + met à jour le champion
```

Sur une autre machine :
```
git clone ...
dvc pull                       ← récupère les données depuis Google Drive
docker compose up --build
```

## 4.3 Les secrets : ce qui ne doit JAMAIS aller dans Git

Pour accéder à Google Drive, DVC a besoin d’identifiants (un *client ID* et un *client secret*).
Ils sont rangés dans `.dvc/config.local`, un fichier **ignoré par Git** :

```powershell
dvc remote modify --local mondataremote gdrive_client_secret <secret>
```

Le `--local` est essentiel : sans lui, le secret part dans `.dvc/config`, qui est commité et visible par tous.
Si un secret a été publié par erreur, il faut le **régénérer** (le supprimer de Git ne suffit pas : il reste dans l’historique).

## 4.4 Le pipeline `dvc.yaml` et `dvc repro`

`dvc.yaml` décrit l’étape d’entraînement : quelle commande lancer (`python train.py`, depuis `backend/`),
de quoi elle dépend (`train.py`, `train.csv`, `data_processing.py`, les réglages de `params.yaml`)
et ce qu’elle produit (`train_col_types.json`, `metrics.json`).

```powershell
docker compose up -d mlflow   # train.py a besoin de MLflow
dvc repro                     # relance l'entraînement SEULEMENT si une dépendance a changé
dvc metrics show              # affiche RMSE / MAE / R²
```

**Pourquoi ?** DVC compare les empreintes des fichiers : si rien n’a changé, il ne réentraîne pas inutilement.

---

# PARTIE 5 – L’intégration continue (CI) avec GitHub Actions

## 5.1 Quel problème ça résout ?

Sans CI, on découvre les erreurs trop tard : un fichier oublié, une faute de frappe dans un script,
des données avec une colonne manquante… et on s’en rend compte après 10 minutes d’entraînement (ou en production).

La **CI** (*Continuous Integration*) est un robot de GitHub qui, **à chaque `git push`**, récupère le projet sur
une machine neuve et lance une série de vérifications. Résultat : une coche ✅ verte ou une croix ❌ rouge
à côté du commit, dans l’onglet **Actions** du dépôt.

## 5.2 Les deux workflows du projet

Les fichiers sont dans `.github/workflows/`.

**`ci.yml` – « le contrôle technique » (à chaque push / pull request sur `main`)**

| Étape | En clair |
|-------|----------|
| Structure du projet | Les fichiers essentiels sont-ils tous là ? |
| DVC Pull | Télécharge les vraies données depuis Google Drive |
| Schéma des données | `validate_schema.py` : `train.csv` a-t-il toutes ses colonnes ? |
| `params.yaml` | Le fichier de réglages contient-il `automl` et `target` ? |
| Lint basique | Les scripts Python sont-ils sans erreur de syntaxe ? |

**`retrain.yml` – « la répétition générale » (chaque lundi à 6 h UTC, ou à la demande)**

| Étape | En clair |
|-------|----------|
| DVC Pull | Récupère les données brutes et préparées |
| Feature engineering | Refait `train.csv` à partir du CSV brut |
| Contrôle des features | Vérifie qu’il y a bien au moins 5 colonnes de lags / moyennes mobiles |

⚠️ La CI **n’entraîne pas** le modèle H2O : les machines gratuites de GitHub sont trop petites.
Elle vérifie que tout est prêt ; l’entraînement se fait avec `docker compose up --build trainer`.

## 5.3 Comment la CI accède-t-elle à Google Drive ?

Le robot ne peut pas cliquer sur « Autoriser » dans un navigateur comme vous lors d’un `dvc push`.
On lui donne donc un **compte de service** : un « compte Google pour robot », avec une clé (fichier JSON).

1. On crée le compte de service dans Google Cloud et on télécharge sa clé JSON.
2. On partage le dossier Google Drive avec l’adresse e-mail du compte (en lecture seule).
3. On colle le contenu du JSON dans un **secret GitHub** nommé `GDRIVE_CREDENTIALS_DATA`.
   Un secret est chiffré : personne ne peut le relire, et GitHub le masque dans les logs.
4. Pendant la CI, le workflow écrit la clé dans un fichier temporaire et lance `dvc pull`.

Le pas-à-pas complet est dans le README (section 8.3).

## 5.4 Lire un résultat de CI

```powershell
gh run list --limit 5                 # les derniers passages et leur résultat
gh run view <id> --log-failed         # n'afficher que les étapes en échec
gh workflow run retrain.yml           # lancer le réentraînement à la main
```

Quand c’est rouge : on ouvre l’étape en ❌, on lit les dernières lignes du log (le message d’erreur est presque
toujours là), on corrige, on repousse. Le README (section 8.5) liste les erreurs déjà rencontrées et leurs solutions.

---

# PARTIE 6 – Les métriques de régression expliquées simplement

| Métrique | Signification | Idéal |
|----------|---------------|-------|
| **RMSE** | Racine de l’erreur quadratique moyenne. Pénalise fort les grosses erreurs | Le plus bas possible |
| **MAE**  | Erreur absolue moyenne (plus robuste aux outliers) | Le plus bas possible |
| **R²**   | « Quelle proportion de la variance le modèle explique ? » | Proche de 1 (1 = parfait) |

Dans ce projet, AutoML choisit le modèle avec le **RMSE le plus bas**.
Ces trois métriques sont visibles dans MLflow et dans `backend/metrics.json` (`dvc metrics show`).

---

# PARTIE 7 – Comment aller plus loin (idées pour progresser)

Déjà fait : features de lags / moyennes mobiles, CI GitHub Actions + DVC, réglages centralisés dans `params.yaml`.

1. Tester un budget AutoML plus long (`max_runtime_secs: 1800` dans `params.yaml`)
2. Ajouter de vrais tests unitaires (`pytest`) et un linter (`ruff`) dans la CI
3. Entraîner réellement en CI avec un runner auto-hébergé, puis comparer les métriques (`dvc metrics diff`)
4. Ajouter un monitoring de dérive (data drift) avec Evidently ou NannyML
5. Déployer le backend sur un vrai serveur (Render, Railway, ou Kubernetes)

---

Vous avez maintenant une vision complète du projet.  
Relisez ce guide en parallèle des fichiers sources : chaque ligne de code aura un sens.
