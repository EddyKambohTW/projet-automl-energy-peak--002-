# Projet AutoML – Prédiction de la consommation énergétique

Pipeline MLOps complet qui entraîne automatiquement un modèle de **régression** avec **H2O AutoML**, enregistre le meilleur modèle dans **MLflow**, le sert via **FastAPI** et propose une interface **Streamlit**.

Tout tourne en local avec une seule commande : `docker compose up --build`.  
Aucun coût cloud obligatoire.

---

## 1. Le problème résolu

Nous disposons de données horaires de consommation électrique provenant de thermostats intelligents (stations A, B, C).  

**Objectif** : prédire la **consommation totale d’énergie** (`energie_totale_consommee` en kWh) pour une heure donnée, en utilisant :
- les températures intérieure / extérieure / de consigne
- la météo (irradiation solaire, humidité, vent, neige)
- le nombre de clients et de thermostats connectés
- les informations calendaires (heure, jour, mois, week-end, jours fériés)
- les indicateurs d’événements de pointe

C’est un problème de **régression** (valeur continue) et non de classification.

---

## 2. Architecture du projet (vue d’ensemble)

```
Utilisateur (navigateur → http://localhost:8501)
       │
       │  1. Uploade un fichier CSV
       │  2. Clique sur « Lancer la prédiction »
       ▼
[ frontend ]  Streamlit (port 8501)
       │
       │  3. Envoie le CSV en POST multipart → http://backend:8000/predict
       ▼
[ backend ]   FastAPI + H2O (port 8000)
       │
       │  4. Charge le modèle « champion » depuis MLflow
       │  5. Aligne les types de colonnes
       │  6. Lance best_model.predict()
       ▼
[ modèle H2O ]  → prédiction continue (kWh)
       │
       ▼
[ frontend ]  affiche histogramme, métriques, graphiques de résidus, téléchargement CSV
```

**Ordre de démarrage forcé par Docker Compose** (avec healthchecks) :

```
mlflow  →  trainer (s’arrête après succès)  →  backend  →  frontend
```

| Service   | Technologie          | Port | Rôle                                      |
|-----------|----------------------|------|-------------------------------------------|
| mlflow    | Serveur MLflow       | 5000 | Suivi des expériences + registre de modèles |
| trainer   | H2O AutoML + Python  | –    | Entraînement unique + enregistrement      |
| backend   | FastAPI + H2O        | 8000 | API de prédiction                         |
| frontend  | Streamlit            | 8501 | Interface web                             |

---

## 3. Structure des dossiers

```
projet-automl-energy-peak/
├── docker-compose.yml          # Orchestration des 4 services
├── .gitignore
├── README.md                   # Ce fichier
├── GUIDE-DEBUTANT.md           # Explication très détaillée pour débutants
├── dvc.yaml                    # Pipeline DVC (étapes reproductibles)
├── params.yaml                 # Paramètres du pipeline (lus par train.py)
├── .github/workflows/
│   ├── ci.yml                  # CI : validation à chaque push / PR
│   └── retrain.yml             # Pipeline de réentraînement (manuel / hebdo)
├── .dvc/                       # Configuration DVC
│   ├── config                  # Remote Google Drive (versionné, sans secret)
│   └── config.local            # Identifiants OAuth (NON versionné)
├── backend/
│   ├── Dockerfile
│   ├── train.py                # Script d’entraînement AutoML (écrit metrics.json)
│   ├── main.py                 # API FastAPI
│   ├── requirements-backend.txt
│   ├── data/
│   │   ├── raw/
│   │   │   └── consommation-clients-evenements-pointe.csv.dvc  # Données brutes (DVC)
│   │   ├── processed/
│   │   │   ├── train.csv.dvc           # Données préparées (DVC)
│   │   │   └── train_col_types.json    # Types de colonnes (git, généré par train.py)
│   │   ├── sample_test.csv.dvc
│   │   └── sample_test_labeled.csv.dvc
│   ├── scripts/
│   │   ├── feature_engineering.py  # Brut → train.csv + échantillons de test
│   │   └── validate_schema.py      # Contrôle des colonnes de train.csv (CI)
│   └── utils/
│       └── data_processing.py  # Alignement des types de colonnes
└── frontend/
    ├── Dockerfile
    ├── app.py                  # Interface Streamlit
    └── requirements-frontend.txt
```

---

## 4. Démarrage rapide

### Prérequis
- Docker Desktop ≥ 4.x (ou Docker Engine + Compose v2)
- Au moins **4 Go de RAM** alloués à Docker (H2O est gourmand)
- Ports 5000, 8000 et 8501 libres

### Lancer le projet
```powershell
cd projet-automl-energy-peak
docker compose up --build
```

La première exécution prend plusieurs minutes (construction des images + entraînement AutoML).

Une fois tout prêt :
- Interface Streamlit : http://localhost:8501
- Documentation FastAPI : http://localhost:8000/docs
- Interface MLflow : http://localhost:5000

### Arrêter proprement
```powershell
docker compose down
# Pour aussi supprimer le volume MLflow :
docker compose down -v
```

---

## 5. Versioning des données avec DVC + Google Drive

### Pourquoi DVC ?
Git n’est **pas** fait pour les gros fichiers de données.  
DVC (Data Version Control) versionne les données **à côté** de Git : les fichiers restent hors du dépôt Git, mais on garde un petit fichier `.dvc` qui pointe vers la bonne version.

### Configuration initiale (une seule fois)

1. Installez DVC :
   ```powershell
   pip install dvc[gdrive]
   ```

2. Initialisez DVC dans le projet (si pas déjà fait) :
   ```powershell
   dvc init
   ```

3. Créez un dossier sur Google Drive et récupérez son **ID**  
   (dans l’URL : `https://drive.google.com/drive/folders/XXXXXXXXXXXX`).

4. Configurez le remote (le projet utilise le remote `mondataremote`) :
   ```powershell
   dvc remote add -d mondataremote gdrive://VOTRE_FOLDER_ID

   # Identifiants OAuth : TOUJOURS avec --local (écrits dans .dvc/config.local, non versionné)
   dvc remote modify --local mondataremote gdrive_client_id <Client ID OAuth>
   dvc remote modify --local mondataremote gdrive_client_secret <Client Secret OAuth>
   ```
   > ⚠️ Ne mettez jamais `gdrive_client_secret` dans `.dvc/config` : ce fichier est commité.

5. Ajoutez les données et poussez-les :
   ```powershell
   dvc add backend/data/raw/consommation-clients-evenements-pointe.csv
   dvc add backend/data/processed/train.csv
   dvc add backend/data/sample_test.csv
   dvc add backend/data/sample_test_labeled.csv
   git add **/*.dvc **/.gitignore .dvc/config dvc.yaml params.yaml
   git commit -m "Ajout des données versionnées avec DVC"
   dvc push
   ```
   En cas d’erreur `module 'lib' has no attribute ...` (pydrive2), installez des versions compatibles :
   `pip install "cryptography<44" "pyOpenSSL>=24,<=24.2.1"`.

Lors du `dvc push`, un navigateur s’ouvrira pour autoriser l’accès à Google Drive.
Si l’erreur `invalid_grant` apparaît (jeton expiré ou secret régénéré), supprimez
`.dvc/tmp/gdrive-user-credentials.json` et relancez `dvc push` pour vous réauthentifier.

### Récupérer les données plus tard (sur une autre machine)
```powershell
dvc pull
```
Pour ne récupérer que les données (sans les sorties du pipeline `dvc.yaml`) :
`dvc pull backend/data/raw/consommation-clients-evenements-pointe.csv.dvc backend/data/processed/train.csv.dvc`

---

## 6. Comment mettre à jour les données et réentraîner le modèle

### Scénario typique
Vous recevez de nouvelles données horaires (nouveaux mois, nouvelles stations…).

### Étapes recommandées

1. **Placer les nouvelles données brutes**  
   Remplacez ou complétez `backend/data/raw/consommation-clients-evenements-pointe.csv` (mêmes colonnes !),
   puis régénérez les features :
   ```powershell
   python backend/scripts/feature_engineering.py `
     --input backend/data/raw/consommation-clients-evenements-pointe.csv `
     --output-dir backend/data/processed
   ```
   Le script produit `train.csv`, `sample_test.csv` et `sample_test_labeled.csv`.

2. **Versionner la nouvelle version avec DVC**
   ```powershell
   dvc add backend/data/raw/consommation-clients-evenements-pointe.csv backend/data/processed/train.csv backend/data/sample_test.csv backend/data/sample_test_labeled.csv
   git add **/*.dvc
   git commit -m "Nouvelles données de consommation – septembre 2026"
   dvc push
   ```
   Le push sur `main` déclenche la CI, qui télécharge ces données et valide leur schéma (voir section 8 « Intégration continue »).

3. **Réentraîner le modèle**  
   Deux possibilités :

   **A. Via Docker (recommandé)**  
   ```powershell
   docker compose up --build trainer
   # ou simplement :
   docker compose up --build
   ```
   Le service `trainer` détectera les nouvelles données, relancera AutoML et enregistrera une nouvelle version du modèle sous l’alias `@champion`.

   **B. Via DVC pipeline (reproductibilité)**  
   ```powershell
   docker compose up -d mlflow   # train.py enregistre le modèle dans MLflow (localhost:5000)
   dvc repro
   dvc metrics show              # RMSE / MAE / R2 écrits dans backend/metrics.json
   ```
   Le stage `train` s’exécute dans `backend/` et n’est relancé que si `train.py`, `train.csv`,
   `data_processing.py` ou les paramètres suivis de `params.yaml` ont changé.

4. **Vérifier dans MLflow**  
   Ouvrez http://localhost:5000 → l’expérience `energy-consumption-automl` contient le nouveau run et le modèle mis à jour.

5. **Redémarrer le backend** pour qu’il charge le nouveau modèle champion :
   ```powershell
   docker compose restart backend
   ```

### Bonnes pratiques
- Ne jamais modifier les données sans créer une nouvelle version DVC.
- Garder un historique clair des commits Git + messages DVC.
- Tester d’abord avec `sample_test_labeled.csv` pour vérifier que les performances n’ont pas chuté.

---

## 7. Paramètres modifiables

Fichier `params.yaml` :

```yaml
automl:
  max_models: 10          # Nombre max de modèles essayés
  max_runtime_secs: 300   # Budget temps (secondes)
  sample_frac: 0.5        # Fraction des données utilisées (1 = toutes les données)
target: energie_totale_consommee
model_name: energy-consumption-automl
model_alias: champion
```

Modifiez ces valeurs puis relancez `dvc repro` ou `docker compose up --build`.

`train.py` lit ce fichier (monté dans le conteneur `trainer`). Ordre de priorité : argument CLI > variable d'environnement (`AUTOML_MAX_MODELS`, `AUTOML_MAX_RUNTIME_SECS`, `AUTOML_SAMPLE_FRAC`, `MODEL_NAME`, `MODEL_ALIAS`) > `params.yaml` > valeur par défaut.

---

## 8. Intégration continue (GitHub Actions)

Le projet contient deux workflows dans `.github/workflows/`. Ils tournent sur `ubuntu-latest` avec Python 3.10
et n’installent que des dépendances légères (pandas, numpy, pyyaml, `dvc[gdrive]`) : **H2O n’est jamais lancé en CI**,
il est trop lourd pour les runners GitHub gratuits.

```
push / PR sur main     ─► ci.yml      ─► structure ─► dvc pull ─► schéma train.csv ─► params.yaml ─► syntaxe Python
lundi 6h UTC / manuel  ─► retrain.yml ─► dvc pull ─► feature engineering ─► contrôle des features ─► résumé
```

### 8.1 `ci.yml` – validation à chaque push / pull request

**Déclencheurs :** `push` et `pull_request` sur `main` ou `master`.

| # | Étape | Ce qui est vérifié | Échoue si… |
|---|-------|--------------------|-----------|
| 1 | Checkout + Python 3.10 | `actions/checkout@v7`, `actions/setup-python@v7` | – |
| 2 | Installation | pandas, numpy, pyyaml, `dvc[gdrive]`, `cryptography<44`, `pyOpenSSL` 24.x | conflit de dépendances |
| 3 | Structure du projet | présence de `docker-compose.yml`, `backend/train.py`, `backend/main.py`, `frontend/app.py`, `dvc.yaml`, `params.yaml` | un fichier manque |
| 4 | DVC Pull | télécharge les fichiers suivis par `*.dvc` depuis Google Drive avec le compte de service | le secret existe mais le pull échoue (droits, réseau…) |
| 5 | Schéma des données | `backend/scripts/validate_schema.py` : colonnes obligatoires de `train.csv` (cible, `poste`, `heure_locale`, lags, rolling, conso par client) | une colonne manque ou le CSV est illisible |
| 6 | `params.yaml` | présence des clés `automl` et `target` | une clé manque |
| 7 | Lint basique | `py_compile` de `train.py`, `main.py`, `data_processing.py`, `feature_engineering.py`, `app.py` | erreur de syntaxe |

> Sans le secret `GDRIVE_CREDENTIALS_DATA`, l’étape 4 affiche un avertissement et l’étape 5 est ignorée
> (seul un pointeur `.dvc` est présent) : la CI reste verte mais **ne valide pas les données**.

### 8.2 `retrain.yml` – pipeline de réentraînement

**Déclencheurs :** manuel (onglet *Actions* → *Retrain* → *Run workflow*, ou `gh workflow run retrain.yml`)
et planifié chaque **lundi à 6h UTC**.

| # | Étape | Description |
|---|-------|-------------|
| 1 | Checkout + Python + dépendances | identique à `ci.yml` |
| 2 | Pull DVC | récupère les données brutes et préparées (ignoré si le secret est absent) |
| 3 | Feature engineering | `feature_engineering.py` régénère `train.csv` et les échantillons de test depuis le CSV brut ; à défaut, réutilise `train.csv` ; échoue s’il n’y a aucune donnée |
| 4 | Contrôle des features | au moins 5 colonnes `lag` / `roll` dans le nouveau `train.csv` |
| 5 | Résumé | rappelle comment lancer l’entraînement H2O |

L’entraînement H2O n’est **pas** exécuté sur GitHub. Pour réentraîner réellement : `docker compose up --build trainer`
en local, un runner auto-hébergé ou un service cloud.

### 8.3 Accès aux données depuis la CI (compte de service Google)

Le `dvc pull` en CI utilise un **compte de service** Google, injecté via le secret GitHub `GDRIVE_CREDENTIALS_DATA`.
Le workflow écrit la clé dans un fichier temporaire et la déclare avec `dvc remote modify --local`
(rien n’est commité). Mise en place, une seule fois :

1. Dans [Google Cloud Console](https://console.cloud.google.com/), activez la **Google Drive API** du projet.
2. *IAM & Admin → Service Accounts* : créez un compte (ex. `dvc-ci`), sans rôle.
3. Onglet *Keys → Add key → Create new key → JSON* : un fichier `.json` est téléchargé. **Ne le commitez jamais.**
4. Partagez le dossier Google Drive du remote avec l’adresse `client_email` du compte, en **Lecteur**.
   Un compte de service n’a pas de quota de stockage : il peut lire (`pull`) mais pas pousser vers un Drive personnel.
   Les `dvc push` se font depuis votre machine.
5. Créez le secret GitHub :
   ```powershell
   Get-Content chemin\vers\cle.json -Raw | gh secret set GDRIVE_CREDENTIALS_DATA -R <owner>/<repo>
   ```
6. Supprimez le fichier JSON local.

### 8.4 Suivre et relancer les workflows

```powershell
gh run list --limit 5                      # derniers runs
gh run watch <run-id>                      # suivre un run en direct
gh run view <run-id> --log-failed          # logs des étapes en échec
gh run rerun <run-id>                      # relancer un run
gh workflow run retrain.yml --ref main     # lancer le réentraînement
```

### 8.5 Problèmes connus et solutions

| Symptôme | Cause | Solution |
|----------|-------|----------|
| `module 'lib' has no attribute 'GEN_EMAIL'` | pydrive2 incompatible avec `cryptography>=44` | versions épinglées dans les workflows (`cryptography<44`, `pyOpenSSL<=24.2.1`) |
| `Can't remove the following unsaved files` | `dvc pull` sans cible touche les sorties de `dvc.yaml` | les workflows ne tirent que les fichiers `*.dvc` |
| `Aucune donnée disponible` (Retrain) | secret absent ou pull en échec | vérifier `GDRIVE_CREDENTIALS_DATA` et le partage du dossier Drive |
| `failed to connect to gdrive` / 404 | dossier Drive non partagé avec le compte de service | partager le dossier avec `client_email` |

---

## 9. Fichiers importants expliqués rapidement

| Fichier | Rôle |
|---------|------|
| `train.py` | Lance H2O AutoML, choisit le meilleur modèle (RMSE), l’enregistre dans MLflow |
| `main.py` | API FastAPI qui charge le modèle `@champion` et répond aux requêtes de prédiction |
| `data_processing.py` | Force les mêmes types de colonnes à l’inférence qu’à l’entraînement |
| `app.py` | Interface utilisateur Streamlit (upload, graphiques, métriques) |
| `docker-compose.yml` | Définit les 4 services et l’ordre de démarrage |
| `dvc.yaml` | Décrit la pipeline reproductible (stage `train`, exécuté dans `backend/`) |
| `params.yaml` | Paramètres AutoML lus par `train.py` |
| `feature_engineering.py` | Transforme le CSV brut en `train.csv` (lags, moyennes mobiles, outliers) |
| `validate_schema.py` | Vérifie les colonnes de `train.csv` dans la CI |
| `.github/workflows/*.yml` | Workflows CI et réentraînement (voir section 8) |

Pour une explication **ligne par ligne** et la logique des modèles, lisez le fichier **GUIDE-DEBUTANT.md**.

---

## 10. Licence / Attribution

Adapté du projet pédagogique « End-to-End AutoML Insurance ».  
Jeu de données : relevés horaires de thermostats intelligents + météo + calendrier.
