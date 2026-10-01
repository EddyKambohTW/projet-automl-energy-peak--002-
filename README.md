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
├── params.yaml                 # Paramètres du pipeline
├── .dvc/                       # Configuration DVC
│   └── config                  # Remote Google Drive
├── backend/
│   ├── Dockerfile
│   ├── train.py                # Script d’entraînement AutoML
│   ├── main.py                 # API FastAPI
│   ├── requirements-backend.txt
│   ├── data/
│   │   ├── processed/
│   │   │   ├── train.csv
│   │   │   └── train.csv.dvc   # Fichier de suivi DVC
│   │   ├── sample_test.csv
│   │   └── sample_test_labeled.csv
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

4. Configurez le remote :
   ```powershell
   dvc remote add -d gdrive_remote gdrive://VOTRE_FOLDER_ID
   dvc remote modify gdrive_remote gdrive_use_service_account false
   
   dvc remote modify gdrive_remote gdrive_client_id <Entre custom Client ID to DVC>

   dvc remote modify gdrive_remote gdrive_client_secret <Entre custom Client Secret to DVC>

   ```

5. Ajoutez les données et poussez-les :
   ```powershell
   dvc add backend/data/processed/train.csv
   dvc add backend/data/sample_test.csv
   dvc add backend/data/sample_test_labeled.csv
   git add *.dvc .dvc/config dvc.yaml params.yaml
   git commit -m "Ajout des données versionnées avec DVC"
   dvc push
   # Si erreur, execute: pip install --upgrade pyopenssl cryptography
   ```

Lors du `dvc push`, un navigateur s’ouvrira pour autoriser l’accès à Google Drive.

### Récupérer les données plus tard (sur une autre machine)
```powershell
dvc pull
```

---

## 6. Comment mettre à jour les données et réentraîner le modèle

### Scénario typique
Vous recevez de nouvelles données horaires (nouveaux mois, nouvelles stations…).

### Étapes recommandées

1. **Placer les nouvelles données**  
   Remplacez ou fusionnez le fichier `backend/data/processed/train.csv` avec les nouvelles observations (même colonnes !).

2. **Versionner la nouvelle version avec DVC**
   ```powershell
   dvc add backend/data/processed/train.csv
   git add backend/data/processed/train.csv.dvc
   git commit -m "Nouvelles données de consommation – septembre 2026"
   dvc push
   ```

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
   dvc repro
   ```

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
  sample_frac: 1          # Fraction des données utilisées (< 1 pour accélérer les tests)
target: energie_totale_consommee
model_name: energy-consumption-automl
model_alias: champion
```

Modifiez ces valeurs puis relancez `dvc repro` ou `docker compose up --build`.

`train.py` lit ce fichier (monté dans le conteneur `trainer`). Ordre de priorité : argument CLI > variable d'environnement (`AUTOML_MAX_MODELS`, `AUTOML_MAX_RUNTIME_SECS`, `AUTOML_SAMPLE_FRAC`, `MODEL_NAME`, `MODEL_ALIAS`) > `params.yaml` > valeur par défaut.

---

## 8. Fichiers importants expliqués rapidement

| Fichier | Rôle |
|---------|------|
| `train.py` | Lance H2O AutoML, choisit le meilleur modèle (RMSE), l’enregistre dans MLflow |
| `main.py` | API FastAPI qui charge le modèle `@champion` et répond aux requêtes de prédiction |
| `data_processing.py` | Force les mêmes types de colonnes à l’inférence qu’à l’entraînement |
| `app.py` | Interface utilisateur Streamlit (upload, graphiques, métriques) |
| `docker-compose.yml` | Définit les 4 services et l’ordre de démarrage |
| `dvc.yaml` | Décrit la pipeline reproductible |

Pour une explication **ligne par ligne** et la logique des modèles, lisez le fichier **GUIDE-DEBUTANT.md**.

---

## 9. Licence / Attribution

Adapté du projet pédagogique « End-to-End AutoML Insurance ».  
Jeu de données : relevés horaires de thermostats intelligents + météo + calendrier.
