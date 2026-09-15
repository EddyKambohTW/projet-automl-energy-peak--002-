import pandas as pd
import sys
import os

def main():
    file_path = "backend/data/processed/train.csv"
    
    # 1. Vérifier si le fichier existe
    if not os.path.exists(file_path):
        print("⚠️ train.csv absent – étape ignorée (normal si 'dvc pull' non fait)")
        return

    # 2. Protection contre les fichiers pointeurs DVC (généralement < 150 octets)
    if os.path.getsize(file_path) < 150:
        print("⚠️ train.csv détecté comme un pointeur DVC (fichier trop petit) – étape ignorée")
        return

    # 3. Lecture et validation du schéma
    try:
        df = pd.read_csv(file_path, nrows=5)
    except Exception as e:
        print(f"❌ Erreur de lecture du CSV : {e}")
        sys.exit(1)

    required = [
        "energie_totale_consommee", "poste", "heure_locale",
        "energie_lag_1h", "energie_lag_24h",
        "energie_roll_mean_3h", "consommation_par_client"
    ]
    
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"❌ Échec : Colonnes manquantes dans train.csv : {missing}")
        print(f"💡 Colonnes réellement présentes : {list(df.columns)[:10]}...")
        sys.exit(1)
    
    print(f"✅ Schéma train.csv valide ({len(df.columns)} colonnes au total)")
    print("✅ Features temporelles (lag/rolling) bien présentes")

if __name__ == "__main__":
    main()