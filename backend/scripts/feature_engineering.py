"""
Feature engineering inspiré de l'EDA Hydro-Québec.

Ajoute :
- consommation par client
- lags (1h, 24h) de la consommation et de la température
- moyennes mobiles (3h, 24h)
- nettoyage des outliers extrêmes

Les lags sont calculés **par poste** pour éviter le data leakage entre stations.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    # --- Types de base ---
    if "poste" in df.columns:
        df["poste"] = df["poste"].astype(str)

    for col in ["indicateur_weekend", "indicateur_jour_ferie", "indicateur_weekend_ferie"]:
        if col in df.columns:
            df[col] = df[col].astype(int)

    # --- Consommation par client (normalisation) ---
    df["consommation_par_client"] = (
        df["energie_totale_consommee"] / df["clients_connectes"].replace(0, np.nan)
    )

    # --- Suppression des outliers extrêmes (inspiré du notebook) ---
    # Le notebook utilise un seuil ~20 kWh/client/heure
    before = len(df)
    df = df[df["consommation_par_client"].fillna(0) <= 20].copy()
    print(f"Outliers supprimés : {before - len(df)} lignes (seuil 20 kWh/client)")

    # --- Tri chronologique par poste (indispensable pour les lags) ---
    if "horodatage_local" in df.columns:
        df["horodatage_local"] = pd.to_datetime(df["horodatage_local"], errors="coerce", utc=True)
        df = df.sort_values(["poste", "horodatage_local"]).reset_index(drop=True)
    else:
        df = df.sort_values(["poste", "date", "heure_locale"]).reset_index(drop=True)

    # --- Lags et rolling **par poste** ---
    group = df.groupby("poste", group_keys=False)

    # Lag 1h et 24h de la consommation totale et par client
    df["energie_lag_1h"] = group["energie_totale_consommee"].shift(1)
    df["energie_lag_24h"] = group["energie_totale_consommee"].shift(24)
    df["conso_client_lag_1h"] = group["consommation_par_client"].shift(1)
    df["conso_client_lag_24h"] = group["consommation_par_client"].shift(24)

    # Lag température extérieure
    if "temperature_exterieure_moyenne" in df.columns:
        df["temp_ext_lag_1h"] = group["temperature_exterieure_moyenne"].shift(1)
        df["temp_ext_lag_24h"] = group["temperature_exterieure_moyenne"].shift(24)

    # Moyennes mobiles (3h et 24h)
    df["energie_roll_mean_3h"] = group["energie_totale_consommee"].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean()
    )
    df["energie_roll_mean_24h"] = group["energie_totale_consommee"].transform(
        lambda x: x.shift(1).rolling(24, min_periods=1).mean()
    )
    df["conso_client_roll_mean_24h"] = group["consommation_par_client"].transform(
        lambda x: x.shift(1).rolling(24, min_periods=1).mean()
    )

    # --- Suppression des lignes où les lags 24h ne sont pas encore disponibles ---
    # (début de série par poste)
    df = df.dropna(subset=["energie_lag_24h", "conso_client_lag_24h"]).reset_index(drop=True)

    # Colonnes à retirer pour l'entraînement (IDs, dates brutes, type d'événement texte)
    drop_cols = [
        "Column 1",
        "date",
        "horodatage_local",
        "type_evenement",
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    print(f"Shape finale après feature engineering : {df.shape}")
    print(f"Nouvelles features ajoutées : lag 1h/24h, rolling 3h/24h, conso par client")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="backend/data/raw/consommation-clients-evenements-pointe.csv",
        help="Chemin du CSV brut",
    )
    parser.add_argument(
        "--output-dir",
        default="backend/data/processed",
        help="Dossier de sortie",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Si le fichier brut n'existe pas, on tente de partir du train existant
    input_path = Path(args.input)
    if not input_path.exists():
        fallback = Path("backend/data/processed/train.csv")
        if fallback.exists():
            print(f"Fichier brut introuvable, utilisation de {fallback}")
            input_path = fallback
        else:
            raise FileNotFoundError(
                f"Ni {args.input} ni {fallback} n'existent. "
                "Placez le CSV brut dans backend/data/raw/"
            )

    print(f"Chargement de {input_path} ...")
    df = load_raw(str(input_path))
    df = clean_and_engineer(df)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Split temporel simple (80/20) pour éviter le leakage temporel
    # On mélange légèrement après le split pour la diversité des postes
    n = len(df)
    split_idx = int(n * (1 - args.test_size))
    train_df = df.iloc[:split_idx].sample(frac=1, random_state=args.seed).reset_index(drop=True)
    test_df = df.iloc[split_idx:].sample(frac=1, random_state=args.seed).reset_index(drop=True)

    target = "energie_totale_consommee"
    train_df.to_csv(out_dir / "train.csv", index=False)

    sample_test = test_df.drop(columns=[target]).sample(
        n=min(300, len(test_df)), random_state=args.seed
    ).reset_index(drop=True)
    sample_labeled = test_df.sample(
        n=min(300, len(test_df)), random_state=args.seed
    ).reset_index(drop=True)

    sample_test.to_csv(out_dir.parent / "sample_test.csv", index=False)
    sample_labeled.to_csv(out_dir.parent / "sample_test_labeled.csv", index=False)

    print(f"train.csv          → {len(train_df)} lignes")
    print(f"sample_test.csv    → {len(sample_test)} lignes")
    print(f"sample_test_labeled.csv → {len(sample_labeled)} lignes")
    print("Colonnes finales :", list(train_df.columns))


if __name__ == "__main__":
    main()
