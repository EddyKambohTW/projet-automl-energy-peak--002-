"""
Utility functions for aligning column types between training and inference data
and for separating an optional ID column.
"""
import json
from typing import Tuple, Optional

import h2o
import pandas as pd


def match_col_types(df: pd.DataFrame, col_types_path: str = "data/processed/train_col_types.json") -> h2o.H2OFrame:
    """
    Convert a pandas DataFrame to an H2OFrame while forcing the same column
    types that were present in the training set. This prevents type-mismatch
    errors at prediction time.
    """
    with open(col_types_path, "r") as f:
        col_types = json.load(f)

    # H2O expects a dict {col_name: type_string}
    # Keep only columns that exist in both the frame and the type dict
    relevant_types = {c: t for c, t in col_types.items() if c in df.columns}

    hf = h2o.H2OFrame(df, column_types=relevant_types)
    return hf


def separate_id_col(df: pd.DataFrame, id_candidates: list = None) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    If an ID-like column is present, separate it so it is not fed to the model.
    Returns (features_df, id_series_or_None).
    """
    if id_candidates is None:
        id_candidates = ["id", "ID", "Id", "index", "Column 1"]

    id_col = None
    for c in id_candidates:
        if c in df.columns:
            id_col = c
            break

    if id_col is not None:
        ids = df[id_col].copy()
        features = df.drop(columns=[id_col])
        return features, ids
    return df, None
