from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

FLOAT_PATTERN = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalize_ef(value: object) -> str:
    text = clean_text(value)
    if re.fullmatch(r"\d{6}", text):
        return f"EF_{text[0:2]}_{text[2:4]}_{text[4:6]}"
    if text.lower().startswith("ef_"):
        parts = [part for part in text.split("_")[1:] if part]
        return "EF_" + "_".join(parts)
    return text


def normalize_none(value: object) -> str:
    text = clean_text(value)
    if text.lower() in {"", "$", "none", "nan", "null"}:
        return ""
    return text


def parse_numeric(value: object, default: float = np.nan) -> float:
    if pd.isna(value):
        return default
    text = str(value).replace(",", "").strip()
    match = FLOAT_PATTERN.search(text)
    if not match:
        return default
    return float(match.group(0))


def parse_numeric_series(series: pd.Series) -> pd.Series:
    return series.map(parse_numeric).astype(float)


def to_int_flag(value: object, default: int = 0) -> int:
    text = clean_text(value).lower()
    if text in {"1", "true", "yes", "y", "external", "loadbearing"}:
        return 1
    if text in {"0", "false", "no", "n", "none", ""}:
        return 0
    number = parse_numeric(text, np.nan)
    if not math.isnan(number):
        return int(number != 0)
    return default


def split_labels(value: object) -> list[str]:
    text = normalize_none(value)
    if not text:
        return []
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text.strip("[]")
        parts = [p.strip().strip("'\"") for p in text.split(",")]
    else:
        parts = re.split(r"[;|,]", text)
    labels = [clean_text(part) for part in parts if clean_text(part)]
    return list(dict.fromkeys(labels))


def require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def normalize_ef_column(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    if "EF" not in work.columns:
        if "Ef" in work.columns:
            work = work.rename(columns={"Ef": "EF"})
        elif "Ef_3" in work.columns:
            work["EF"] = work["Ef_3"]
    if "EF" in work.columns:
        work["EF"] = work["EF"].map(normalize_ef)
    return work


def canonicalize_training_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize known source-column variants without modifying raw CSV files."""
    work = df.copy()
    rename_map = {
        "Ef": "EF",
        "ef": "EF",
        "ss": "Ss",
        "Fire Rating": "FireRating",
        "fire_rating": "FireRating",
        "Pr List": "pr_list",
        "Pr list": "pr_list",
    }
    work = work.rename(columns={source: target for source, target in rename_map.items() if source in work.columns and target not in work.columns})
    work = normalize_ef_column(work)
    return work


def add_raw_geometry_from_log(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    dimension_mapping = {
        "Bounding Box L_log": "Bounding Box L",
        "Bounding Box W_log": "Bounding Box W",
        "Bounding Box H_log": "Bounding Box H",
    }
    for log_col, raw_col in dimension_mapping.items():
        if raw_col not in work.columns and log_col in work.columns:
            values = parse_numeric_series(work[log_col])
            converted = values.copy()
            mask = values < 20
            converted.loc[mask] = np.expm1(values.loc[mask])
            work[raw_col] = converted
    for log_col, raw_col in {
        "Area max_log": "Area max",
        "Area total_log": "Area total",
        "Volume_log": "Volume",
    }.items():
        if raw_col not in work.columns and log_col in work.columns:
            work[raw_col] = parse_numeric_series(work[log_col])
    return work


@dataclass
class FeaturePreprocessor:
    features: list[str]
    categorical_features: list[str]
    numeric_medians: dict[str, float]
    category_maps: dict[str, dict[str, int]]

    @classmethod
    def fit(cls, df: pd.DataFrame, features: list[str], categorical_features: list[str]) -> "FeaturePreprocessor":
        require_columns(df, features)
        categorical = set(categorical_features)
        numeric_medians: dict[str, float] = {}
        category_maps: dict[str, dict[str, int]] = {}
        for column in features:
            if column in categorical:
                values = df[column].astype(str).map(clean_text)
                classes = sorted(values.dropna().unique().tolist())
                category_maps[column] = {value: idx for idx, value in enumerate(classes)}
            else:
                numeric = parse_numeric_series(df[column])
                median = float(numeric.median()) if not numeric.dropna().empty else 0.0
                numeric_medians[column] = median
        return cls(features, categorical_features, numeric_medians, category_maps)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.copy()
        for column in self.features:
            if column not in work.columns:
                work[column] = np.nan
            if column in self.category_maps:
                mapping = self.category_maps[column]
                unknown = len(mapping)
                work[column] = work[column].astype(str).map(clean_text).map(lambda v: mapping.get(v, unknown))
            else:
                median = self.numeric_medians.get(column, 0.0)
                work[column] = parse_numeric_series(work[column]).fillna(median)
        return work[self.features]


def make_log_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    for raw_col, log_col in [
        ("Bounding Box L", "Bounding Box L_log"),
        ("Bounding Box W", "Bounding Box W_log"),
        ("Bounding Box H", "Bounding Box H_log"),
        ("Area max", "Area max_log"),
        ("Area total", "Area total_log"),
        ("Volume", "Volume_log"),
    ]:
        if log_col not in work.columns and raw_col in work.columns:
            raw = parse_numeric_series(work[raw_col]).fillna(0).clip(lower=0)
            work[log_col] = np.log1p(raw)
    return work
