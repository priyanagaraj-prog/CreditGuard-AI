"""Train / validation / test splitting (stratified-random and chronological)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


@dataclass
class DataSplit:
    name: str
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series

    def summary(self) -> dict:
        out = {"strategy": self.name}
        for part in ("train", "val", "test"):
            y = getattr(self, f"y_{part}")
            out[part] = {"rows": int(len(y)), "fraud": int(y.sum()),
                         "fraud_percentage": float(100 * y.mean()) if len(y) else 0.0}
        return out


def _xy(df: pd.DataFrame):
    return df[config.FEATURE_COLUMNS].copy(), df[config.TARGET_COLUMN].astype(int).copy()


def stratified_split(df: pd.DataFrame, seed: int = config.RANDOM_SEED) -> DataSplit:
    """Random split preserving the fraud ratio in every part (60/20/20)."""
    y = df[config.TARGET_COLUMN]
    rest, test = train_test_split(df, test_size=config.TEST_SIZE, stratify=y, random_state=seed)
    val_fraction = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(rest, test_size=val_fraction,
                                  stratify=rest[config.TARGET_COLUMN], random_state=seed)
    return DataSplit("stratified_random", *_xy(train), *_xy(val), *_xy(test))


def chronological_split(df: pd.DataFrame) -> DataSplit:
    """Past -> future split ordered by Time (60/20/20). No shuffling."""
    ordered = df.sort_values(config.TIME_COLUMN, kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    i_val = int(n * (1 - config.TEST_SIZE - config.VAL_SIZE))
    i_test = int(n * (1 - config.TEST_SIZE))
    return DataSplit("chronological", *_xy(ordered.iloc[:i_val]),
                     *_xy(ordered.iloc[i_val:i_test]), *_xy(ordered.iloc[i_test:]))


def check_fraud_counts(split: DataSplit, minimum: int = config.MIN_FRAUD_PER_SPLIT) -> list[str]:
    """Return a list of problems (empty if every part has enough fraud)."""
    problems = []
    for part in ("train", "val", "test"):
        n = int(getattr(split, f"y_{part}").sum())
        if n < minimum:
            problems.append(f"{split.name}/{part} has only {n} fraud examples (< {minimum})")
    return problems


def assert_enough_fraud(split: DataSplit) -> None:
    problems = check_fraud_counts(split)
    if problems:
        raise ValueError("Insufficient fraud examples: " + "; ".join(problems))
