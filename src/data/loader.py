import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from typing import Tuple


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_and_split(config: dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load dataset and split into train/val/test."""
    df = pd.read_csv(config['data']['data_path'])

    # Map sentiment labels to integers
    df['sentiment'] = df['sentiment'].astype(int)

    random_state = config['data']['random_state']
    test_size = config['data']['test_size']
    val_size = config['data']['val_size']

    train_val, test = train_test_split(df, test_size=test_size,
                                       stratify=df['sentiment'],
                                       random_state=random_state)

    val_ratio = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=val_ratio,
                                   stratify=train_val['sentiment'],
                                   random_state=random_state)

    print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
