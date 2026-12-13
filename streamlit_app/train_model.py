"""Train the reference model (configuration B, 300 trees) and save everything the app needs.

Usage:   python train_model.py [path/to/Attack_Dataset.csv] [--trees 100]
It repeats the cleaning and the 80/20 split of the notebook (seed 42).
    --trees 100   configuration A of the paper (light: about 16 MB and 300 MB of memory when loaded)  [default]
    --trees 300   configuration B of the paper (about 48 MB and 800 MB of memory when loaded)
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from utils import RANDOM_STATE, TEXT_COLS, build_features, clean_category, make_model

BASE = Path(__file__).parent


def find_csv(given=None):
    if given:
        return Path(given)
    for folder in (BASE, BASE / "data", BASE.parent):
        for path in folder.glob("Attack_Dataset.csv"):
            return path
    raise FileNotFoundError("Put Attack_Dataset.csv next to train_model.py or pass its path as an argument.")


def load_clean(csv_path):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df["Category"] = df["Category"].map(clean_category)
    cols_wo_id = [c for c in df.columns if c != "ID"]
    df = df.drop_duplicates(subset=cols_wo_id).drop_duplicates(subset="Scenario Description").reset_index(drop=True)
    df[TEXT_COLS] = df[TEXT_COLS].fillna("").astype(str)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", help="path to Attack_Dataset.csv")
    parser.add_argument("--trees", type=int, default=100, help="number of trees (100 = configuration A, 300 = B)")
    args = parser.parse_args()
    csv_path = find_csv(args.csv)
    df = load_clean(csv_path)
    X, y = build_features(df), df["Category"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    print(f"Records after cleaning: {len(df)}   train {len(X_train)}   test {len(X_test)}")

    model = make_model(n_estimators=args.trees).fit(X_train, y_train)
    pred = model.predict(X_test)
    config = {100: "A Baseline", 300: "B More trees"}.get(args.trees, f"{args.trees} trees")
    meta = {
        "trees": args.trees, "config": config,
        "records": int(len(df)), "categories": int(y.nunique()), "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_test, pred, average="macro")),
    }
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in meta.items()})

    (BASE / "model").mkdir(exist_ok=True)
    (BASE / "data").mkdir(exist_ok=True)
    joblib.dump(model, BASE / "model" / "model.joblib", compress=3)
    (BASE / "model" / "meta.json").write_text(json.dumps(meta, indent=1))

    # 10 unseen test records per category: used by the "Load example" button and the sample batch file
    test_records = df.loc[X_test.index, ["ID", "Category"] + TEXT_COLS]
    sample = (test_records.sample(frac=1, random_state=RANDOM_STATE)
              .groupby("Category").head(10).reset_index(drop=True))
    sample.to_csv(BASE / "data" / "sample_records.csv", index=False)
    df["Category"].value_counts().rename_axis("Category").reset_index(name="Records") \
        .to_csv(BASE / "data" / "category_counts.csv", index=False)
    size = (BASE / "model" / "model.joblib").stat().st_size / 1e6
    print(f"Saved model/model.joblib ({size:.0f} MB), data/sample_records.csv, data/category_counts.csv")


if __name__ == "__main__":
    main()
