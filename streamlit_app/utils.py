"""Shared preprocessing for the notebook pipeline and the Streamlit app.

Everything here repeats the cleaning and feature steps of the notebook, so a record typed into
the app is turned into exactly the same inputs the model saw during training.
"""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
K_CONFIG = 3000

TEXT_COLS = ["Title", "Attack Type", "Scenario Description", "Tools Used", "Attack Steps", "Target Type",
             "Vulnerability", "MITRE Technique", "Impact", "Detection Method", "Solution"]
NUM_COLS = ["desc_words", "steps_words", "n_steps", "n_tools", "n_mitre",
            "impact_words", "detect_words", "solution_words"]

ALIASES = {"Automotive / CPS": "Automotive / Cyber-Physical Systems", "Network security": "Network Security"}
JOIN_PATTERN = re.compile(r"(?<=[a-z])(?=[A-Z][a-z])")
STEP_PATTERN = re.compile(r"(?:\bStep\s*\d+|(?<![\d.])\d{1,2}[.)]\s)", re.I)
MITRE_PATTERN = re.compile(r"T\d{4}")
TOOL_SPLIT = re.compile(r"[,;/&+|]|\band\b")


def clean_category(value):
    """Keep the text before the arrow, trim it, and merge the alternate spellings."""
    label = str(value).split("→")[0].strip()
    return ALIASES.get(label, label)


def add_separators(text):
    """Put a separator between list items that were glued together (for example 'theftFull database')."""
    return JOIN_PATTERN.sub(". ", text)


def word_count(text):
    return len(text.split())


def build_features(df):
    """Turn records with the text columns into the model input: combined text + 8 log-scaled numbers."""
    data = pd.DataFrame(index=df.index)
    for col in TEXT_COLS:
        data[col] = df[col].fillna("").astype(str) if col in df.columns else ""
    feat = pd.DataFrame({
        "desc_words":     data["Scenario Description"].map(word_count),
        "steps_words":    data["Attack Steps"].map(word_count),
        "n_steps":        data["Attack Steps"].map(lambda s: len(STEP_PATTERN.findall(s))),
        "n_tools":        data["Tools Used"].map(lambda s: len([x for x in TOOL_SPLIT.split(s) if x.strip()])),
        "n_mitre":        data["MITRE Technique"].map(lambda s: len(MITRE_PATTERN.findall(s))),
        "impact_words":   data["Impact"].map(word_count),
        "detect_words":   data["Detection Method"].map(word_count),
        "solution_words": data["Solution"].map(word_count),
    })
    text = data[TEXT_COLS].apply(lambda col: col.map(add_separators)).agg(" ".join, axis=1)
    return pd.concat([text.rename("text"), np.log1p(feat)], axis=1)


TFIDF_KW = dict(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=3,
                max_features=8000, sublinear_tf=True)


def make_model(n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1,
               max_features="sqrt", k=K_CONFIG, use_numeric=True, n_jobs=-1):
    """Same pipeline as the notebook: TF-IDF -> chi-square -> (+ numeric features) -> Random Forest."""
    text_branch = Pipeline([("tfidf", TfidfVectorizer(**TFIDF_KW)), ("chi2", SelectKBest(chi2, k=k))])
    parts = [("text", text_branch, "text")]
    if use_numeric:
        parts.append(("num", "passthrough", NUM_COLS))
    prep = ColumnTransformer(parts, sparse_threshold=1.0)
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                                max_features=max_features, random_state=RANDOM_STATE, n_jobs=n_jobs)
    return Pipeline([("prep", prep), ("rf", rf)])


def predict_records(model, df, top_n=5):
    """Return the predicted category, its confidence and the top-N categories for every record in df."""
    proba = model.predict_proba(build_features(df))
    classes = model.classes_
    order = np.argsort(-proba, axis=1)[:, :top_n]
    return pd.DataFrame({
        "Predicted category": classes[order[:, 0]],
        "Confidence": proba[np.arange(len(proba)), order[:, 0]],
        "Top": [[(classes[j], float(proba[i, j])) for j in order[i]] for i in range(len(proba))],
    }, index=df.index)
