# =============================================
# evaluate.py - Terminal Model Evaluation Script
# =============================================
# Fake News Detection Using Machine Learning
# Research Paper: Mogre (2026), AJOSR Vol.4 No.1
# =============================================
#
# Usage:
#   python evaluate.py
#
# Description:
#   Loads the saved machine learning classifier (models/best_model.joblib)
#   and vectorizer (models/tfidf_vectorizer.joblib), loads the held-out
#   test dataset (20% split, 7,820 samples), computes predictions, and
#   displays key metrics:
#     - Accuracy
#     - Precision (Positive Class = Fake News (1))
#     - Recall (Positive Class = Fake News (1))
#     - F1-Score
#     - ROC-AUC
#     - Labeled Confusion Matrix
#     - Full Classification Report (per-class precision, recall, f1, support)
# =============================================

import os
import sys
import time
import warnings

import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# Paths configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATASET_DIR = os.path.join(BASE_DIR, 'DataSet')

MODEL_PATH = os.path.join(MODELS_DIR, 'best_model.joblib')
VECTORIZER_PATH = os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib')
METADATA_PATH = os.path.join(MODELS_DIR, 'model_metadata.joblib')

PREPROCESSED_CSV = os.path.join(DATASET_DIR, 'preprocessed_news.csv')
CLEANED_CSV = os.path.join(DATASET_DIR, 'cleaned_news.csv')

RANDOM_SEED = 42
TEST_SIZE = 0.2


def load_model_and_vectorizer():
    """Load trained model, TF-IDF vectorizer, and metadata."""
    if not os.path.exists(MODEL_PATH):
        print(f"\n[ERROR] Model file not found at: {MODEL_PATH}")
        print("Please train the model first by running: python train_model.py\n")
        sys.exit(1)

    if not os.path.exists(VECTORIZER_PATH):
        print(f"\n[ERROR] TF-IDF Vectorizer not found at: {VECTORIZER_PATH}")
        print("Please train the model first by running: python train_model.py\n")
        sys.exit(1)

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    metadata = joblib.load(METADATA_PATH) if os.path.exists(METADATA_PATH) else {}

    return model, vectorizer, metadata


def load_evaluation_dataset():
    """
    Load dataset and prepare text & labels.
    Attempts loading from preprocessed_news.csv, cleaned_news.csv, or raw True.csv/Fake.csv.
    """
    df = None

    if os.path.exists(PREPROCESSED_CSV):
        # Primary preprocessed CSV with cleaned_content
        df = pd.read_csv(PREPROCESSED_CSV)
        if 'cleaned_content' not in df.columns or 'label' not in df.columns:
            df = None

    if df is None and os.path.exists(CLEANED_CSV):
        # Fallback cleaned CSV (runs preprocessor)
        from utils.preprocessor import preprocess_dataframe
        raw_df = pd.read_csv(CLEANED_CSV)
        df = preprocess_dataframe(raw_df, text_column='content')

    if df is None:
        # Fallback loading from raw True.csv & Fake.csv
        try:
            from utils.helpers import load_dataset, merge_and_label, clean_dataframe
            from utils.preprocessor import preprocess_dataframe

            true_df, fake_df = load_dataset(DATASET_DIR)
            merged_df = merge_and_label(true_df, fake_df)
            cleaned_df = clean_dataframe(merged_df)
            df = preprocess_dataframe(cleaned_df, text_column='content')
        except Exception as e:
            print(f"\n[ERROR] Unable to load dataset: {e}")
            print("Ensure True.csv and Fake.csv exist in the DataSet/ folder.\n")
            sys.exit(1)

    # Fill NaN values if any remain
    df['cleaned_content'] = df['cleaned_content'].fillna('')
    return df


def main():
    start_time = time.time()
    delimiter = "=" * 70

    print("\n" + delimiter)
    print("                    MODEL EVALUATION REPORT")
    print(delimiter)

    # 1. Load artifacts
    print("[1/4] Loading model and vectorizer...")
    model, vectorizer, metadata = load_model_and_vectorizer()
    model_name = metadata.get('best_model_name', type(model).__name__)
    print(f"      Model File      : {os.path.basename(MODEL_PATH)}")
    print(f"      Algorithm       : {model_name}")
    print(f"      Vectorizer File : {os.path.basename(VECTORIZER_PATH)}")

    # 2. Load dataset
    print("[2/4] Loading dataset and replicating 80/20 train-test split...")
    df = load_evaluation_dataset()
    total_articles = len(df)
    real_count = (df['label'] == 0).sum()
    fake_count = (df['label'] == 1).sum()

    print(f"      Total Articles  : {total_articles:,} (Real: {real_count:,}, Fake: {fake_count:,})")

    # Replicate exact train/test split (80/20, random_state=42, stratified)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df['cleaned_content'],
        df['label'].values,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df['label'].values
    )
    test_samples = len(y_test)
    print(f"      Test Set Size   : {test_samples:,} samples (20% held-out test split)")

    # 3. Vectorize and Predict
    print("[3/4] Vectorizing test text and generating model predictions...")
    X_test_tfidf = vectorizer.transform(X_test_text)
    
    t_pred_start = time.time()
    y_pred = model.predict(X_test_tfidf)
    pred_time = time.time() - t_pred_start

    # Probabilities for ROC-AUC if supported
    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_tfidf)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test_tfidf)

    # 4. Calculate metrics
    print("[4/4] Computing evaluation metrics...")
    acc = accuracy_score(y_test, y_pred)
    prec_binary = precision_score(y_test, y_pred, pos_label=1)
    rec_binary = recall_score(y_test, y_pred, pos_label=1)
    f1_binary = f1_score(y_test, y_pred, pos_label=1)
    
    prec_macro = precision_score(y_test, y_pred, average='macro')
    rec_macro = recall_score(y_test, y_pred, average='macro')
    f1_macro = f1_score(y_test, y_pred, average='macro')

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    auc = roc_auc_score(y_test, y_prob) if y_prob is not None else None
    report_str = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=['Real News (Class 0)', 'Fake News (Class 1)'],
        digits=4
    )

    eval_duration = time.time() - start_time

    # 5. Output formatted results
    print("\n" + delimiter)
    print("                      EVALUATION RESULTS")
    print(delimiter)
    print(f"  Model Evaluated     : {model_name}")
    print(f"  Evaluation Target   : Held-out Test Set ({test_samples:,} articles)")
    print(f"  Positive Class      : Class 1 (Fake News)")
    print("-" * 70)
    print(f"  Accuracy            : {acc * 100:.2f}%  ({acc:.6f})")
    print(f"  Precision (Fake)    : {prec_binary * 100:.2f}%  ({prec_binary:.6f})")
    print(f"  Recall (Fake)       : {rec_binary * 100:.2f}%  ({rec_binary:.6f})")
    print(f"  F1-Score (Fake)     : {f1_binary * 100:.2f}%  ({f1_binary:.6f})")
    if auc is not None:
        print(f"  ROC-AUC Score       : {auc * 100:.2f}%  ({auc:.6f})")
    print("-" * 70)
    print(f"  Macro Avg Precision : {prec_macro * 100:.2f}%")
    print(f"  Macro Avg Recall    : {rec_macro * 100:.2f}%")
    print(f"  Macro Avg F1-Score  : {f1_macro * 100:.2f}%")
    print("-" * 70)

    print("\n  CONFUSION MATRIX:")
    print("                         Predicted Real (0)    Predicted Fake (1)")
    print(f"    Actual Real (0)   :      {cm[0][0]:<17} {cm[0][1]:<17}")
    print(f"    Actual Fake (1)   :      {cm[1][0]:<17} {cm[1][1]:<17}")

    print("\n  DETAILED CLASSIFICATION REPORT:")
    for line in report_str.split('\n'):
        print(f"    {line}")

    print("-" * 70)
    print(f"  Inference Time      : {pred_time * 1000:.2f} ms total ({pred_time / test_samples * 1000:.4f} ms/sample)")
    print(f"  Total Eval Time     : {eval_duration:.2f} seconds")
    print(delimiter)
    print("  Evaluation completed successfully.")
    print(delimiter + "\n")


if __name__ == '__main__':
    main()
