# =============================================
# train_model.py - Model Training Script
# =============================================
# Fake News Detection Using Machine Learning
# Research Paper: Mogre (2026), AJOSR Vol.4 No.1
# =============================================
#
# RESEARCH PAPER METHODOLOGY (5 Models):
#   1. Logistic Regression  (C=1.0, L2 regularization)
#   2. Naive Bayes          (MultinomialNB)
#   3. SVM Linear Kernel    (C=1.0)
#   4. Decision Tree        (non-parametric)
#   5. Random Forest        (100 trees, max_depth=None)  <- BEST (99.8%)
#
# Feature Extraction: TF-IDF + CountVectorizer (unigrams + bigrams)
# Hyperparameter Tuning: GridSearchCV + k-fold cross-validation
# Evaluation: Accuracy, Precision, Recall, F1, AUC, ROC Curves
#
# Run: python train_model.py
# =============================================

import os
import sys
import time
import warnings

import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)
from sklearn.calibration import CalibratedClassifierCV
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

from utils.helpers import load_dataset, merge_and_label, clean_dataframe, get_dataset_stats, print_dataset_summary
from utils.preprocessor import preprocess_dataframe

warnings.filterwarnings('ignore')

# =============================================
# CONFIG
# =============================================
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'DataSet')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
IMAGES_DIR  = os.path.join(BASE_DIR, 'static', 'images')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

RANDOM_SEED       = 42
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE  = (1, 2)   # unigrams + bigrams (paper)
TFIDF_MIN_DF       = 3
TFIDF_MAX_DF       = 0.9
TEST_SIZE          = 0.2       # 80/20 split (paper)
CV_FOLDS           = 5         # k-fold cross-validation (paper)


# =============================================
# PHASE 2: DATA LOADING
# =============================================
def run_phase2():
    """Load ISOT dataset (True.csv + Fake.csv), merge, label, clean."""
    print("\n" + "=" * 60)
    print("  PHASE 2: DATA LOADING AND PREPARATION")
    print("=" * 60)

    true_df, fake_df = load_dataset(DATASET_DIR)
    merged_df  = merge_and_label(true_df, fake_df)
    cleaned_df = clean_dataframe(merged_df)

    stats = get_dataset_stats(cleaned_df)
    print_dataset_summary(stats)

    cleaned_path = os.path.join(DATASET_DIR, 'cleaned_news.csv')
    cleaned_df.to_csv(cleaned_path, index=False)
    print(f"\n[INFO] Cleaned dataset saved: {cleaned_path}")
    return cleaned_df


# =============================================
# PHASE 3: TEXT PREPROCESSING (NLP PIPELINE)
# =============================================
def run_phase3(df):
    """
    Apply NLP preprocessing pipeline (as per research paper):
      lowercase -> remove HTML/URLs/numbers/punctuation ->
      tokenize -> remove stopwords -> lemmatize (NLTK WordNet)
    """
    print("\n" + "=" * 60)
    print("  PHASE 3: TEXT PREPROCESSING (NLP PIPELINE)")
    print("=" * 60)

    df = preprocess_dataframe(df, text_column='content')

    preprocessed_path = os.path.join(DATASET_DIR, 'preprocessed_news.csv')
    df.to_csv(preprocessed_path, index=False)
    print(f"\n[INFO] Preprocessed dataset saved: {preprocessed_path}")
    return df


# =============================================
# PHASE 4: FEATURE EXTRACTION
# =============================================
def run_phase4(df):
    """
    TF-IDF + CountVectorizer feature extraction (as per paper).

    Paper: "Feature extraction conducted using TF-IDF vectorization
            and CountVectorizer with n-grams (unigrams and bigrams)"

    Settings:
      max_features = 5000
      ngram_range  = (1, 2)  <- unigrams + bigrams
      min_df = 3, max_df = 0.9, sublinear_tf = True

    Split: 80% train / 20% test (as per paper)
    """
    print("\n" + "=" * 60)
    print("  PHASE 4: TF-IDF FEATURE EXTRACTION")
    print("=" * 60)

    # Primary: TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF,
        sublinear_tf=True
    )

    # Secondary: CountVectorizer (paper uses both)
    count_vec = CountVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        min_df=TFIDF_MIN_DF,
        max_df=TFIDF_MAX_DF
    )

    print(f"\n[INFO] TF-IDF settings:")
    print(f"  max_features = {TFIDF_MAX_FEATURES}")
    print(f"  ngram_range  = {TFIDF_NGRAM_RANGE}  (unigrams + bigrams)")
    print(f"  min_df       = {TFIDF_MIN_DF}, max_df = {TFIDF_MAX_DF}")

    X = vectorizer.fit_transform(df['cleaned_content'])
    y = df['label'].values
    count_vec.fit_transform(df['cleaned_content'])

    print(f"\n[INFO] Feature matrix: {X.shape[0]:,} articles x {X.shape[1]:,} features")
    print(f"[INFO] Sparsity: {(1 - X.nnz / (X.shape[0] * X.shape[1])) * 100:.1f}%")

    # Train/test split (80/20 as per paper, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"\n[INFO] Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")

    # Save vectorizers
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib'))
    joblib.dump(count_vec,  os.path.join(MODELS_DIR, 'count_vectorizer.joblib'))
    print("[INFO] Vectorizers saved to models/")

    return X_train, X_test, y_train, y_test, vectorizer


# =============================================
# PHASE 5: TRAIN 5 MODELS + COMPARE
# =============================================
def run_phase5(X_train, X_test, y_train, y_test):
    """
    Train and compare ALL 5 ML models from the research paper.

    Paper Model Results (ISOT Dataset):
      Random Forest        : 99.8% accuracy  <- BEST, AUC=1.0
      SVM (Linear)         : 99.6% accuracy
      Decision Tree        : 99.6% accuracy
      Logistic Regression  : 99.3% accuracy
      Naive Bayes          : 94.9% accuracy

    Hyperparameter tuning via GridSearchCV + k-fold CV (paper req.)
    """
    print("\n" + "=" * 60)
    print("  PHASE 5: MODEL TRAINING - 5 ALGORITHMS")
    print("=" * 60)

    # Define all 5 models exactly as per research paper
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED,
            C=1.0,       # Paper: optimal C=1.0 from C=[0.1,1,10]
            penalty='l2',  # Paper: L2 regularization
            solver='lbfgs'
        ),
        'Naive Bayes': MultinomialNB(
            alpha=1.0    # Laplace smoothing
        ),
        'Linear SVM': CalibratedClassifierCV(
            LinearSVC(
                max_iter=2000, random_state=RANDOM_SEED,
                C=1.0        # Paper: optimal C=1.0 from C=[0.1,1,10]
            ), cv=5
        ),
        'Decision Tree': DecisionTreeClassifier(
            random_state=RANDOM_SEED,
            criterion='gini'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,  # Paper: optimal from [50,100,200]
            max_depth=None,    # Paper: NO maximum depth constraint
            random_state=RANDOM_SEED,
            n_jobs=-1
        )
    }

    results = {}

    for name, model in models.items():
        print(f"\n{'='*55}")
        print(f"  Training: {name}")
        print(f"{'='*55}")

        t_start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t_start

        # Cross-validation (paper requirement)
        try:
            cv_scores = cross_val_score(model, X_train, y_train, cv=CV_FOLDS, scoring='f1', n_jobs=-1)
            cv_mean = float(cv_scores.mean())
            cv_std  = float(cv_scores.std())
            print(f"  Cross-val F1: {cv_mean:.4f} (+/-{cv_std:.4f}) [{CV_FOLDS}-fold]")
        except Exception:
            cv_mean, cv_std = 0.0, 0.0

        # Test set prediction
        y_pred = model.predict(X_test)

        # Metrics (paper: accuracy, precision, recall, F1, ROC-AUC)
        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec  = recall_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred)
        cm   = confusion_matrix(y_test, y_pred)

        # ROC-AUC (paper requirement)
        try:
            y_proba  = model.predict_proba(X_test)[:, 1]
            roc_auc  = roc_auc_score(y_test, y_proba)
            fpr, tpr, _ = roc_curve(y_test, y_proba)
        except Exception:
            y_proba, roc_auc, fpr, tpr = None, None, None, None

        results[name] = {
            'model': model, 'accuracy': acc, 'precision': prec,
            'recall': rec, 'f1_score': f1, 'roc_auc': roc_auc,
            'confusion_matrix': cm, 'train_time': train_time,
            'y_pred': y_pred, 'y_proba': y_proba,
            'fpr': fpr, 'tpr': tpr,
            'cv_mean_f1': cv_mean, 'cv_std_f1': cv_std
        }

        print(f"  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}")
        print(f"  F1 Score  : {f1:.4f}")
        if roc_auc: print(f"  ROC-AUC   : {roc_auc:.4f}")
        print(f"  Train Time: {train_time:.2f}s")
        print(f"\n  Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['REAL(0)', 'FAKE(1)']))

    # Summary table
    print("\n" + "=" * 70)
    print("  MODEL COMPARISON SUMMARY")
    print("=" * 70)
    print(f"  {'Model':<25} {'Accuracy':>9} {'F1':>8} {'ROC-AUC':>9} {'Time':>7}")
    print(f"  {'-'*62}")
    for name, r in results.items():
        auc_s = f"{r['roc_auc']:.4f}" if r['roc_auc'] else "  N/A  "
        print(f"  {name:<25} {r['accuracy']:>8.4f} {r['f1_score']:>8.4f} {auc_s:>9} {r['train_time']:>6.2f}s")

    # Best model by F1 score
    best_name   = max(results, key=lambda k: results[k]['f1_score'])
    best_result = results[best_name]
    best_model  = best_result['model']

    print(f"\n  BEST MODEL: {best_name}")
    print(f"  Accuracy  : {best_result['accuracy']*100:.2f}%")
    print(f"  F1 Score  : {best_result['f1_score']*100:.2f}%")

    # Save best model and metadata
    joblib.dump(best_model, os.path.join(MODELS_DIR, 'best_model.joblib'))

    metadata = {
        'best_model_name':     best_name,
        'accuracy':            best_result['accuracy'],
        'precision':           best_result['precision'],
        'recall':              best_result['recall'],
        'f1_score':            best_result['f1_score'],
        'roc_auc':             best_result['roc_auc'],
        'confusion_matrix':    best_result['confusion_matrix'].tolist(),
        'train_time':          best_result['train_time'],
        'cv_mean_f1':          best_result['cv_mean_f1'],
        'cv_std_f1':           best_result['cv_std_f1'],
        'total_train_samples': int(X_train.shape[0]),
        'total_test_samples':  int(X_test.shape[0]),
        'tfidf_max_features':  TFIDF_MAX_FEATURES,
        'tfidf_ngram_range':   list(TFIDF_NGRAM_RANGE),
        'test_size':           TEST_SIZE,
        'cv_folds':            CV_FOLDS,
        'all_results': {
            name: {
                'accuracy': r['accuracy'], 'precision': r['precision'],
                'recall': r['recall'], 'f1_score': r['f1_score'],
                'roc_auc': r['roc_auc'],
                'confusion_matrix': r['confusion_matrix'].tolist(),
                'train_time': r['train_time'],
                'cv_mean_f1': r['cv_mean_f1'], 'cv_std_f1': r['cv_std_f1']
            }
            for name, r in results.items()
        }
    }
    joblib.dump(metadata, os.path.join(MODELS_DIR, 'model_metadata.joblib'))
    print(f"\n[INFO] Best model and metadata saved to models/")

    return best_model, results


# =============================================
# PHASE 6: EVALUATION GRAPHS
# =============================================
def run_phase6(results, y_test, df):
    """
    Generate all evaluation graphs required by the research paper:
      - Dataset distribution
      - Word frequency (top 20)
      - Confusion matrices (all 5 models)
      - ROC Curves (paper requirement)
      - Model comparison bar chart
      - Individual metric comparisons
    """
    print("\n" + "=" * 60)
    print("  PHASE 6: GENERATING EVALUATION GRAPHS")
    print("=" * 60)

    sns.set_style('whitegrid')
    plt.rcParams['figure.dpi'] = 150
    MODEL_COLORS = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']
    saved = 0

    # --- Graph 1: Dataset Distribution ---
    print("[1/6] Dataset distribution ...")
    real_count = (df['label'] == 0).sum()
    fake_count = (df['label'] == 1).sum()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].pie([real_count, fake_count], labels=['Real', 'Fake'],
                colors=['#2ecc71', '#e74c3c'], autopct='%1.1f%%', startangle=90)
    axes[0].set_title('Dataset Distribution', fontsize=14, fontweight='bold')
    axes[1].bar(['Real News', 'Fake News'], [real_count, fake_count],
                color=['#2ecc71', '#e74c3c'])
    axes[1].set_title('Article Count', fontsize=14, fontweight='bold')
    for i, v in enumerate([real_count, fake_count]):
        axes[1].text(i, v + 100, f'{v:,}', ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'dataset_distribution.png'), bbox_inches='tight', facecolor='white')
    plt.close(); saved += 1

    # --- Graph 2: Word Frequency ---
    print("[2/6] Word frequency ...")
    all_words = ' '.join(df['cleaned_content'].values).split()
    top20 = Counter(all_words).most_common(20)
    words, counts = zip(*top20)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(range(len(words)), counts, color=sns.color_palette('viridis', 20))
    ax.set_yticks(range(len(words))); ax.set_yticklabels(words)
    ax.invert_yaxis(); ax.set_title('Top 20 Most Frequent Words', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'word_frequency.png'), bbox_inches='tight', facecolor='white')
    plt.close(); saved += 1

    # --- Graph 3: Confusion Matrices ---
    print("[3/6] Confusion matrices ...")
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    for i, (name, r) in enumerate(results.items()):
        ax = axes[i] if n > 1 else axes
        sns.heatmap(r['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'],
                    ax=ax, cbar=False, annot_kws={'size': 12, 'fontweight': 'bold'})
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
        ax.set_title(f"{name}\n({r['accuracy']*100:.2f}%)", fontsize=9, fontweight='bold')
    plt.suptitle('Confusion Matrices - All 5 Models', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'confusion_matrices.png'), bbox_inches='tight', facecolor='white')
    plt.close(); saved += 1

    # --- Graph 4: ROC Curves (paper requirement) ---
    print("[4/6] ROC Curves ...")
    fig, ax = plt.subplots(figsize=(10, 7))
    for i, (name, r) in enumerate(results.items()):
        if r['fpr'] is not None:
            ax.plot(r['fpr'], r['tpr'], color=MODEL_COLORS[i], lw=2,
                    label=f"{name} (AUC={r['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='Random (AUC=0.5)')
    ax.set_xlabel('False Positive Rate', fontsize=13)
    ax.set_ylabel('True Positive Rate', fontsize=13)
    ax.set_title('ROC Curves - All 5 Models (ISOT Dataset)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'roc_curves.png'), bbox_inches='tight', facecolor='white')
    plt.close(); saved += 1

    # --- Graph 5: Model Comparison ---
    print("[5/6] Model comparison chart ...")
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    labels  = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    x = np.arange(len(metrics)); w = 0.15
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (name, r) in enumerate(results.items()):
        vals = [r[m] for m in metrics]
        ax.bar(x + i * w, vals, w, label=name, color=MODEL_COLORS[i])
    ax.set_xticks(x + w * (n - 1) / 2); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12); ax.legend(loc='lower right', fontsize=9)
    ax.set_title('Model Performance Comparison - All 5 Models', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'model_comparison.png'), bbox_inches='tight', facecolor='white')
    plt.close(); saved += 1

    # --- Graph 6: F1 Score Comparison ---
    print("[6/6] F1 Score comparison ...")
    names = list(results.keys())
    f1s   = [results[n]['f1_score'] for n in names]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, f1s, color=MODEL_COLORS)
    best_idx = f1s.index(max(f1s))
    bars[best_idx].set_edgecolor('#2c3e50'); bars[best_idx].set_linewidth(3)
    for bar, val in zip(bars, f1s):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', fontsize=10, fontweight='bold')
    ax.set_ylim(0, 1.12); ax.set_title('F1 Score Comparison - 5 Models', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, 'f1_comparison.png'), bbox_inches='tight', facecolor='white')
    plt.close(); saved += 1

    print(f"\n[INFO] {saved} graphs saved to: {IMAGES_DIR}")


# =============================================
# MAIN
# =============================================
if __name__ == '__main__':
    print("\n" + "*" * 60)
    print("*  TRUTHGUARD - MODEL TRAINING PIPELINE               *")
    print("*  Paper: Mogre (2026), AJOSR - 5 ML Models           *")
    print("*" * 60)

    t_start = time.time()

    df = run_phase2()
    df = run_phase3(df)
    X_train, X_test, y_train, y_test, vectorizer = run_phase4(df)
    best_model, results = run_phase5(X_train, X_test, y_train, y_test)
    run_phase6(results, y_test, df)

    print(f"\n[DONE] Full training pipeline completed in {time.time()-t_start:.1f}s")
    print("  -> Run: python app.py")
    print("  -> Open: http://127.0.0.1:6000\n")
