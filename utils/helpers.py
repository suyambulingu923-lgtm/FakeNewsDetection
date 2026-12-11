# =============================================
# utils/helpers.py - Dataset Utilities
# =============================================
# Fake News Detection Using Machine Learning
# Research Paper: Mogre (2026), AJOSR Vol.4 No.1
# =============================================

import os
import pandas as pd
import numpy as np


def load_dataset(dataset_dir):
    """
    Load True.csv and Fake.csv from the dataset directory.

    Parameters
    ----------
    dataset_dir : str  Path to the folder containing True.csv + Fake.csv

    Returns
    -------
    tuple (true_df, fake_df)  Both as pandas DataFrames

    VIVA NOTE
    ---------
    ISOT Dataset (University of Victoria):
      True.csv  -> ~21,417 real news articles from Reuters.com
      Fake.csv  -> ~23,481 fake news from flagged sources
    """
    true_path = os.path.join(dataset_dir, 'True.csv')
    fake_path = os.path.join(dataset_dir, 'Fake.csv')

    if not os.path.exists(true_path):
        raise FileNotFoundError(
            f"True.csv not found at: {true_path}\n"
            "Please place True.csv in the DataSet/ folder."
        )
    if not os.path.exists(fake_path):
        raise FileNotFoundError(
            f"Fake.csv not found at: {fake_path}\n"
            "Please place Fake.csv in the DataSet/ folder."
        )

    print(f"\n[INFO] Loading datasets from: {dataset_dir}")
    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)
    print(f"  -> True.csv: {len(true_df):,} rows, columns: {list(true_df.columns)}")
    print(f"  -> Fake.csv: {len(fake_df):,} rows, columns: {list(fake_df.columns)}")

    return true_df, fake_df


def merge_and_label(true_df, fake_df):
    """
    Merge true and fake DataFrames and assign labels.

    Labels:
      0 = Real News
      1 = Fake News

    Combines 'title' + 'text' into a single 'content' column.
    Shuffles the merged DataFrame to avoid order bias.

    Parameters
    ----------
    true_df : pd.DataFrame  Real news articles
    fake_df : pd.DataFrame  Fake news articles

    Returns
    -------
    pd.DataFrame  Merged DataFrame with 'content' and 'label' columns
    """
    # Add labels
    true_df = true_df.copy()
    fake_df = fake_df.copy()
    true_df['label'] = 0  # Real
    fake_df['label'] = 1  # Fake

    # Combine title + text into 'content'
    for df in [true_df, fake_df]:
        title_col = 'title' if 'title' in df.columns else None
        text_col  = 'text'  if 'text'  in df.columns else None

        if title_col and text_col:
            df['content'] = df[title_col].fillna('') + ' ' + df[text_col].fillna('')
        elif text_col:
            df['content'] = df[text_col].fillna('')
        elif title_col:
            df['content'] = df[title_col].fillna('')
        else:
            # Use first two string columns
            str_cols = df.select_dtypes(include='object').columns.tolist()
            df['content'] = df[str_cols[0]].fillna('') if str_cols else ''

    # Merge and shuffle
    merged = pd.concat([true_df[['content', 'label']],
                        fake_df[['content', 'label']]], ignore_index=True)
    merged = merged.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\n[INFO] Merged dataset: {len(merged):,} articles")
    print(f"  -> Real (label=0): {(merged['label']==0).sum():,}")
    print(f"  -> Fake (label=1): {(merged['label']==1).sum():,}")

    return merged


def clean_dataframe(df):
    """
    Clean the merged DataFrame:
      - Drop rows with null/empty content
      - Drop exact duplicate articles
      - Reset index

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame  Cleaned DataFrame
    """
    before = len(df)

    # Remove null values
    df = df.dropna(subset=['content', 'label'])

    # Remove empty content
    df = df[df['content'].str.strip().str.len() > 10]

    # Remove duplicates
    df = df.drop_duplicates(subset=['content']).reset_index(drop=True)

    after = len(df)
    print(f"\n[INFO] Data cleaning: {before:,} -> {after:,} articles")
    print(f"  -> Removed: {before - after:,} duplicates/empty rows")

    return df


def get_dataset_stats(df):
    """
    Compute basic statistics about the dataset.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    dict  Statistics dictionary
    """
    real_count = (df['label'] == 0).sum()
    fake_count = (df['label'] == 1).sum()
    total      = len(df)

    word_counts = df['content'].str.split().str.len()

    return {
        'total':          total,
        'real_count':     int(real_count),
        'fake_count':     int(fake_count),
        'real_pct':       round(real_count / total * 100, 1),
        'fake_pct':       round(fake_count / total * 100, 1),
        'avg_words':      round(word_counts.mean(), 1),
        'min_words':      int(word_counts.min()),
        'max_words':      int(word_counts.max()),
        'median_words':   round(word_counts.median(), 1)
    }


def print_dataset_summary(stats):
    """Print dataset statistics to console."""
    print(f"\n[INFO] Dataset Summary:")
    print(f"  Total Articles : {stats['total']:,}")
    print(f"  Real News (0)  : {stats['real_count']:,} ({stats['real_pct']}%)")
    print(f"  Fake News (1)  : {stats['fake_count']:,} ({stats['fake_pct']}%)")
    print(f"  Avg Words/Art  : {stats['avg_words']}")
    print(f"  Word Range     : {stats['min_words']} - {stats['max_words']}")
