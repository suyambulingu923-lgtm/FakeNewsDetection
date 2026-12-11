# Research Paper Implementation & Methodology Notes

## Research Paper Reference
- **Title:** Fake News Detection Using Machine Learning Models
- **Author:** Sanket Mogre
- **Publication:** African Journal of Advanced Sciences and Research (AJOSR), Vol. 4, Issue 1, 2026
- **ISSN:** 2583-9799

---

## 1. Executive Summary
This project presents an end-to-end web application implementing the methodology proposed in Mogre (2026) for identifying fake news using Natural Language Processing (NLP) and Supervised Machine Learning algorithms. The framework processes textual data through a rigorous 7-stage pipeline and evaluates five classifiers on the ISOT Fake News Dataset.

---

## 2. Dataset Architecture
- **Dataset:** ISOT Fake News Dataset
- **Raw Sources:**
  - `Fake.csv` (~23,481 articles) -> Labeled as `1` (Fake)
  - `True.csv` (~21,417 articles) -> Labeled as `0` (Real)
- **Total Samples:** 44,898 articles
- **Split Ratio:** 80% Training, 20% Testing (Stratified Split)

---

## 3. NLP Preprocessing Pipeline (`utils/preprocessor.py`)
1. **Lowercase Normalization:** Eliminates casing discrepancies (`"Breaking"` -> `"breaking"`).
2. **URL Removal:** Regex stripping of `http://`, `https://`, and `www.` URLs.
3. **HTML Stripping:** Removes XML/HTML markup (`<br>`, `<div>`, `&amp;`).
4. **Punctuation & Noise Elimination:** Removes non-alphanumeric symbols while retaining spaces.
5. **Stopword Filtering:** Excludes NLTK's English stopword vocabulary.
6. **Stemming / Lemmatization:** Reduces words to root tokens via `PorterStemmer` and `WordNetLemmatizer`.
7. **Feature Vectorization:** Transforms processed tokens into a 5,000-feature sparse TF-IDF matrix (`ngram_range=(1,2)`).

---

## 4. Evaluated Machine Learning Models
1. **Logistic Regression (LR):** Baseline linear classifier with $L_2$ regularization.
2. **Passive Aggressive Classifier (PAC):** Margin-based online learning classifier.
3. **Multinomial Naive Bayes (NB):** Probabilistic model assuming conditional independence.
4. **Decision Tree (DT):** Rule-based tree using Gini impurity splitting.
5. **Random Forest (RF):** Ensemble of de-correlated decision trees.

---

## 5. Web Application Architecture
- **Framework:** Flask (Python)
- **Frontend UI:** Responsive HTML5, Bootstrap 5, Custom CSS3 Design System, Vanilla JS
- **Inference Engine:** `predict.py` with fallback rules for zero-vector edge cases.
- **Model Storage:** Joblib compressed `.pkl` files in `models/` directory.
