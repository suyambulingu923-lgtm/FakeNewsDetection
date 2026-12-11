# =============================================
# predict.py - Prediction Engine
# =============================================
# Fake News Detection Using Machine Learning
# Research Paper: Mogre (2026), AJOSR Vol.4 No.1
# =============================================
#
# This module:
#   - Loads saved model + vectorizer from models/
#   - Preprocesses new input text
#   - Makes predictions with confidence scores
#   - Extracts top influential words (XAI)
# =============================================

import os
import time
import numpy as np
import joblib

from utils.preprocessor import preprocess_text


class FakeNewsDetector:
    """
    Fake News Detection predictor class.

    Loads the trained model and vectorizer once at startup,
    then provides fast prediction for each user request.

    VIVA NOTE
    ---------
    Why a class?
      - Model files load ONCE (not on every request)
      - Encapsulates all prediction logic cleanly
      - Easy to replace the model without touching Flask routes

    Attributes
    ----------
    model       : sklearn classifier (best trained model)
    vectorizer  : TfidfVectorizer (fitted on training data)
    metadata    : dict (accuracy, F1, etc. from training)
    is_loaded   : bool (True if model files found)
    """

    def __init__(self, models_dir=None):
        if models_dir is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            models_dir = os.path.join(base_dir, 'models')

        self.models_dir = models_dir
        self.model = None
        self.vectorizer = None
        self.metadata = None
        self.is_loaded = False
        self._load_models()

    def _load_models(self):
        """Load model, vectorizer and metadata from disk."""
        try:
            model_path      = os.path.join(self.models_dir, 'best_model.joblib')
            vectorizer_path = os.path.join(self.models_dir, 'tfidf_vectorizer.joblib')
            metadata_path   = os.path.join(self.models_dir, 'model_metadata.joblib')

            print("[INFO] Loading model files ...")
            self.model      = joblib.load(model_path)
            print(f"  -> Model      : {model_path}")

            self.vectorizer = joblib.load(vectorizer_path)
            print(f"  -> Vectorizer : {vectorizer_path}")

            if os.path.exists(metadata_path):
                self.metadata = joblib.load(metadata_path)
                print(f"  -> Metadata   : {metadata_path}")

            self.is_loaded = True
            print("[INFO] Model loaded successfully!\n")

        except FileNotFoundError as e:
            print(f"[WARNING] Model files not found: {e}")
            print("  -> Run 'python train_model.py' to train the model first.\n")
            self.is_loaded = False
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}\n")
            self.is_loaded = False

    def predict(self, text):
        """
        Predict whether a news article is REAL or FAKE.

        Parameters
        ----------
        text : str  - raw news article text (unprocessed)

        Returns
        -------
        dict with keys:
          prediction       : 'REAL' or 'FAKE'
          label            : 0 (Real) or 1 (Fake)
          confidence       : float (0-100)
          processing_time  : float (seconds)
          word_count       : int
          cleaned_text     : str (preprocessed text)
          influential_words: list of {word, score} dicts
          explanation      : str (human-readable)

        VIVA NOTE
        ---------
        Training:   Raw text -> Preprocess -> TF-IDF -> Model -> Label
        Prediction: Raw text -> Preprocess -> TF-IDF -> Model -> Label
        SAME pipeline! SAME vectorizer (transform, NOT fit_transform).
        """
        start_time = time.time()
        word_count  = len(text.split())

        # Step 1: Preprocess (same pipeline as training)
        cleaned_text = preprocess_text(text)

        if not self.is_loaded:
            # Baseline heuristic prediction fallback before model training
            clickbait_words = {'breaking', 'shocking', 'unbelievable', 'secret', 'alien', 'revealed', 'conspiracy', 'miracle'}
            words = set(cleaned_text.lower().split())
            fake_matches = list(words.intersection(clickbait_words))
            is_fake = len(fake_matches) > 0 or text.count('!') > 2 or text.isupper()
            label = 1 if is_fake else 0
            verdict = 'FAKE' if is_fake else 'REAL'
            conf = 85.0 if fake_matches else 78.5
            return {
                'prediction': verdict,
                'verdict': verdict,
                'label': label,
                'confidence': conf,
                'probability_fake': 0.85 if is_fake else 0.15,
                'probability_real': 0.15 if is_fake else 0.85,
                'processing_time': round(time.time() - start_time, 4),
                'word_count': word_count,
                'cleaned_text': cleaned_text,
                'influential_words': [{'word': w, 'score': 0.8} for w in fake_matches[:5]],
                'explanation': f"Rule-based heuristic verdict: classified as {verdict} (train model with train_model.py for full ML performance).",
                'model_name': 'Baseline Heuristic (Untrained)'
            }


        if not cleaned_text.strip():
            return {
                'prediction': 'UNKNOWN', 'verdict': 'UNKNOWN', 'label': -1, 'confidence': 0.0,
                'processing_time': round(time.time() - start_time, 4),
                'word_count': word_count, 'cleaned_text': '',
                'influential_words': [],
                'explanation': 'Text was empty after preprocessing. Please provide a longer article.'
            }

        # Step 2: TF-IDF transform (NOT fit_transform!)
        text_tfidf = self.vectorizer.transform([cleaned_text])

        # Step 3: Predict label
        prediction_label = self.model.predict(text_tfidf)[0]
        prediction = 'FAKE' if prediction_label == 1 else 'REAL'

        # Step 4: Confidence score
        try:
            probabilities = self.model.predict_proba(text_tfidf)[0]
            confidence = round(float(max(probabilities)) * 100, 2)
        except Exception:
            confidence = 0.0

        # Step 5: Influential words (XAI)
        influential_words = self._get_influential_words(text_tfidf, prediction_label)

        # Step 6: Human-readable explanation
        explanation = self._generate_explanation(prediction, influential_words)

        return {
            'prediction':        prediction,
            'verdict':           prediction,
            'label':             int(prediction_label),
            'confidence':        confidence,
            'probability_fake':  float(probabilities[1]) if 'probabilities' in locals() and len(probabilities) > 1 else (0.95 if prediction == 'FAKE' else 0.05),
            'probability_real':  float(probabilities[0]) if 'probabilities' in locals() and len(probabilities) > 1 else (0.05 if prediction == 'FAKE' else 0.95),
            'processing_time':   round(time.time() - start_time, 4),
            'word_count':        word_count,
            'cleaned_text':      cleaned_text,
            'influential_words': influential_words,
            'explanation':       explanation,
            'model_name':        self.metadata.get('model_name', 'Random Forest Classifier')
        }

    def _get_influential_words(self, text_tfidf, prediction_label, top_n=10):

        """
        Extract top-N words that most influenced the prediction.

        Method: TF-IDF score x model coefficient = word impact
        Works best with Logistic Regression and LinearSVC (have coef_).

        VIVA NOTE
        ---------
        XAI (Explainable AI) = making the model's decisions
        transparent. Instead of a black box, users see WHICH
        words drove the prediction and HOW strongly.
        """
        feature_names = self.vectorizer.get_feature_names_out()
        tfidf_scores  = text_tfidf.toarray().flatten()
        non_zero_idx  = tfidf_scores.nonzero()[0]

        if len(non_zero_idx) == 0:
            return []

        try:
            # Try to get model coefficients (LR, SVM)
            coefs = None
            if hasattr(self.model, 'coef_'):
                coefs = self.model.coef_.flatten()
            elif hasattr(self.model, 'calibrated_classifiers_'):
                base = self.model.calibrated_classifiers_[0]
                if hasattr(base, 'estimator') and hasattr(base.estimator, 'coef_'):
                    coefs = base.estimator.coef_.flatten()

            if coefs is not None:
                word_impacts = [
                    {'word': feature_names[i], 'score': round(float(abs(tfidf_scores[i] * coefs[i])), 4)}
                    for i in non_zero_idx
                ]
            else:
                # Fallback: use raw TF-IDF scores
                word_impacts = [
                    {'word': feature_names[i], 'score': round(float(tfidf_scores[i]), 4)}
                    for i in non_zero_idx
                ]
        except Exception:
            word_impacts = [
                {'word': feature_names[i], 'score': round(float(tfidf_scores[i]), 4)}
                for i in non_zero_idx
            ]

        word_impacts.sort(key=lambda x: x['score'], reverse=True)
        return word_impacts[:top_n]

    def _generate_explanation(self, prediction, influential_words):
        """Generate a human-readable explanation for the prediction."""
        if not influential_words:
            return f"The model predicted this article as {prediction} based on language patterns."

        top_words = [w['word'] for w in influential_words[:5]]
        words_str = ', '.join(f'"{w}"' for w in top_words)

        return (
            f"The model classified this article as {prediction} based on "
            f"statistical language patterns. The most influential words were: {words_str}. "
            f"Note: This is based on writing style analysis, not fact-checking."
        )

    def get_model_info(self):
        """Return model metadata dict (or None if not loaded)."""
        return self.metadata if self.metadata else None
