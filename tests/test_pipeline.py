# =============================================
# tests/test_pipeline.py - Automated Test Suite
# =============================================
# Fake News Detection & Trust Verification System
# =============================================

import os
import sys
import unittest

# Add root folder to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.preprocessor import TextPreprocessor, remove_extra_whitespace
from predict import FakeNewsDetector
from services.verification_engine import VerificationEngine
from app import app


class TestNLPPreprocessor(unittest.TestCase):
    """Unit tests for the 7-step NLP preprocessor pipeline."""

    def setUp(self):
        self.preprocessor = TextPreprocessor()

    def test_lowercase_conversion(self):
        text = "BREAKING NEWS ALERT"
        result = self.preprocessor.to_lowercase(text)
        self.assertEqual(result, "breaking news alert")

    def test_url_removal(self):
        text = "Check out http://example.com and https://test.org for updates"
        result = self.preprocessor.remove_urls(text)
        self.assertNotIn("http://example.com", result)
        self.assertNotIn("https://test.org", result)

    def test_html_stripping(self):
        text = "<p>Hello <b>World</b> &amp; welcome</p>"
        result = self.preprocessor.remove_html_tags(text)
        self.assertNotIn("<p>", result)
        self.assertNotIn("<b>", result)
        self.assertNotIn("&amp;", result)

    def test_punctuation_removal(self):
        text = "Hello, world! This is a test... 123?"
        result = remove_extra_whitespace(self.preprocessor.remove_punctuation(text))
        self.assertEqual(result, "Hello world This is a test 123")

    def test_stopword_removal(self):
        tokens = ["this", "is", "a", "fake", "news", "article"]
        filtered = self.preprocessor.remove_stopwords(tokens)
        self.assertNotIn("this", filtered)
        self.assertNotIn("is", filtered)
        self.assertIn("fake", filtered)

    def test_full_pipeline(self):
        text = "<p>BREAKING: Scientists discover <b>ALIEN</b> city at http://space.com!</p>"
        cleaned = self.preprocessor.clean_text(text)
        self.assertIsInstance(cleaned, str)
        self.assertTrue(len(cleaned) > 0)
        self.assertNotIn("http", cleaned)
        self.assertNotIn("<p>", cleaned)


class TestVerificationEngine(unittest.TestCase):
    """Unit tests for the live Verification Engine and trust assessment."""

    def setUp(self):
        self.verifier = VerificationEngine()

    def test_verification_structure(self):
        res = self.verifier.verify("Narendra Modi is the Prime Minister of India.")
        self.assertIn("verdict", res)
        self.assertIn("confidence_level", res)
        self.assertIn("trust_score", res)
        self.assertIn("summary", res)
        self.assertIn("claim_analysis", res)
        self.assertIn("sources", res)
        self.assertIn("final_conclusion", res)
        self.assertIn("analysis_timestamp", res)

    def test_source_validation_details(self):
        res = self.verifier.verify("ISRO launched Chandrayaan-3 mission to the Moon in 2023.")
        sources = res.get("sources", [])
        if sources:
            s = sources[0]
            self.assertIn("publisher", s)
            self.assertIn("url", s)
            self.assertIn("source_type", s)

    def test_standard_category_matching(self):
        res = self.verifier.verify("This is a satirical parody article from onion humor magazine.")
        self.assertIn("verdict", res)


class TestFlaskRoutes(unittest.TestCase):
    """Integration tests for Flask application web routes and REST APIs."""

    def setUp(self):
        self.client = app.test_client()
        self.client.testing = True

    def test_home_page_route(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'News Analyzer', response.data)

    def test_predict_post_route(self):
        response = self.client.post('/api/analyze', json={
            'text': 'Narendra Modi is the Prime Minister of India.'
        })
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data.get('success'))
        self.assertIn('verdict', data)

    def test_rest_api_predict(self):
        response = self.client.post('/api/analyze', json={
            'text': 'ISRO launched Chandrayaan-3 mission to the Moon.'
        })
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data.get('success'))
        self.assertIn('verdict', data)

    def test_rest_api_fact_check(self):
        response = self.client.post('/api/analyze', json={
            'text': 'WHO declared COVID-19 pandemic.'
        })
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data.get('success'))
        self.assertIn('sources', data)

    def test_api_status_route(self):
        response = self.client.get('/api/status')
        self.assertEqual(response.status_code, 200)


if __name__ == '__main__':
    unittest.main()
