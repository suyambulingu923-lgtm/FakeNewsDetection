import sys
import os
import unittest

# Add project root to python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app import app
from services.news_checker import extract_claim_query, clean_text_tokens, calculate_relevance_score

class NewsTruthCheckerTestCase(unittest.TestCase):

    def setUp(self):
        """Set up Flask test client before each test."""
        app.config['TESTING'] = True
        app.config['DEMO_MODE'] = True
        self.client = app.test_client()

    def test_index_route(self):
        """Test GET / returns 200 OK and renders HTML."""
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'News Truth Checker', response.data)

    def test_check_news_empty_text(self):
        """Test POST /api/check-news with empty text returns 400."""
        response = self.client.post('/api/check-news', json={'text': '', 'url': ''})
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertFalse(data['success'])

    def test_check_news_short_text(self):
        """Test POST /api/check-news with too short text returns 400."""
        response = self.client.post('/api/check-news', json={'text': 'Short', 'url': ''})
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertFalse(data['success'])

    def test_check_news_verified_claim(self):
        """Test POST /api/check-news with verified news claim returns RIGHT."""
        claim = "India has won the 2026 Cricket World Cup in a historic final."
        response = self.client.post('/api/check-news', json={'text': claim, 'url': ''})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data['success'])
        self.assertEqual(data['status'], 'RIGHT')
        self.assertIsNotNone(data['source'])
        self.assertIn('url', data['source'])

    def test_check_news_unverified_claim(self):
        """Test POST /api/check-news with unverified news claim returns WRONG."""
        claim = "Secret underground city found beneath Sahara desert built by temporal travelers."
        response = self.client.post('/api/check-news', json={'text': claim, 'url': ''})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data['success'])
        self.assertEqual(data['status'], 'WRONG')
        self.assertIsNone(data['source'])

    def test_extract_claim_query(self):
        """Test rule-based claim extraction removes noise words."""
        input_text = "Breaking news! According to reports, India wins 2026 Cricket World Cup."
        query = extract_claim_query(input_text)
        self.assertNotIn("breaking", query.lower())

    def test_text_similarity_calculation(self):
        """Test token overlap relevance scoring."""
        tokens = clean_text_tokens("India wins 2026 Cricket World Cup")
        title = "India Wins 2026 ICC Cricket World Cup Title"
        desc = "India secured a victory in the Cricket World Cup final."
        score = calculate_relevance_score(tokens, title, desc)
        self.assertGreaterEqual(score, 0.50)

if __name__ == '__main__':
    unittest.main()
