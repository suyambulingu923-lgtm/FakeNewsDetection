import re
import difflib
from config import Config
from services.news_api import search_third_party_news_api, extract_domain_from_url

# Standard English Stopwords list for rule-based text processing (No ML)
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "hed", "hell", "hes", "her", "here",
    "heres", "hers", "herself", "him", "himself", "his", "how", "hows", "i",
    "id", "ill", "im", "ive", "if", "in", "into", "is", "isn't", "it", "its",
    "itself", "let's", "me", "more", "most", "mustn't", "my", "myself", "no",
    "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "shed", "shell", "shes", "should", "shouldn't", "so", "some", "such", "than",
    "that", "thats", "the", "their", "theirs", "them", "themselves", "then",
    "there", "theres", "these", "they", "theyd", "theyll", "theyre", "theyve",
    "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "wasn't", "we", "wed", "well", "were", "weren't", "what", "whats",
    "when", "whens", "where", "wheres", "which", "while", "who", "whos", "whom",
    "why", "whys", "with", "won't", "would", "wouldn't", "you", "youd", "youll",
    "youre", "youve", "your", "yours", "yourself", "yourselves"
}

NOISE_PHRASES = [
    r"\bbreaking news\b", r"\bbreaking\b", r"\bshocking news\b", r"\bshocking\b",
    r"\baccording to reports\b", r"\breports claim\b", r"\bviral post claims\b",
    r"\bunbelievable\b", r"\bmust read\b", r"\bjust in\b", r"\burgent\b"
]

def clean_text_tokens(text):
    """
    Cleans raw text: removes punctuation, noise words, lowercases, 
    and filters out common English stopwords.
    Returns list of clean tokens.
    """
    if not text:
        return []
    
    lowered = text.lower()
    
    # Remove noise phrases
    for phrase in NOISE_PHRASES:
        lowered = re.sub(phrase, "", lowered)
        
    # Keep alphanumeric characters and spaces
    sanitized = re.sub(r"[^\w\s]", " ", lowered)
    tokens = sanitized.split()
    
    # Filter stopwords and short tokens
    clean_tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return clean_tokens

def extract_claim_query(text, url=None):
    """
    Extracts a concise, effective search query from the submitted news text.
    Uses rule-based processing (no ML).
    """
    if not text:
        return ""
    
    # Clean text
    cleaned_sentence = text.strip()
    
    # Remove leading noise phrases
    for phrase in NOISE_PHRASES:
        cleaned_sentence = re.sub(phrase, "", cleaned_sentence, flags=re.IGNORECASE).strip()
        
    # Take first 2 sentences or first 180 characters for targeted news search
    sentences = re.split(r'(?<=[.!?]) +', cleaned_sentence)
    primary_text = " ".join(sentences[:2]) if sentences else cleaned_sentence
    
    tokens = clean_text_tokens(primary_text)
    
    # Limit query length to top 8 distinct key terms for API search precision
    seen = set()
    unique_keywords = []
    for token in tokens:
        if token not in seen:
            seen.add(token)
            unique_keywords.append(token)
            if len(unique_keywords) >= 8:
                break
                
    query = " ".join(unique_keywords)
    return query if query else primary_text[:120]

def calculate_relevance_score(claim_tokens, article_title, article_desc):
    """
    Calculates a relevance score (0.0 to 1.0) between the submitted claim and an article 
    using keyword token overlap and string sequence matching (no ML).
    """
    if not claim_tokens:
        return 0.0
    
    article_text = f"{article_title} {article_desc}"
    article_tokens = set(clean_text_tokens(article_text))
    
    if not article_tokens:
        return 0.0
    
    claim_set = set(claim_tokens)
    
    # 1. Jaccard Keyword Overlap Ratio
    intersection = claim_set.intersection(article_tokens)
    overlap_score = len(intersection) / float(len(claim_set))
    
    # 2. Title Sequence Matcher Ratio
    title_clean = " ".join(clean_text_tokens(article_title))
    claim_clean = " ".join(claim_tokens)
    seq_score = difflib.SequenceMatcher(None, claim_clean, title_clean).ratio()
    
    # 3. Numeric & Proper Entity Alignment Check (e.g. 2026, 45, specific names)
    claim_numbers = set(re.findall(r'\b\d+\b', claim_clean))
    article_numbers = set(re.findall(r'\b\d+\b', title_clean))
    
    number_bonus = 0.0
    if claim_numbers:
        if claim_numbers.issubset(article_numbers):
            number_bonus = 0.15
        elif not claim_numbers.intersection(article_numbers):
            # Penalty if numbers contradict
            number_bonus = -0.15

    # Combined Relevance Weight
    final_score = (overlap_score * 0.60) + (seq_score * 0.40) + number_bonus
    return max(0.0, min(1.0, final_score))

def is_trusted_domain(domain, trusted_list=None):
    """Checks whether the domain belongs to the configured list of trusted publishers."""
    if not domain:
        return False
    domain_lower = domain.lower()
    
    trusted_domains = trusted_list or Config.TRUSTED_DOMAINS
    for trusted in trusted_domains:
        trusted_lower = trusted.lower()
        if domain_lower == trusted_lower or domain_lower.endswith("." + trusted_lower):
            return True
    return False

def verify_news_claim(text, optional_url=None):
    """
    Core Truth Verification Engine:
    1. Extracts claim search query from input text.
    2. Calls third-party news search API via services/news_api.py.
    3. Evaluates returned news reports for relevance and domain credibility.
    4. Produces outcome: RIGHT or WRONG / NOT VERIFIED.
    """
    if not text or len(text.strip()) < Config.MIN_TEXT_LENGTH:
        return {
            "success": False,
            "error": f"News text must be at least {Config.MIN_TEXT_LENGTH} characters long."
        }
    
    if len(text) > Config.MAX_TEXT_LENGTH:
        return {
            "success": False,
            "error": f"News text exceeds maximum allowed length of {Config.MAX_TEXT_LENGTH} characters."
        }
        
    # 1. Rule-based claim extraction
    search_query = extract_claim_query(text, optional_url)
    claim_tokens = clean_text_tokens(text)
    
    # 2. Call Third-Party News API
    api_response = search_third_party_news_api(search_query, optional_url)
    
    if not api_response.get("success") and not api_response.get("articles"):
        error_msg = api_response.get("error") or "News search service unavailable."
        return {
            "success": True,
            "status": "WRONG",
            "message": f"News could not be verified ({error_msg})",
            "source": None,
            "matched_sources": [],
            "is_demo": api_response.get("is_demo", False),
            "explanation": "No search results could be retrieved from the news API."
        }
        
    articles = api_response.get("articles", [])
    
    if not articles:
        return {
            "success": True,
            "status": "WRONG",
            "message": "News could not be verified",
            "source": None,
            "matched_sources": [],
            "is_demo": api_response.get("is_demo", False),
            "explanation": "No matching news reports were found in available news sources."
        }
        
    # 3. Analyze relevance and source domain credibility for each returned article
    evaluated_articles = []
    
    user_url_domain = extract_domain_from_url(optional_url) if optional_url else ""

    for article in articles:
        domain = article.get("domain", "")
        title = article.get("title", "")
        desc = article.get("description", "")
        url = article.get("url", "")
        
        relevance = calculate_relevance_score(claim_tokens, title, desc)
        trusted = is_trusted_domain(domain)
        
        # If user supplied a URL and domain matches, boost credibility
        if user_url_domain and domain and user_url_domain == domain:
            trusted = True
            relevance = max(relevance, 0.65)
            
        evaluated_articles.append({
            "name": article.get("source_name", domain.capitalize() if domain else "Unknown Source"),
            "title": title,
            "url": url,
            "published_at": article.get("published_at", "") or "Recently",
            "domain": domain,
            "relevance_score": relevance,
            "is_trusted": trusted
        })
        
    # Sort evaluated articles by relevance_score descending
    evaluated_articles.sort(key=lambda x: (x["is_trusted"], x["relevance_score"]), reverse=True)
    
    # 4. Decision Logic:
    # A match is verified (RIGHT) ONLY IF:
    # - Top matched article relevance score >= 0.45 AND source domain is trusted
    best_match = evaluated_articles[0] if evaluated_articles else None
    
    if best_match and best_match["relevance_score"] >= 0.45 and best_match["is_trusted"]:
        # Filter top matching sources (up to 3) that are verified & relevant
        matched_sources = []
        for item in evaluated_articles:
            if item["is_trusted"] and item["relevance_score"] >= 0.35:
                matched_sources.append({
                    "name": item["name"],
                    "title": item["title"],
                    "url": item["url"],
                    "published_at": item["published_at"]
                })
                if len(matched_sources) >= 3:
                    break
                    
        return {
            "success": True,
            "status": "RIGHT",
            "message": "News verified",
            "source": {
                "name": best_match["name"],
                "title": best_match["title"],
                "url": best_match["url"],
                "published_at": best_match["published_at"]
            },
            "matched_sources": matched_sources,
            "is_demo": api_response.get("is_demo", False),
            "explanation": f"Matching report confirmed by recognized news publisher ({best_match['name']})."
        }
        
    elif best_match and best_match["relevance_score"] >= 0.45 and not best_match["is_trusted"]:
        # Article found but source is not in trusted publisher registry
        return {
            "success": True,
            "status": "WRONG",
            "message": "News could not be verified",
            "source": None,
            "matched_sources": [],
            "is_demo": api_response.get("is_demo", False),
            "explanation": "We found related search results, but could not confirm the claim using a sufficiently reliable source."
        }
    else:
        # No relevant match found
        return {
            "success": True,
            "status": "WRONG",
            "message": "News could not be verified",
            "source": None,
            "matched_sources": [],
            "is_demo": api_response.get("is_demo", False),
            "explanation": "No matching news reports were found in available news sources."
        }
