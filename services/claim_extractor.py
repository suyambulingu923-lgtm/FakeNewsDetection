"""
services/claim_extractor.py
============================
Generic Claim & Entity Extractor.
Dynamically extracts:
  - Persons
  - Organizations
  - Positions / Titles
  - Locations
  - Events / Actions / Verbs
  - Dates & Numbers
  - Key factual claims (sentences)

Generates 4-5 focused, short search queries (2-5 words each)
without any hardcoded names, places, or topics.
"""

import re
import nltk

# ── NLTK bootstrap ─────────────────────────────────────────────────────────────
_REQUIRED = [
    ('tokenizers/punkt_tab',                  'punkt_tab'),
    ('tokenizers/punkt',                      'punkt'),
    ('taggers/averaged_perceptron_tagger_eng','averaged_perceptron_tagger_eng'),
    ('taggers/averaged_perceptron_tagger',    'averaged_perceptron_tagger'),
    ('chunkers/maxent_ne_chunker_tab',        'maxent_ne_chunker_tab'),
    ('corpora/words',                         'words'),
    ('corpora/stopwords',                     'stopwords'),
]
for _path, _pkg in _REQUIRED:
    try:
        nltk.data.find(_path)
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk import pos_tag, word_tokenize, ne_chunk
from nltk.corpus import stopwords as _sw_corpus
_STOPWORDS = set(_sw_corpus.words('english'))

# ── Constants ──────────────────────────────────────────────────────────────────

_ROLE_KEYWORDS = [
    # Government / Political
    'Prime Minister', 'Chief Minister', 'President', 'Vice President',
    'Governor', 'Minister', 'Secretary', 'Deputy', 'Speaker', 'Mayor',
    'Senator', 'Member of Parliament', 'MP', 'MLA', 'MLC', 'Candidate',
    'Chancellor', 'Premier', 'Ambassador', 'Commissioner', 'Leader',
    # Corporate / Business
    'CEO', 'CFO', 'CTO', 'COO', 'Chairman', 'Director', 'Managing Director',
    'Founder', 'Co-Founder', 'Executive', 'Officer',
    # Sports
    'Captain', 'Coach', 'Manager', 'Selector', 'Referee',
    # Science / Academia
    'Scientist', 'Researcher', 'Professor', 'Doctor',
    # Entertainment
    'Actor', 'Actress', 'Director', 'Producer', 'Singer', 'Musician',
    # Judiciary / Police
    'Judge', 'Justice', 'Chief Justice', 'Inspector', 'Superintendent',
]

_ACTION_VERBS = [
    'remarks', 'slams', 'condemns', 'criticizes', 'announced', 'claims',
    'demands', 'resigns', 'launches', 'appoints', 'wins', 'loses',
    'speech', 'statement', 'bypoll', 'campaign', 'rally', 'protest',
    'investigation', 'arrests', 'charges', 'rejects', 'supports', 'attack',
    'addresses', 'warns', 'accuses', 'promises', 'urges', 'unveils',
]

_KNOWN_LOCATIONS = [
    'Tamil Nadu', 'Andhra Pradesh', 'Uttar Pradesh', 'West Bengal',
    'Madhya Pradesh', 'Himachal Pradesh', 'Arunachal Pradesh', 'Karnataka',
    'Kerala', 'Maharashtra', 'Gujarat', 'Punjab', 'Rajasthan', 'Bihar',
    'New Delhi', 'New York', 'United States', 'United Kingdom',
    'Sri Lanka', 'South Africa', 'Saudi Arabia', 'South Korea',
    'North Korea', 'Hong Kong', 'United Arab Emirates', 'India',
]


def _clean_term(term: str) -> str:
    """Strips punctuation and extra whitespace from term."""
    cleaned = re.sub(r'^[^\w]+|[^\w]+$', '', term.strip())
    return re.sub(r'\s+', ' ', cleaned)


class ClaimExtractor:
    """
    Extracts claims, entities, roles, dates, numbers, category, and
    generates multiple targeted search queries for ANY news input.
    No hardcoded names, parties, or events.
    """

    def is_news_claim(self, text: str) -> tuple[bool, str]:
        """
        Determines whether the input text is actually a news claim, headline, article excerpt,
        or factual report subject to verification.

        Returns: (is_relevant: bool, explanation: str)
        """
        raw = text.strip()
        if not raw or len(raw) < 5:
            return False, "Input text is empty or too short to analyze."

        # Non-news patterns: chit-chat, programming, recipes, math, casual advice
        non_news_patterns = [
            r'^(hi|hello|hey|good morning|good afternoon|good evening|how are you|what\'s up|greetings|who are you|what can you do)\b',
            r'^(write|create|code|generate|build|debug|fix)\s+(a\s+)?(python|javascript|code|script|function|program|app|sql|html|css)\b',
            r'^(def\s+\w+|function\s+\w+|class\s+\w+|import\s+\w+|const\s+\w+|let\s+\w+|var\s+\w+|select\s+\*\s+from)',
            r'^(recipe\s+for|how\s+to\s+(cook|bake|make|prepare|fix|install|drive|tie))\b',
            r'^(tell\s+me\s+a\s+(joke|story|poem)|sing\s+a\s+song|what\s+is\s+your\s+favorite)\b',
            r'^(solve|calculate|eval|what\s+is\s+\d+[\+\-\*/\^])\b',
        ]

        for pat in non_news_patterns:
            if re.search(pat, raw, re.IGNORECASE):
                return False, "The submitted content is casual text, a question, or a request unrelated to news analysis."

        # Extract entities to test for factual coverage indicators
        entities = self.extract_entities(raw)
        has_entities = bool(
            entities.get('persons') or entities.get('locations') or
            entities.get('organizations') or entities.get('roles') or
            entities.get('dates') or entities.get('numbers')
        )

        _news_triggers = re.compile(
            r'\b(news|headline|statement|announced|reported|claims|breaking|official|'
            r'president|prime minister|minister|government|police|court|judge|isro|nasa|'
            r'who|un|cdc|election|vote|bypoll|policy|sanction|war|attack|launch|died|'
            r'killed|arrested|scam|fraud|investigation|study|research|published|discovered|'
            r'hospital|covid|virus|vaccine|sports|match|trophy|actor|movie|box office)\b',
            re.IGNORECASE
        )

        has_news_words = bool(_news_triggers.search(raw))
        words = raw.split()

        # If text is very short (< 12 words) and lacks entities AND lacks news words, classify as non-news
        if len(words) < 12 and not has_entities and not has_news_words:
            return False, "The submitted text does not contain factual news entities, claims, or verifiable event statements."

        return True, ""


    def extract_claims(self, text: str) -> list[str]:
        """Return up to 5 key factual sentences from the text."""
        try:
            sentences = nltk.sent_tokenize(text)
        except Exception:
            sentences = [s.strip() for s in re.split(r'[\.\!\?]\s+', text) if s.strip()]

        factual = []
        _claim_verbs = re.compile(
            r'\b(is|are|was|were|has|have|had|will|said|announced|signed|won|lost|'
            r'appointed|elected|launched|achieved|awarded|died|born|started|ended|'
            r'slams|condemns|criticizes|remarks|claims|attacked|addressed|warned|demanded)\b',
            re.IGNORECASE
        )
        for sent in sentences:
            sent_clean = sent.strip()
            words = sent_clean.split()
            if len(words) >= 4 and _claim_verbs.search(sent_clean):
                factual.append(sent_clean)

        if not factual:
            factual = [s.strip() for s in sentences if len(s.split()) >= 4]

        return factual[:5] if factual else [text[:150].strip()]

    def extract_entities(self, text: str) -> dict:
        """
        Extracts all entity types (PERSON, LOCATION, ORGANIZATION, ROLE,
        ACTION, DATE, NUMBER) from input text dynamically.
        """
        pre_locations = []
        for loc in _KNOWN_LOCATIONS:
            if re.search(r'\b' + re.escape(loc) + r'\b', text, re.IGNORECASE):
                pre_locations.append(loc)

        try:
            tokens   = word_tokenize(text)
            pos_tags = pos_tag(tokens)
            chunks   = ne_chunk(pos_tags)
        except Exception:
            tokens   = re.findall(r'\w+', text)
            pos_tags = [(t, 'NN') for t in tokens]
            chunks   = []

        entities = {'PERSON': [], 'LOCATION': [], 'ORGANIZATION': []}

        for chunk in chunks:
            if hasattr(chunk, 'label'):
                label = chunk.label()
                raw_name = ' '.join(c[0] for c in chunk)
                name = _clean_term(raw_name)
                if not name or len(name) < 2:
                    continue
                if label == 'PERSON' and any(name.lower() == l.lower() for l in pre_locations):
                    if name not in entities['LOCATION']:
                        entities['LOCATION'].append(name)
                    continue
                if label == 'PERSON' and name not in entities['PERSON']:
                    entities['PERSON'].append(name)
                elif label in ('GPE', 'LOCATION', 'GSP') and name not in entities['LOCATION']:
                    entities['LOCATION'].append(name)
                elif label == 'ORGANIZATION' and name not in entities['ORGANIZATION']:
                    entities['ORGANIZATION'].append(name)

        for loc in pre_locations:
            if not any(loc.lower() == existing.lower() for existing in entities['LOCATION']):
                entities['LOCATION'].append(loc)

        # Catch capitalized proper noun sequences (e.g. Vijay, MK Stalin, Sathyabama)
        _role_lower = {r.lower() for r in _ROLE_KEYWORDS}
        # Match capitalized word sequences, avoiding punctuation artifacts
        cap_matches = re.findall(r'\b[A-Z][a-zA-Z0-9]*(?:\s+[A-Z][a-zA-Z0-9]*)*\b', text)
        for seq in cap_matches:
            seq_clean = _clean_term(seq)
            seq_l = seq_clean.lower()
            if not seq_clean or seq_l in _role_lower or seq_l in _STOPWORDS or len(seq_clean) < 3:
                continue
            if any(seq_l == l.lower() for l in pre_locations):
                if not any(seq_l == existing.lower() for existing in entities['LOCATION']):
                    entities['LOCATION'].append(seq_clean)
                continue
            already_p = any(seq_l == p.lower() for p in entities['PERSON'])
            already_l = any(seq_l == l.lower() for l in entities['LOCATION'])
            already_o = any(seq_l == o.lower() for o in entities['ORGANIZATION'])
            if not already_p and not already_l and not already_o:
                # Add capitalized words that look like Proper Names
                words_in_seq = seq_clean.split()
                if len(words_in_seq) <= 3 and not any(w.lower() in {'the', 'a', 'an', 'in', 'on', 'at', 'chief', 'minister', 'leader'} for w in words_in_seq):
                    entities['PERSON'].append(seq_clean)

        # Extract roles
        roles = []
        for kw in _ROLE_KEYWORDS:
            if re.search(r'\b' + re.escape(kw) + r'\b', text, re.IGNORECASE):
                if kw not in roles:
                    roles.append(kw)

        # Extract action words
        actions = []
        for act in _ACTION_VERBS:
            if re.search(r'\b' + re.escape(act) + r'\b', text, re.IGNORECASE):
                if act not in actions:
                    actions.append(act)

        # Clean PERSON list (remove duplicates and role words)
        clean_persons = []
        for p in entities['PERSON']:
            p_clean = _clean_term(p)
            if p_clean and p_clean.lower() not in _role_lower and p_clean not in clean_persons:
                clean_persons.append(p_clean)

        # Deduplicate PERSONS (keep top distinct names)
        entities['PERSON'] = clean_persons[:6]
        entities['LOCATION'] = list(dict.fromkeys([_clean_term(l) for l in entities['LOCATION'] if _clean_term(l)]))[:5]
        entities['ORGANIZATION'] = list(dict.fromkeys([_clean_term(o) for o in entities['ORGANIZATION'] if _clean_term(o)]))[:5]

        # Dates & Numbers
        dates = re.findall(
            r'\b(?:\d{1,2}\s+)?(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|'
            r'Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|'
            r'Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b'
            r'|\b\d{4}\b',
            text
        )
        numbers = re.findall(r'\b\d[\d,]*\.?\d*\s*(?:%|percent|crore|lakh|million|billion|km|kg)?\b', text)

        return {
            'persons':       entities['PERSON'],
            'locations':     entities['LOCATION'],
            'organizations': entities['ORGANIZATION'],
            'roles':         roles,
            'actions':       actions,
            'dates':         list(dict.fromkeys(dates))[:4],
            'numbers':       list(dict.fromkeys(numbers))[:4],
        }

    def generate_search_queries(self, text: str) -> list[str]:
        """
        Builds 4-5 short, highly targeted search queries from extracted entities.
        Queries are 2-5 words each. No hardcoding.
        """
        ent       = self.extract_entities(text)
        persons   = ent.get('persons', [])
        locs      = ent.get('locations', [])
        orgs      = ent.get('organizations', [])
        roles     = ent.get('roles', [])
        actions   = ent.get('actions', [])
        queries   = []

        def _add(q: str):
            clean_q = _clean_term(q)
            words = clean_q.split()
            if clean_q and clean_q not in queries and 2 <= len(words) <= 6:
                queries.append(clean_q)

        # Query 1: Persons + Action + Location (e.g. "Vijay Stalin remarks Dharapuram")
        if len(persons) >= 2 and locs and actions:
            _add(f"{persons[0]} {persons[1]} {actions[0]} {locs[0]}")
        elif len(persons) >= 2 and actions:
            _add(f"{persons[0]} {persons[1]} {actions[0]}")
        elif persons and locs and actions:
            _add(f"{persons[0]} {actions[0]} {locs[0]}")

        # Query 2: Person + Location + Role/Action (e.g. "Vijay Dharapuram candidate remarks")
        if persons and locs:
            r = roles[0] if roles else (actions[0] if actions else "")
            _add(f"{persons[0]} {locs[0]} {r}")

        # Query 3: Person + Org/Role + Location (e.g. "Stalin TVK Dharapuram")
        if len(persons) >= 2 and locs:
            o = orgs[0] if orgs else (actions[0] if actions else "")
            _add(f"{persons[1]} {o} {locs[0]}")
        elif orgs and locs:
            _add(f"{orgs[0]} {locs[0]}")

        # Query 4: Person1 + Person2 or Org
        if len(persons) >= 2:
            _add(f"{persons[0]} {persons[1]}")
        elif persons and orgs:
            _add(f"{persons[0]} {orgs[0]}")
        elif persons and locs:
            _add(f"{persons[0]} {locs[0]}")

        # Query 5: Top non-stopword entity tokens from first factual claim
        claims = self.extract_claims(text)
        if claims:
            words = [
                _clean_term(w) for w in re.findall(r'\b[A-Za-z]{3,}\b', claims[0])
                if w.lower() not in _STOPWORDS and w.lower() not in {'said', 'that', 'with', 'from', 'this', 'have', 'were'}
            ]
            if words:
                _add(' '.join(words[:4]))

        return queries[:5] if queries else [_clean_term(text[:50])]

