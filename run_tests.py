"""
run_tests.py — multi-category verification tests
"""
import os
from dotenv import load_dotenv
load_dotenv()

from app import detector, verifier

TESTS = [
    ("POLITICS",       "Narendra Modi is the Prime Minister of India."),
    ("POLITICS FALSE", "Manmohan Singh is the current Prime Minister of India."),
    ("SPORTS",         "Virat Kohli is an Indian cricket player who plays for Team India in Test matches."),
    ("CINEMA",         "Shah Rukh Khan is a Bollywood actor known for his movies in Hindi cinema."),
    ("TECH",           "OpenAI launched ChatGPT which uses artificial intelligence and large language models."),
    ("HEALTH",         "The WHO declared COVID-19 a global pandemic in 2020."),
    ("SCIENCE",        "ISRO launched the Chandrayaan-3 mission to the Moon in 2023."),
    ("FABRICATED",     "Elon Musk has been appointed as the new Chief Minister of Tamil Nadu by the Indian government."),
    ("INSUFFICIENT",   "A man in Chennai found a golden meteorite in his backyard yesterday."),
    ("POLITICS-CM",    "Vijay is the Chief Minister of Tamil Nadu who took oath in 2026."),
]

SEP = "=" * 70

for category, text in TESTS:
    print(f"\n{SEP}")
    print(f"  [{category}]")
    print(f"  Input: {text[:80]}{'…' if len(text)>80 else ''}")
    print(SEP)

    ml   = detector.predict(text)
    ver  = verifier.verify(text)

    ent  = ver.get('entities', {})
    print(f"  Category Detected : {ver.get('category', 'N/A')}")
    print(f"  Persons  : {ent.get('persons', [])}")
    print(f"  Locations: {ent.get('locations', [])}")
    print(f"  Roles    : {ent.get('roles', [])}")
    print(f"  Queries  : {ver.get('queries', [])}")
    print(f"  Claims   : {ver.get('claims', [])[:2]}")
    print()
    print(f"  ML Prediction        : {ml['prediction']}  (conf {ml.get('confidence',0):.1f}%)")
    print(f"  Verification Status  : {ver.get('verdict', 'N/A')}")
    print(f"  Trust Score          : {ver.get('trust_score', 0)}%")
    print(f"  Explanation          : {ver.get('explanation', '')}")
    print(f"  Sources found        : {len(ver.get('sources', []))}")
    print()
    print("  Why this result?")
    for w in ver.get('why_result', []):
        print(f"    {w}")
