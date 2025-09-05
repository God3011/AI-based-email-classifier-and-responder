"""
Configuration settings for the AI Email Classifier and Responder
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = DATA_DIR / "models"
FEEDBACK_DIR = DATA_DIR / "feedback"
RAW_DATA_DIR = DATA_DIR / "raw"

# Email categories
EMAIL_CATEGORIES = [
    "spam",
    "urgent", 
    "work",
    "personal",
    "finance",
    "support"
]

# Gmail API settings
GMAIL_CREDENTIALS_FILE = os.getenv("GMAIL_CREDENTIALS_FILE", "credentials.json")
GMAIL_SCOPES = ['https://www.googleapis.com/auth/gmail.readonly', 
                'https://www.googleapis.com/auth/gmail.send']

# Model settings
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_model.pkl"
DISTILBERT_MODEL_PATH = MODELS_DIR / "distilbert_model"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.pkl"

# Database settings
DATABASE_PATH = DATA_DIR / "email_classifier.db"

# Response generation settings
RESPONSE_TEMPLATES = {
    "support": "Hi {name},\n\nThank you for reaching out regarding {topic}. I'll look into this and get back to you by {date}.\n\nBest regards,\n{signature}",
    "work": "Hi {name},\n\nThanks for your email about {topic}. I'll review this and respond with more details soon.\n\nBest,\n{signature}"
}

# Evaluation settings
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2
RANDOM_STATE = 42

# Streamlit settings
PAGE_TITLE = "AI Email Classifier & Responder"
PAGE_ICON = "📧"

# Ensure directories exist
for directory in [DATA_DIR, MODELS_DIR, FEEDBACK_DIR, RAW_DATA_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
