"""
Baseline classifier using TF-IDF + Logistic Regression
"""

import pickle
import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import BASELINE_MODEL_PATH, VECTORIZER_PATH, EMAIL_CATEGORIES

logger = logging.getLogger(__name__)

class BaselineEmailClassifier:
    """Baseline email classifier using TF-IDF + Logistic Regression"""
    
    def __init__(self):
        self.vectorizer = None
        self.classifier = None
        self.label_encoder = None
        self.is_trained = False
    
    def prepare_features(self, emails: List[Dict]) -> Tuple[np.ndarray, List[str]]:
        """Prepare features from email data"""
        texts = []
        labels = []
        
        for email in emails:
            # Combine subject and cleaned body for feature extraction
            text = f"{email.get('subject', '')} {email.get('cleaned_body', '')}"
            texts.append(text)
            
            # Get label (assuming it's provided in the email data)
            label = email.get('category', email.get('label'))
            if label:
                labels.append(label)
        
        return np.array(texts), labels
    
    def train(self, emails: List[Dict], test_size: float = 0.2) -> Dict:
        """Train the baseline classifier"""
        logger.info("Starting baseline classifier training...")
        
        # Prepare features
        texts, labels = self.prepare_features(emails)
        
        if len(texts) == 0:
            raise ValueError("No training data provided")
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            texts, encoded_labels, test_size=test_size, random_state=42, stratify=encoded_labels
        )
        
        # Initialize and fit vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        # Initialize and train classifier
        self.classifier = LogisticRegression(
            random_state=42,
            max_iter=1000,
            class_weight='balanced'
        )
        
        self.classifier.fit(X_train_tfidf, y_train)
        
        # Evaluate on test set
        y_pred = self.classifier.predict(X_test_tfidf)
        
        # Calculate metrics
        accuracy = self.classifier.score(X_test_tfidf, y_test)
        
        # Get classification report
        class_names = self.label_encoder.classes_
        report = classification_report(
            y_test, y_pred, 
            target_names=class_names, 
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        self.is_trained = True
        
        # Save model and vectorizer
        self.save_model()
        
        results = {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'class_names': class_names.tolist(),
            'n_train_samples': len(X_train),
            'n_test_samples': len(X_test)
        }
        
        logger.info(f"Training completed. Accuracy: {accuracy:.4f}")
        return results
    
    def predict(self, email: Dict) -> Tuple[str, float]:
        """Predict category for a single email"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Prepare text
        text = f"{email.get('subject', '')} {email.get('cleaned_body', '')}"
        
        # Transform text
        X = self.vectorizer.transform([text])
        
        # Predict
        prediction = self.classifier.predict(X)[0]
        confidence = np.max(self.classifier.predict_proba(X))
        
        # Decode label
        category = self.label_encoder.inverse_transform([prediction])[0]
        
        return category, confidence
    
    def predict_batch(self, emails: List[Dict]) -> List[Tuple[str, float]]:
        """Predict categories for multiple emails"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Prepare texts
        texts = []
        for email in emails:
            text = f"{email.get('subject', '')} {email.get('cleaned_body', '')}"
            texts.append(text)
        
        # Transform texts
        X = self.vectorizer.transform(texts)
        
        # Predict
        predictions = self.classifier.predict(X)
        confidences = np.max(self.classifier.predict_proba(X), axis=1)
        
        # Decode labels
        categories = self.label_encoder.inverse_transform(predictions)
        
        return list(zip(categories, confidences))
    
    def save_model(self):
        """Save the trained model and vectorizer"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Save classifier
        joblib.dump(self.classifier, BASELINE_MODEL_PATH)
        
        # Save vectorizer
        joblib.dump(self.vectorizer, VECTORIZER_PATH)
        
        # Save label encoder
        encoder_path = BASELINE_MODEL_PATH.parent / "label_encoder.pkl"
        joblib.dump(self.label_encoder, encoder_path)
        
        logger.info(f"Model saved to {BASELINE_MODEL_PATH}")
    
    def load_model(self):
        """Load a pre-trained model and vectorizer"""
        try:
            # Load classifier
            self.classifier = joblib.load(BASELINE_MODEL_PATH)
            
            # Load vectorizer
            self.vectorizer = joblib.load(VECTORIZER_PATH)
            
            # Load label encoder
            encoder_path = BASELINE_MODEL_PATH.parent / "label_encoder.pkl"
            self.label_encoder = joblib.load(encoder_path)
            
            self.is_trained = True
            logger.info("Model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def get_feature_importance(self, top_n: int = 20) -> Dict[str, List[Tuple[str, float]]]:
        """Get top features for each class"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        feature_names = self.vectorizer.get_feature_names_out()
        coefficients = self.classifier.coef_
        class_names = self.label_encoder.classes_
        
        feature_importance = {}
        
        for i, class_name in enumerate(class_names):
            # Get coefficients for this class
            class_coef = coefficients[i]
            
            # Get top features (highest absolute coefficients)
            top_indices = np.argsort(np.abs(class_coef))[-top_n:][::-1]
            
            features = []
            for idx in top_indices:
                feature_name = feature_names[idx]
                importance = class_coef[idx]
                features.append((feature_name, importance))
            
            feature_importance[class_name] = features
        
        return feature_importance
    
    def evaluate(self, emails: List[Dict]) -> Dict:
        """Evaluate the model on a test set"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Prepare features
        texts, true_labels = self.prepare_features(emails)
        
        if len(texts) == 0:
            raise ValueError("No test data provided")
        
        # Encode true labels
        encoded_labels = self.label_encoder.transform(true_labels)
        
        # Transform texts
        X = self.vectorizer.transform(texts)
        
        # Predict
        predictions = self.classifier.predict(X)
        confidences = np.max(self.classifier.predict_proba(X), axis=1)
        
        # Calculate metrics
        accuracy = self.classifier.score(X, encoded_labels)
        
        # Classification report
        class_names = self.label_encoder.classes_
        report = classification_report(
            encoded_labels, predictions,
            target_names=class_names,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(encoded_labels, predictions)
        
        results = {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'class_names': class_names.tolist(),
            'predictions': predictions.tolist(),
            'confidences': confidences.tolist(),
            'true_labels': true_labels
        }
        
        return results
