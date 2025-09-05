"""
Training script for email classifiers
"""

import argparse
import logging
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List

from src.email_processor import EmailProcessor
from src.classifiers.baseline import BaselineEmailClassifier
from src.classifiers.distilbert import DistilBERTEmailClassifier
from src.evaluation import ModelEvaluator
from config.settings import EMAIL_CATEGORIES, MODELS_DIR

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_sample_data(data_path: str) -> List[Dict]:
    """Load sample email data for training"""
    try:
        if data_path.endswith('.csv'):
            df = pd.read_csv(data_path)
            emails = df.to_dict('records')
        elif data_path.endswith('.json'):
            with open(data_path, 'r') as f:
                emails = json.load(f)
        else:
            raise ValueError("Unsupported file format. Use CSV or JSON.")
        
        logger.info(f"Loaded {len(emails)} emails from {data_path}")
        return emails
        
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return []

def create_sample_data(output_path: str, num_samples: int = 100):
    """Create sample training data for demonstration"""
    import random
    
    sample_emails = []
    categories = EMAIL_CATEGORIES
    
    # Sample email templates
    email_templates = {
        'spam': [
            "Congratulations! You've won $1000! Click here to claim your prize!",
            "Limited time offer! 50% off all products! Don't miss out!",
            "You have been selected for our exclusive membership program!"
        ],
        'urgent': [
            "URGENT: Server down, need immediate attention",
            "Critical issue with production system",
            "Emergency: Database backup failed"
        ],
        'work': [
            "Meeting scheduled for tomorrow at 2 PM",
            "Please review the quarterly report",
            "Project deadline approaching, need status update"
        ],
        'personal': [
            "How are you doing? Let's catch up soon",
            "Thanks for the birthday wishes!",
            "Hope you're having a great weekend"
        ],
        'finance': [
            "Your credit card statement is ready",
            "Payment due in 3 days",
            "Account balance alert: Low funds"
        ],
        'support': [
            "I'm having trouble logging into my account",
            "Can you help me reset my password?",
            "I need assistance with the new feature"
        ]
    }
    
    subjects = {
        'spam': ["You've Won!", "Special Offer", "Exclusive Deal"],
        'urgent': ["URGENT", "Critical Issue", "Emergency"],
        'work': ["Meeting", "Report", "Project Update"],
        'personal': ["Hello", "How are you?", "Catch up"],
        'finance': ["Statement", "Payment Due", "Account Alert"],
        'support': ["Help Needed", "Login Issue", "Support Request"]
    }
    
    senders = [
        "john.doe@company.com",
        "jane.smith@example.com", 
        "support@service.com",
        "noreply@spam.com",
        "billing@bank.com",
        "team@workplace.com"
    ]
    
    for i in range(num_samples):
        category = random.choice(categories)
        subject = random.choice(subjects[category])
        body = random.choice(email_templates[category])
        sender = random.choice(senders)
        
        email_data = {
            'id': f'email_{i:04d}',
            'sender': sender,
            'subject': subject,
            'original_body': body,
            'cleaned_body': body,
            'category': category,
            'entities': {'persons': [], 'dates': [], 'organizations': []}
        }
        
        sample_emails.append(email_data)
    
    # Save sample data
    df = pd.DataFrame(sample_emails)
    df.to_csv(output_path, index=False)
    logger.info(f"Created {num_samples} sample emails at {output_path}")

def train_baseline_classifier(emails: List[Dict], test_size: float = 0.2) -> Dict:
    """Train baseline classifier"""
    logger.info("Training baseline classifier...")
    
    classifier = BaselineEmailClassifier()
    results = classifier.train(emails, test_size=test_size)
    
    logger.info(f"Baseline classifier training completed. Accuracy: {results['accuracy']:.4f}")
    return results

def train_distilbert_classifier(emails: List[Dict], validation_split: float = 0.2) -> Dict:
    """Train DistilBERT classifier"""
    logger.info("Training DistilBERT classifier...")
    
    classifier = DistilBERTEmailClassifier()
    results = classifier.train(emails, validation_split=validation_split)
    
    logger.info(f"DistilBERT classifier training completed. Accuracy: {results['accuracy']:.4f}")
    return results

def evaluate_models(emails: List[Dict], test_size: float = 0.2) -> Dict:
    """Evaluate both models on the same test set"""
    from sklearn.model_selection import train_test_split
    import numpy as np
    
    # Split data
    df = pd.DataFrame(emails)
    train_emails, test_emails = train_test_split(emails, test_size=test_size, random_state=42)
    
    # Train both models
    baseline_results = train_baseline_classifier(train_emails, test_size=0.0)
    distilbert_results = train_distilbert_classifier(train_emails, validation_split=0.0)
    
    # Evaluate on test set
    evaluator = ModelEvaluator()
    
    # Prepare test data
    test_texts = []
    test_labels = []
    for email in test_emails:
        text = f"{email.get('subject', '')} {email.get('cleaned_body', '')}"
        test_texts.append(text)
        test_labels.append(email.get('category', ''))
    
    # Load trained models for evaluation
    baseline_classifier = BaselineEmailClassifier()
    baseline_classifier.load_model()
    
    distilbert_classifier = DistilBERTEmailClassifier()
    distilbert_classifier.load_model()
    
    # Get predictions
    baseline_predictions = baseline_classifier.predict_batch(test_emails)
    distilbert_predictions = distilbert_classifier.predict_batch(test_emails)
    
    baseline_preds = [pred[0] for pred in baseline_predictions]
    distilbert_preds = [pred[0] for pred in distilbert_predictions]
    
    # Evaluate
    baseline_eval = evaluator.evaluate_classifier(test_labels, baseline_preds)
    distilbert_eval = evaluator.evaluate_classifier(test_labels, distilbert_preds)
    
    # Compare models
    model_results = {
        'baseline': baseline_eval,
        'distilbert': distilbert_eval
    }
    
    comparison_df = evaluator.compare_models(model_results)
    
    results = {
        'baseline_results': baseline_eval,
        'distilbert_results': distilbert_eval,
        'model_comparison': comparison_df.to_dict('records'),
        'test_size': len(test_emails),
        'train_size': len(train_emails)
    }
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Train email classifiers')
    parser.add_argument('--data', type=str, help='Path to training data (CSV or JSON)')
    parser.add_argument('--model', type=str, choices=['baseline', 'distilbert', 'both'], 
                       default='both', help='Which model to train')
    parser.add_argument('--test-size', type=float, default=0.2, 
                       help='Test set size (default: 0.2)')
    parser.add_argument('--create-sample', action='store_true', 
                       help='Create sample training data')
    parser.add_argument('--num-samples', type=int, default=100, 
                       help='Number of sample emails to create')
    parser.add_argument('--output', type=str, default='training_results.json',
                       help='Output file for results')
    
    args = parser.parse_args()
    
    # Create sample data if requested
    if args.create_sample:
        sample_path = 'sample_emails.csv'
        create_sample_data(sample_path, args.num_samples)
        args.data = sample_path
    
    # Load data
    if not args.data:
        logger.error("No data provided. Use --data or --create-sample")
        return
    
    emails = load_sample_data(args.data)
    if not emails:
        logger.error("No emails loaded. Check your data file.")
        return
    
    # Train models
    results = {}
    
    if args.model in ['baseline', 'both']:
        logger.info("Training baseline classifier...")
        baseline_results = train_baseline_classifier(emails, args.test_size)
        results['baseline'] = baseline_results
    
    if args.model in ['distilbert', 'both']:
        logger.info("Training DistilBERT classifier...")
        distilbert_results = train_distilbert_classifier(emails, args.test_size)
        results['distilbert'] = distilbert_results
    
    if args.model == 'both':
        logger.info("Evaluating both models...")
        evaluation_results = evaluate_models(emails, args.test_size)
        results['evaluation'] = evaluation_results
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Training completed. Results saved to {args.output}")
    
    # Print summary
    if 'baseline' in results:
        print(f"\nBaseline Classifier - Accuracy: {results['baseline']['accuracy']:.4f}")
    
    if 'distilbert' in results:
        print(f"DistilBERT Classifier - Accuracy: {results['distilbert']['accuracy']:.4f}")
    
    if 'evaluation' in results:
        print("\nModel Comparison:")
        comparison_df = pd.DataFrame(results['evaluation']['model_comparison'])
        print(comparison_df.to_string(index=False))

if __name__ == "__main__":
    main()
