"""
Prediction script for single email classification
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

from src.email_processor import EmailProcessor
from src.classifiers.baseline import BaselineEmailClassifier
from src.classifiers.distilbert import DistilBERTEmailClassifier
from src.response_generator import ResponseGenerator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_email_from_file(file_path: str) -> Dict:
    """Load email data from file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Try to parse as JSON first
        try:
            email_data = json.loads(content)
        except json.JSONDecodeError:
            # Treat as plain text
            email_data = {
                'subject': 'Email from file',
                'body': content,
                'sender': 'unknown@example.com'
            }
        
        return email_data
        
    except Exception as e:
        logger.error(f"Error loading email from file: {e}")
        return {}

def create_email_from_text(subject: str, body: str, sender: str = "unknown@example.com") -> Dict:
    """Create email data from text input"""
    return {
        'subject': subject,
        'body': body,
        'sender': sender,
        'id': 'manual_input',
        'thread_id': 'manual_thread',
        'timestamp': '2024-01-15T10:30:00',
        'labels': []
    }

def predict_email(email: Dict, model_type: str = 'baseline', 
                 generate_response: bool = False) -> Dict:
    """Predict category and optionally generate response for an email"""
    
    # Preprocess email
    processor = EmailProcessor()
    processed_email = processor.preprocess_email(email)
    
    # Load and use classifier
    if model_type == 'baseline':
        classifier = BaselineEmailClassifier()
        if not classifier.load_model():
            raise ValueError("Baseline model not found. Train it first.")
        
        category, confidence = classifier.predict(processed_email)
        
    elif model_type == 'distilbert':
        classifier = DistilBERTEmailClassifier()
        if not classifier.load_model():
            raise ValueError("DistilBERT model not found. Train it first.")
        
        category, confidence = classifier.predict(processed_email)
        
    else:
        raise ValueError("Invalid model type. Use 'baseline' or 'distilbert'.")
    
    result = {
        'email_id': processed_email['id'],
        'sender': processed_email['sender'],
        'subject': processed_email['subject'],
        'predicted_category': category,
        'confidence': confidence,
        'model_type': model_type
    }
    
    # Generate response if requested
    if generate_response and category in ['support', 'work']:
        response_generator = ResponseGenerator()
        response = response_generator.generate_response(processed_email, category)
        
        result['suggested_response'] = response
        
        # Validate response
        is_valid, issues = response_generator.validate_response(response)
        result['response_validation'] = {
            'is_valid': is_valid,
            'issues': issues
        }
    
    return result

def batch_predict(emails: List[Dict], model_type: str = 'baseline') -> List[Dict]:
    """Predict categories for multiple emails"""
    
    # Load classifier
    if model_type == 'baseline':
        classifier = BaselineEmailClassifier()
        if not classifier.load_model():
            raise ValueError("Baseline model not found. Train it first.")
    elif model_type == 'distilbert':
        classifier = DistilBERTEmailClassifier()
        if not classifier.load_model():
            raise ValueError("DistilBERT model not found. Train it first.")
    else:
        raise ValueError("Invalid model type. Use 'baseline' or 'distilbert'.")
    
    # Preprocess emails
    processor = EmailProcessor()
    processed_emails = [processor.preprocess_email(email) for email in emails]
    
    # Get predictions
    predictions = classifier.predict_batch(processed_emails)
    
    # Format results
    results = []
    for i, (category, confidence) in enumerate(predictions):
        result = {
            'email_id': processed_emails[i]['id'],
            'sender': processed_emails[i]['sender'],
            'subject': processed_emails[i]['subject'],
            'predicted_category': category,
            'confidence': confidence,
            'model_type': model_type
        }
        results.append(result)
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Predict email categories')
    parser.add_argument('--email', type=str, help='Path to email file (JSON or text)')
    parser.add_argument('--subject', type=str, help='Email subject (for manual input)')
    parser.add_argument('--body', type=str, help='Email body (for manual input)')
    parser.add_argument('--sender', type=str, default='unknown@example.com', 
                       help='Email sender (for manual input)')
    parser.add_argument('--model', type=str, choices=['baseline', 'distilbert'], 
                       default='baseline', help='Model to use for prediction')
    parser.add_argument('--generate-response', action='store_true',
                       help='Generate suggested response for support/work emails')
    parser.add_argument('--batch', type=str, help='Path to batch file with multiple emails (JSON)')
    parser.add_argument('--output', type=str, help='Output file for results (JSON)')
    
    args = parser.parse_args()
    
    # Determine input method
    if args.email:
        email_data = load_email_from_file(args.email)
        if not email_data:
            logger.error("Failed to load email from file")
            return
        
    elif args.subject and args.body:
        email_data = create_email_from_text(args.subject, args.body, args.sender)
        
    elif args.batch:
        try:
            with open(args.batch, 'r') as f:
                emails = json.load(f)
            results = batch_predict(emails, args.model)
            
            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(results, f, indent=2)
            else:
                print(json.dumps(results, indent=2))
            return
            
        except Exception as e:
            logger.error(f"Error processing batch file: {e}")
            return
    
    else:
        logger.error("No input provided. Use --email, --subject/--body, or --batch")
        return
    
    # Make prediction
    try:
        result = predict_email(email_data, args.model, args.generate_response)
        
        # Output results
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(result, f, indent=2)
            logger.info(f"Results saved to {args.output}")
        else:
            print("\n" + "="*50)
            print("EMAIL CLASSIFICATION RESULT")
            print("="*50)
            print(f"Sender: {result['sender']}")
            print(f"Subject: {result['subject']}")
            print(f"Predicted Category: {result['predicted_category']}")
            print(f"Confidence: {result['confidence']:.4f}")
            print(f"Model: {result['model_type']}")
            
            if 'suggested_response' in result:
                print("\n" + "-"*30)
                print("SUGGESTED RESPONSE")
                print("-"*30)
                print(result['suggested_response'])
                
                if 'response_validation' in result:
                    validation = result['response_validation']
                    print(f"\nResponse Valid: {validation['is_valid']}")
                    if validation['issues']:
                        print(f"Issues: {', '.join(validation['issues'])}")
            
            print("="*50)
    
    except Exception as e:
        logger.error(f"Error during prediction: {e}")

if __name__ == "__main__":
    main()
