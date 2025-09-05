"""
Demo script showing how to use the AI Email Classifier and Responder
"""

import json
import logging
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.email_processor import EmailProcessor
from src.classifiers.baseline import BaselineEmailClassifier
from src.classifiers.distilbert import DistilBERTEmailClassifier
from src.response_generator import ResponseGenerator
from src.feedback_system import FeedbackSystem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_demo_emails():
    """Create sample emails for demonstration"""
    demo_emails = [
        {
            'id': 'demo_001',
            'thread_id': 'thread_001',
            'sender': 'john.doe@company.com',
            'subject': 'Meeting Tomorrow',
            'body': 'Hi, can we schedule a meeting for tomorrow at 2 PM to discuss the project?',
            'category': 'work',
            'timestamp': '2024-01-15T10:30:00',
            'labels': []
        },
        {
            'id': 'demo_002',
            'thread_id': 'thread_002', 
            'sender': 'support@service.com',
            'subject': 'Account Issue',
            'body': 'I am having trouble logging into my account. Can you help me reset my password?',
            'category': 'support',
            'timestamp': '2024-01-15T11:00:00',
            'labels': []
        },
        {
            'id': 'demo_003',
            'thread_id': 'thread_003',
            'sender': 'spam@fake.com',
            'subject': 'You Won $1000!',
            'body': 'Congratulations! You have won $1000! Click here to claim your prize now!',
            'category': 'spam',
            'timestamp': '2024-01-15T12:00:00',
            'labels': []
        },
        {
            'id': 'demo_004',
            'thread_id': 'thread_004',
            'sender': 'billing@bank.com',
            'subject': 'Credit Card Statement',
            'body': 'Your monthly credit card statement is ready. Please review your transactions.',
            'category': 'finance',
            'timestamp': '2024-01-15T13:00:00',
            'labels': []
        },
        {
            'id': 'demo_005',
            'thread_id': 'thread_005',
            'sender': 'jane.smith@example.com',
            'subject': 'How are you?',
            'body': 'Hi! How have you been? I hope you are doing well. Let\'s catch up soon!',
            'category': 'personal',
            'timestamp': '2024-01-15T14:00:00',
            'labels': []
        }
    ]
    
    return demo_emails

def demo_email_processing():
    """Demonstrate email processing"""
    logger.info("📧 Demo: Email Processing")
    
    processor = EmailProcessor()
    
    # Create a sample email
    sample_email = {
        'id': 'demo_001',
        'thread_id': 'thread_001',
        'sender': 'john.doe@company.com',
        'subject': 'Meeting Tomorrow',
        'body': '<p>Hi, can we schedule a <b>meeting</b> for tomorrow at 2 PM?</p><br>Best regards,<br>John',
        'timestamp': '2024-01-15T10:30:00',
        'labels': []
    }
    
    # Process the email
    processed = processor.preprocess_email(sample_email)
    
    logger.info(f"Original body: {sample_email['body']}")
    logger.info(f"Cleaned body: {processed['cleaned_body']}")
    logger.info(f"Entities found: {processed['entities']}")
    
    return processed

def demo_classification():
    """Demonstrate email classification"""
    logger.info("🔍 Demo: Email Classification")
    
    # Create demo emails
    demo_emails = create_demo_emails()
    
    # Process emails
    processor = EmailProcessor()
    processed_emails = [processor.preprocess_email(email) for email in demo_emails]
    
    # Try to load baseline classifier
    try:
        classifier = BaselineEmailClassifier()
        if classifier.load_model():
            logger.info("Using trained baseline model...")
        else:
            logger.info("No trained model found. Training with demo data...")
            classifier.train(processed_emails)
        
        # Classify emails
        for email in processed_emails:
            category, confidence = classifier.predict(email)
            logger.info(f"Email: '{email['subject']}' -> {category} (confidence: {confidence:.3f})")
            
    except Exception as e:
        logger.error(f"Classification demo failed: {e}")
        logger.info("This is expected if no model is trained yet.")

def demo_response_generation():
    """Demonstrate response generation"""
    logger.info("✍️ Demo: Response Generation")
    
    response_generator = ResponseGenerator()
    
    # Create a support email
    support_email = {
        'sender': 'customer@example.com',
        'subject': 'Login Problem',
        'cleaned_body': 'I cannot log into my account. Please help me reset my password.'
    }
    
    # Generate response
    response = response_generator.generate_response(support_email, 'support')
    
    logger.info(f"Original email: {support_email['subject']}")
    logger.info(f"Generated response:\n{response}")
    
    # Validate response
    is_valid, issues = response_generator.validate_response(response)
    logger.info(f"Response valid: {is_valid}")
    if issues:
        logger.info(f"Issues: {issues}")

def demo_feedback_system():
    """Demonstrate feedback system"""
    logger.info("📊 Demo: Feedback System")
    
    feedback_system = FeedbackSystem()
    
    # Create sample feedback
    sample_email = {
        'id': 'demo_001',
        'sender': 'test@example.com',
        'subject': 'Test Email',
        'cleaned_body': 'This is a test email for demonstration.',
        'entities': {'persons': [], 'dates': [], 'organizations': []},
        'category': 'work'
    }
    
    # Log feedback
    feedback_system.log_classification_feedback(
        email_id=sample_email['id'],
        original_category='work',
        predicted_category='work',
        confidence=0.95,
        user_action='accepted'
    )
    
    feedback_system.store_email_data(sample_email)
    
    # Get feedback stats
    stats = feedback_system.get_feedback_stats()
    logger.info(f"Feedback stats: {stats}")

def demo_full_workflow():
    """Demonstrate the complete workflow"""
    logger.info("🚀 Demo: Complete Workflow")
    
    # Create demo emails
    demo_emails = create_demo_emails()
    
    # Process emails
    processor = EmailProcessor()
    processed_emails = [processor.preprocess_email(email) for email in demo_emails]
    
    # Initialize components
    response_generator = ResponseGenerator()
    feedback_system = FeedbackSystem()
    
    # Process each email
    for email in processed_emails:
        logger.info(f"\n--- Processing: {email['subject']} ---")
        
        # Simulate classification (using known category for demo)
        category = email['category']
        confidence = 0.85  # Simulated confidence
        
        logger.info(f"Classified as: {category} (confidence: {confidence})")
        
        # Generate response if needed
        if category in ['support', 'work']:
            response = response_generator.generate_response(email, category)
            logger.info(f"Suggested response: {response[:100]}...")
        
        # Simulate user feedback
        user_action = 'accepted' if category == email['category'] else 'corrected'
        logger.info(f"User action: {user_action}")

def main():
    """Run all demos"""
    logger.info("🎬 Starting AI Email Classifier Demo")
    
    demos = [
        ("Email Processing", demo_email_processing),
        ("Classification", demo_classification),
        ("Response Generation", demo_response_generation),
        ("Feedback System", demo_feedback_system),
        ("Complete Workflow", demo_full_workflow)
    ]
    
    for demo_name, demo_func in demos:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running: {demo_name}")
        logger.info('='*50)
        
        try:
            demo_func()
            logger.info(f"✅ {demo_name} completed successfully")
        except Exception as e:
            logger.error(f"❌ {demo_name} failed: {e}")
    
    logger.info(f"\n{'='*50}")
    logger.info("🎉 Demo completed!")
    logger.info("To use the full system:")
    logger.info("1. Run: python train_classifier.py --create-sample")
    logger.info("2. Run: streamlit run app.py")
    logger.info("3. Open your browser and start classifying emails!")

if __name__ == "__main__":
    main()
