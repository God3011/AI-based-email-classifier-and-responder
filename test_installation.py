"""
Test script to verify installation and basic functionality
"""

import sys
import os
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_imports():
    """Test that all modules can be imported"""
    logger.info("Testing imports...")
    
    try:
        from src.email_processor import EmailProcessor
        logger.info("✅ EmailProcessor imported")
        
        from src.classifiers.baseline import BaselineEmailClassifier
        logger.info("✅ BaselineEmailClassifier imported")
        
        from src.classifiers.distilbert import DistilBERTEmailClassifier
        logger.info("✅ DistilBERTEmailClassifier imported")
        
        from src.response_generator import ResponseGenerator
        logger.info("✅ ResponseGenerator imported")
        
        from src.feedback_system import FeedbackSystem
        logger.info("✅ FeedbackSystem imported")
        
        from src.evaluation import ModelEvaluator
        logger.info("✅ ModelEvaluator imported")
        
        from config.settings import EMAIL_CATEGORIES
        logger.info("✅ Settings imported")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Import failed: {e}")
        return False

def test_basic_functionality():
    """Test basic functionality without external dependencies"""
    logger.info("Testing basic functionality...")
    
    try:
        # Test EmailProcessor
        from src.email_processor import EmailProcessor
        processor = EmailProcessor()
        
        # Test email cleaning
        test_email = {
            'subject': 'Test Email',
            'body': '<p>This is a <b>test</b> email with <a href="#">links</a>.</p>',
            'sender': 'test@example.com'
        }
        
        cleaned = processor.clean_email_body(test_email['body'])
        logger.info(f"✅ Email cleaning works: {len(cleaned)} chars")
        
        # Test ResponseGenerator
        from src.response_generator import ResponseGenerator
        response_gen = ResponseGenerator()
        
        # Test response generation
        response = response_gen.generate_template_response(test_email, 'support')
        logger.info(f"✅ Response generation works: {len(response)} chars")
        
        # Test FeedbackSystem
        from src.feedback_system import FeedbackSystem
        feedback_system = FeedbackSystem()
        logger.info("✅ FeedbackSystem initialized")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Basic functionality test failed: {e}")
        return False

def test_dependencies():
    """Test that required dependencies are available"""
    logger.info("Testing dependencies...")
    
    required_packages = [
        'pandas', 'numpy', 'sklearn', 'transformers', 'torch',
        'streamlit', 'plotly', 'bs4', 'spacy'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            logger.info(f"✅ {package} available")
        except ImportError:
            missing_packages.append(package)
            logger.error(f"❌ {package} missing")
    
    if missing_packages:
        logger.error(f"Missing packages: {missing_packages}")
        return False
    
    return True

def test_spacy_model():
    """Test that spaCy model is available"""
    logger.info("Testing spaCy model...")
    
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        
        # Test basic NLP
        doc = nlp("This is a test sentence.")
        entities = [ent.text for ent in doc.ents]
        logger.info(f"✅ spaCy model works: {len(entities)} entities found")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ spaCy model test failed: {e}")
        logger.error("Run: python -m spacy download en_core_web_sm")
        return False

def test_file_structure():
    """Test that required files and directories exist"""
    logger.info("Testing file structure...")
    
    required_files = [
        'requirements.txt',
        'train_classifier.py',
        'predict.py',
        'app.py',
        'setup.py',
        'config/settings.py',
        'src/email_processor.py',
        'src/classifiers/baseline.py',
        'src/classifiers/distilbert.py',
        'src/response_generator.py',
        'src/feedback_system.py',
        'src/evaluation.py'
    ]
    
    missing_files = []
    
    for file_path in required_files:
        if not Path(file_path).exists():
            missing_files.append(file_path)
            logger.error(f"❌ Missing file: {file_path}")
        else:
            logger.info(f"✅ Found file: {file_path}")
    
    if missing_files:
        logger.error(f"Missing files: {missing_files}")
        return False
    
    return True

def main():
    """Run all tests"""
    logger.info("🧪 Running installation tests...")
    
    tests = [
        ("File Structure", test_file_structure),
        ("Dependencies", test_dependencies),
        ("Imports", test_imports),
        ("Basic Functionality", test_basic_functionality),
        ("spaCy Model", test_spacy_model)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        logger.info(f"\n📋 Testing {test_name}...")
        if test_func():
            passed += 1
            logger.info(f"✅ {test_name} passed")
        else:
            logger.error(f"❌ {test_name} failed")
    
    logger.info(f"\n🎯 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("🎉 All tests passed! Installation is working correctly.")
        logger.info("\nNext steps:")
        logger.info("1. Configure Gmail API credentials")
        logger.info("2. Run: python train_classifier.py --create-sample")
        logger.info("3. Run: streamlit run app.py")
    else:
        logger.error("❌ Some tests failed. Please check the errors above.")
        logger.error("Try running: python setup.py")

if __name__ == "__main__":
    main()
