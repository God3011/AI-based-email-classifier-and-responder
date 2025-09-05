"""
Setup script for AI Email Classifier and Responder
"""

import os
import sys
import subprocess
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def run_command(command, description):
    """Run a command and log the result"""
    logger.info(f"Running: {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        logger.info(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ {description} failed: {e}")
        logger.error(f"Error output: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 9):
        logger.error("Python 3.9 or higher is required")
        return False
    logger.info(f"✅ Python {sys.version.split()[0]} is compatible")
    return True

def install_dependencies():
    """Install required dependencies"""
    logger.info("Installing dependencies...")
    return run_command("pip install -r requirements.txt", "Installing Python packages")

def download_spacy_model():
    """Download spaCy English model"""
    logger.info("Downloading spaCy English model...")
    return run_command("python -m spacy download en_core_web_sm", "Downloading spaCy model")

def create_directories():
    """Create necessary directories"""
    logger.info("Creating project directories...")
    directories = [
        "data/models",
        "data/feedback", 
        "data/raw",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"✅ Created directory: {directory}")
    
    return True

def create_sample_credentials():
    """Create sample credentials file"""
    credentials_file = "credentials.json"
    if not os.path.exists(credentials_file):
        sample_credentials = {
            "installed": {
                "client_id": "your_client_id_here",
                "project_id": "your_project_id_here",
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
                "client_secret": "your_client_secret_here",
                "redirect_uris": ["http://localhost"]
            }
        }
        
        import json
        with open(credentials_file, 'w') as f:
            json.dump(sample_credentials, f, indent=2)
        
        logger.info(f"✅ Created sample credentials file: {credentials_file}")
        logger.warning("⚠️  Please replace with your actual Gmail API credentials")
    else:
        logger.info(f"✅ Credentials file already exists: {credentials_file}")
    
    return True

def create_env_file():
    """Create environment file"""
    env_file = ".env"
    if not os.path.exists(env_file):
        env_content = """# Gmail API Configuration
GMAIL_CREDENTIALS_FILE=credentials.json

# OpenAI API (Optional - for advanced response generation)
OPENAI_API_KEY=your_openai_api_key_here

# Database Configuration
DATABASE_PATH=data/email_classifier.db

# Model Configuration
USE_DISTILBERT=true
USE_BASELINE=true
"""
        with open(env_file, 'w') as f:
            f.write(env_content)
        
        logger.info(f"✅ Created environment file: {env_file}")
    else:
        logger.info(f"✅ Environment file already exists: {env_file}")
    
    return True

def run_tests():
    """Run basic tests to verify installation"""
    logger.info("Running basic tests...")
    
    try:
        # Test imports
        from src.email_processor import EmailProcessor
        from src.classifiers.baseline import BaselineEmailClassifier
        from src.classifiers.distilbert import DistilBERTEmailClassifier
        from src.response_generator import ResponseGenerator
        from src.feedback_system import FeedbackSystem
        
        logger.info("✅ All modules imported successfully")
        
        # Test basic functionality
        processor = EmailProcessor()
        logger.info("✅ EmailProcessor initialized")
        
        feedback_system = FeedbackSystem()
        logger.info("✅ FeedbackSystem initialized")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")
        return False

def main():
    """Main setup function"""
    logger.info("🚀 Setting up AI Email Classifier and Responder...")
    
    steps = [
        ("Checking Python version", check_python_version),
        ("Creating directories", create_directories),
        ("Installing dependencies", install_dependencies),
        ("Downloading spaCy model", download_spacy_model),
        ("Creating sample credentials", create_sample_credentials),
        ("Creating environment file", create_env_file),
        ("Running tests", run_tests)
    ]
    
    success_count = 0
    total_steps = len(steps)
    
    for step_name, step_function in steps:
        logger.info(f"\n📋 {step_name}...")
        if step_function():
            success_count += 1
        else:
            logger.error(f"❌ {step_name} failed!")
            break
    
    logger.info(f"\n🎉 Setup completed! {success_count}/{total_steps} steps successful")
    
    if success_count == total_steps:
        logger.info("\n✅ Setup completed successfully!")
        logger.info("\n📝 Next steps:")
        logger.info("1. Replace credentials.json with your Gmail API credentials")
        logger.info("2. (Optional) Add your OpenAI API key to .env file")
        logger.info("3. Run: python train_classifier.py --create-sample")
        logger.info("4. Run: streamlit run app.py")
    else:
        logger.error("\n❌ Setup failed. Please check the errors above and try again.")

if __name__ == "__main__":
    main()
