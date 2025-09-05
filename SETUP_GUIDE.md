# Setup Guide for AI Email Classifier and Responder

This guide will help you set up and run the AI Email Classifier and Responder project.

## Prerequisites

- Python 3.9 or higher
- Gmail account with API access
- (Optional) OpenAI API key for advanced response generation

## Quick Start

1. **Clone or download the project**
   ```bash
   cd AI-based-email-classifier-and-responder
   ```

2. **Run the setup script**
   ```bash
   python setup.py
   ```

3. **Configure Gmail API credentials**
   - Go to [Google Cloud Console](https://console.cloud.google.com/)
   - Create a new project or select existing one
   - Enable Gmail API
   - Create OAuth 2.0 credentials
   - Download the credentials JSON file
   - Replace `credentials.json` with your actual credentials

4. **Train the models**
   ```bash
   python train_classifier.py --create-sample
   ```

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

## Detailed Setup Instructions

### 1. Python Environment

Make sure you have Python 3.9 or higher:
```bash
python --version
```

If you need to install Python, download it from [python.org](https://www.python.org/downloads/).

### 2. Install Dependencies

Install all required packages:
```bash
pip install -r requirements.txt
```

### 3. Download spaCy Model

Download the English language model for spaCy:
```bash
python -m spacy download en_core_web_sm
```

### 4. Gmail API Setup

#### Step 1: Create Google Cloud Project
1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Click "New Project" or select an existing project
3. Give your project a name (e.g., "Email Classifier")

#### Step 2: Enable Gmail API
1. In the Google Cloud Console, go to "APIs & Services" > "Library"
2. Search for "Gmail API"
3. Click on it and press "Enable"

#### Step 3: Create Credentials
1. Go to "APIs & Services" > "Credentials"
2. Click "Create Credentials" > "OAuth client ID"
3. Choose "Desktop application"
4. Give it a name (e.g., "Email Classifier Client")
5. Click "Create"
6. Download the JSON file and rename it to `credentials.json`
7. Place it in the project root directory

#### Step 4: Configure OAuth Consent Screen
1. Go to "APIs & Services" > "OAuth consent screen"
2. Choose "External" user type
3. Fill in the required information:
   - App name: "Email Classifier"
   - User support email: your email
   - Developer contact: your email
4. Add your email to test users
5. Save and continue

### 5. Optional: OpenAI API Setup

For advanced response generation:
1. Go to [OpenAI Platform](https://platform.openai.com/)
2. Create an account and get an API key
3. Add the key to your `.env` file:
   ```
   OPENAI_API_KEY=your_api_key_here
   ```

### 6. Train the Models

#### Create Sample Data and Train
```bash
# Create sample data and train both models
python train_classifier.py --create-sample --model both

# Or train specific models
python train_classifier.py --create-sample --model baseline
python train_classifier.py --create-sample --model distilbert
```

#### Train with Your Own Data
If you have your own email data:
```bash
python train_classifier.py --data your_emails.csv --model both
```

Your CSV should have columns: `sender`, `subject`, `body`, `category`

### 7. Run the Application

Start the Streamlit web application:
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage

### 1. Gmail Integration
1. Click "🔐 Authenticate Gmail" in the sidebar
2. Complete the OAuth flow in your browser
3. Click "📥 Fetch Emails" to load your emails

### 2. Email Classification
1. Click "🔍 Classify Emails" to run classification
2. Review the predicted categories and confidence scores
3. Correct any misclassifications using the dropdown menus
4. Click "✅ Accept" or "✏️ Correct" to provide feedback

### 3. Response Generation
1. Click "✍️ Generate Responses" to create draft replies
2. Review and edit the suggested responses
3. Click "📤 Send" to send emails or "✏️ Edit" to modify them

### 4. Analytics
- View classification statistics and distributions
- Monitor model performance and feedback
- Track response acceptance rates

## Command Line Usage

### Single Email Prediction
```bash
# Predict from file
python predict.py --email email.txt --model baseline

# Predict from text
python predict.py --subject "Meeting tomorrow" --body "Can we meet at 2 PM?" --model distilbert

# Generate response
python predict.py --email email.txt --model baseline --generate-response
```

### Batch Prediction
```bash
python predict.py --batch emails.json --model baseline --output results.json
```

## Troubleshooting

### Common Issues

1. **Gmail Authentication Failed**
   - Check that `credentials.json` is in the project root
   - Verify the OAuth consent screen is configured
   - Make sure Gmail API is enabled

2. **Model Not Found Error**
   - Run `python train_classifier.py --create-sample` first
   - Check that model files exist in `data/models/`

3. **spaCy Model Not Found**
   - Run `python -m spacy download en_core_web_sm`
   - Check your Python environment

4. **Import Errors**
   - Make sure all dependencies are installed: `pip install -r requirements.txt`
   - Check your Python path and virtual environment

5. **CUDA/GPU Issues (DistilBERT)**
   - The app will automatically use CPU if CUDA is not available
   - For GPU support, install PyTorch with CUDA: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`

### Getting Help

1. Check the logs in the terminal/console
2. Verify all files are in the correct locations
3. Ensure all dependencies are installed
4. Check the README.md for additional information

## File Structure

```
AI-based-email-classifier-and-responder/
├── src/
│   ├── email_processor.py      # Email fetching and preprocessing
│   ├── classifiers/
│   │   ├── baseline.py         # TF-IDF + Logistic Regression
│   │   └── distilbert.py       # Fine-tuned DistilBERT
│   ├── response_generator.py   # Draft response generation
│   ├── feedback_system.py      # User feedback collection
│   └── evaluation.py           # Model evaluation metrics
├── data/
│   ├── models/                 # Saved trained models
│   ├── feedback/              # User feedback data
│   └── raw/                   # Raw email data
├── config/
│   └── settings.py            # Configuration settings
├── train_classifier.py        # Training script
├── predict.py                 # Single email prediction
├── app.py                     # Streamlit application
├── setup.py                   # Setup script
├── requirements.txt           # Dependencies
└── credentials.json           # Gmail API credentials (you need to add this)
```

## Next Steps

1. **Customize Categories**: Modify `EMAIL_CATEGORIES` in `config/settings.py`
2. **Add More Features**: Extend the response templates or add new classifiers
3. **Deploy**: Consider deploying to cloud platforms like Heroku or AWS
4. **Scale**: Add more sophisticated models or integrate with other email providers

## Support

If you encounter issues:
1. Check this setup guide
2. Review the error messages in the console
3. Ensure all prerequisites are met
4. Verify file permissions and paths
