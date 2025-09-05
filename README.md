# AI-Based Email Classifier and Responder

An intelligent email management system that automatically classifies incoming emails and generates draft responses using machine learning.

## Features

- **Email Integration**: Fetch and send emails via Gmail API with OAuth2 authentication
- **Smart Classification**: Categorize emails into spam, urgent, work, personal, finance, and support
- **Draft Generation**: Generate contextual draft responses for support and work emails
- **Interactive UI**: Streamlit-based dashboard for email management
- **Feedback Loop**: Learn from user corrections to improve over time
- **Multiple Models**: Support for both traditional ML (TF-IDF + Logistic Regression) and modern transformers (DistilBERT)

## Project Structure

```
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
└── requirements.txt           # Dependencies
```

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Gmail API Setup

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project or select existing one
3. Enable Gmail API
4. Create OAuth 2.0 credentials
5. Download the credentials JSON file
6. Place it in the project root as `credentials.json`

### 3. Environment Variables

Create a `.env` file in the project root:

```env
GMAIL_CREDENTIALS_FILE=credentials.json
OPENAI_API_KEY=your_openai_key_here  # Optional for advanced response generation
```

### 4. Download spaCy Model

```bash
python -m spacy download en_core_web_sm
```

## Quick Start

1. **Setup the project**
   ```bash
   python setup.py
   ```

2. **Configure Gmail API**
   - Follow the detailed setup guide in `SETUP_GUIDE.md`
   - Add your Gmail API credentials to `credentials.json`

3. **Train the models**
   ```bash
   python train_classifier.py --create-sample
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Test the installation**
   ```bash
   python test_installation.py
   ```

6. **Run the demo**
   ```bash
   python demo.py
   ```

## Usage

### Training the Classifier

```bash
# Create sample data and train both models
python train_classifier.py --create-sample --model both

# Train with your own data
python train_classifier.py --data your_emails.csv --model baseline

# Train specific model
python train_classifier.py --create-sample --model distilbert
```

### Running the Streamlit App

```bash
streamlit run app.py
```

### Single Email Prediction

```bash
# Predict from file
python predict.py --email "path/to/email.txt" --model baseline

# Predict from text
python predict.py --subject "Meeting tomorrow" --body "Can we meet at 2 PM?" --model distilbert

# Generate response
python predict.py --email "path/to/email.txt" --model baseline --generate-response
```

### Batch Prediction

```bash
python predict.py --batch emails.json --model baseline --output results.json
```

## Model Categories

- **spam**: Unwanted promotional or suspicious emails
- **urgent**: Time-sensitive emails requiring immediate attention
- **work**: Professional work-related communications
- **personal**: Personal correspondence
- **finance**: Financial statements, bills, banking communications
- **support**: Customer support or help requests

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

MIT License
