"""
DistilBERT-based email classifier using HuggingFace Transformers
"""

import logging
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from transformers import (
    DistilBertTokenizer, DistilBertForSequenceClassification,
    TrainingArguments, Trainer, AutoTokenizer, AutoModelForSequenceClassification
)
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset
import joblib

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import DISTILBERT_MODEL_PATH, EMAIL_CATEGORIES

logger = logging.getLogger(__name__)

class EmailDataset(Dataset):
    """PyTorch Dataset for email classification"""
    
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class DistilBERTEmailClassifier:
    """Email classifier using fine-tuned DistilBERT"""
    
    def __init__(self, model_name: str = "distilbert-base-uncased"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.label_encoder = None
        self.is_trained = False
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        logger.info(f"Using device: {self.device}")
    
    def prepare_data(self, emails: List[Dict]) -> Tuple[List[str], List[str]]:
        """Prepare texts and labels from email data"""
        texts = []
        labels = []
        
        for email in emails:
            # Combine subject and cleaned body
            text = f"{email.get('subject', '')} {email.get('cleaned_body', '')}"
            texts.append(text)
            
            # Get label
            label = email.get('category', email.get('label'))
            if label:
                labels.append(label)
        
        return texts, labels
    
    def train(self, emails: List[Dict], validation_split: float = 0.2) -> Dict:
        """Train the DistilBERT classifier"""
        logger.info("Starting DistilBERT training...")
        
        # Prepare data
        texts, labels = self.prepare_data(emails)
        
        if len(texts) == 0:
            raise ValueError("No training data provided")
        
        # Initialize tokenizer and model
        self.tokenizer = DistilBertTokenizer.from_pretrained(self.model_name)
        self.model = DistilBertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=len(EMAIL_CATEGORIES)
        )
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        encoded_labels = self.label_encoder.fit_transform(labels)
        
        # Split data
        from sklearn.model_selection import train_test_split
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, encoded_labels, test_size=validation_split, random_state=42, stratify=encoded_labels
        )
        
        # Create datasets
        train_dataset = EmailDataset(train_texts, train_labels, self.tokenizer)
        val_dataset = EmailDataset(val_texts, val_labels, self.tokenizer)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(DISTILBERT_MODEL_PATH),
            num_train_epochs=3,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir=f'{DISTILBERT_MODEL_PATH}/logs',
            logging_steps=10,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_accuracy",
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
        )
        
        # Train the model
        trainer.train()
        
        # Evaluate on validation set
        eval_results = trainer.evaluate()
        
        # Get predictions for detailed metrics
        predictions = trainer.predict(val_dataset)
        y_pred = np.argmax(predictions.predictions, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(val_labels, y_pred)
        
        # Classification report
        class_names = self.label_encoder.classes_
        report = classification_report(
            val_labels, y_pred,
            target_names=class_names,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(val_labels, y_pred)
        
        self.is_trained = True
        
        # Save model
        self.save_model()
        
        results = {
            'accuracy': accuracy,
            'eval_loss': eval_results['eval_loss'],
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'class_names': class_names.tolist(),
            'n_train_samples': len(train_texts),
            'n_val_samples': len(val_texts)
        }
        
        logger.info(f"Training completed. Accuracy: {accuracy:.4f}")
        return results
    
    def predict(self, email: Dict) -> Tuple[str, float]:
        """Predict category for a single email"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Prepare text
        text = f"{email.get('subject', '')} {email.get('cleaned_body', '')}"
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=512,
            return_tensors='pt'
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        self.model.to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_class = torch.argmax(predictions, dim=-1).item()
            confidence = torch.max(predictions).item()
        
        # Decode label
        category = self.label_encoder.inverse_transform([predicted_class])[0]
        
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
        
        # Create dataset
        dataset = EmailDataset(texts, [0] * len(texts), self.tokenizer)  # Dummy labels
        
        # Initialize trainer for prediction
        trainer = Trainer(
            model=self.model,
            tokenizer=self.tokenizer,
        )
        
        # Get predictions
        predictions = trainer.predict(dataset)
        y_pred = np.argmax(predictions.predictions, axis=1)
        confidences = np.max(predictions.predictions, axis=1)
        
        # Decode labels
        categories = self.label_encoder.inverse_transform(y_pred)
        
        return list(zip(categories, confidences))
    
    def save_model(self):
        """Save the trained model, tokenizer, and label encoder"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Create directory
        DISTILBERT_MODEL_PATH.mkdir(parents=True, exist_ok=True)
        
        # Save model and tokenizer
        self.model.save_pretrained(DISTILBERT_MODEL_PATH)
        self.tokenizer.save_pretrained(DISTILBERT_MODEL_PATH)
        
        # Save label encoder
        encoder_path = DISTILBERT_MODEL_PATH / "label_encoder.pkl"
        joblib.dump(self.label_encoder, encoder_path)
        
        logger.info(f"Model saved to {DISTILBERT_MODEL_PATH}")
    
    def load_model(self):
        """Load a pre-trained model, tokenizer, and label encoder"""
        try:
            # Load model and tokenizer
            self.model = AutoModelForSequenceClassification.from_pretrained(
                DISTILBERT_MODEL_PATH
            )
            self.tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_MODEL_PATH)
            
            # Load label encoder
            encoder_path = DISTILBERT_MODEL_PATH / "label_encoder.pkl"
            self.label_encoder = joblib.load(encoder_path)
            
            self.is_trained = True
            logger.info("DistilBERT model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading DistilBERT model: {e}")
            return False
    
    def evaluate(self, emails: List[Dict]) -> Dict:
        """Evaluate the model on a test set"""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Prepare data
        texts, true_labels = self.prepare_data(emails)
        
        if len(texts) == 0:
            raise ValueError("No test data provided")
        
        # Encode true labels
        encoded_labels = self.label_encoder.transform(true_labels)
        
        # Create dataset
        dataset = EmailDataset(texts, encoded_labels, self.tokenizer)
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            tokenizer=self.tokenizer,
        )
        
        # Get predictions
        predictions = trainer.predict(dataset)
        y_pred = np.argmax(predictions.predictions, axis=1)
        confidences = np.max(predictions.predictions, axis=1)
        
        # Calculate metrics
        accuracy = accuracy_score(encoded_labels, y_pred)
        
        # Classification report
        class_names = self.label_encoder.classes_
        report = classification_report(
            encoded_labels, y_pred,
            target_names=class_names,
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(encoded_labels, y_pred)
        
        results = {
            'accuracy': accuracy,
            'eval_loss': predictions.metrics['eval_loss'],
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'class_names': class_names.tolist(),
            'predictions': y_pred.tolist(),
            'confidences': confidences.tolist(),
            'true_labels': true_labels
        }
        
        return results
