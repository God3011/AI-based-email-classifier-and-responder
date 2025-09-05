"""
Email processing module for fetching, cleaning, and preprocessing emails
"""

import re
import base64
import email
import os
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import logging

import pandas as pd
from bs4 import BeautifulSoup
import spacy
from googleapiclient.discovery import build
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import GMAIL_CREDENTIALS_FILE, GMAIL_SCOPES, EMAIL_CATEGORIES

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmailProcessor:
    """Handles email fetching, cleaning, and preprocessing"""
    
    def __init__(self):
        self.service = None
        self.nlp = None
        self._load_spacy_model()
    
    def _load_spacy_model(self):
        """Load spaCy model for NLP processing"""
        try:
            self.nlp = spacy.load("en_core_web_sm")
            logger.info("spaCy model loaded successfully")
        except OSError:
            logger.warning("spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            self.nlp = None
    
    def authenticate_gmail(self) -> bool:
        """Authenticate with Gmail API using OAuth2"""
        try:
            creds = None
            token_file = 'token.json'
            
            # Load existing token
            if os.path.exists(token_file):
                creds = Credentials.from_authorized_user_file(token_file, GMAIL_SCOPES)
            
            # If no valid credentials, get new ones
            if not creds or not creds.valid:
                if creds and creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    flow = InstalledAppFlow.from_client_secrets_file(
                        GMAIL_CREDENTIALS_FILE, GMAIL_SCOPES)
                    creds = flow.run_local_server(port=8080)
                
                # Save credentials for next run
                with open(token_file, 'w') as token:
                    token.write(creds.to_json())
            
            self.service = build('gmail', 'v1', credentials=creds)
            logger.info("Gmail API authenticated successfully")
            return True
            
        except Exception as e:
            logger.error(f"Gmail authentication failed: {e}")
            return False
    
    def fetch_emails(self, max_results: int = 10, query: str = "is:unread") -> List[Dict]:
        """Fetch emails from Gmail"""
        if not self.service:
            if not self.authenticate_gmail():
                raise Exception("Failed to authenticate with Gmail API")
        
        try:
            results = self.service.users().messages().list(
                userId='me', maxResults=max_results, q=query).execute()
            messages = results.get('messages', [])
            
            emails = []
            for message in messages:
                email_data = self._get_email_details(message['id'])
                if email_data:
                    emails.append(email_data)
            
            logger.info(f"Fetched {len(emails)} emails")
            return emails
            
        except Exception as e:
            logger.error(f"Error fetching emails: {e}")
            return []
    
    def _get_email_details(self, message_id: str) -> Optional[Dict]:
        """Get detailed information about a specific email"""
        try:
            message = self.service.users().messages().get(
                userId='me', id=message_id, format='full').execute()
            
            headers = message['payload'].get('headers', [])
            
            # Extract basic information
            email_data = {
                'id': message_id,
                'thread_id': message.get('threadId'),
                'timestamp': datetime.fromtimestamp(
                    int(message['internalDate']) / 1000
                ).isoformat(),
                'sender': '',
                'subject': '',
                'body': '',
                'labels': message.get('labelIds', [])
            }
            
            # Extract headers
            for header in headers:
                name = header['name'].lower()
                if name == 'from':
                    email_data['sender'] = header['value']
                elif name == 'subject':
                    email_data['subject'] = header['value']
            
            # Extract body
            email_data['body'] = self._extract_email_body(message['payload'])
            
            return email_data
            
        except Exception as e:
            logger.error(f"Error getting email details for {message_id}: {e}")
            return None
    
    def _extract_email_body(self, payload: Dict) -> str:
        """Extract email body from Gmail API payload"""
        body = ""
        
        if 'parts' in payload:
            for part in payload['parts']:
                if part['mimeType'] == 'text/plain':
                    data = part['body']['data']
                    body += base64.urlsafe_b64decode(data).decode('utf-8')
                elif part['mimeType'] == 'text/html':
                    data = part['body']['data']
                    html_content = base64.urlsafe_b64decode(data).decode('utf-8')
                    body += self._html_to_text(html_content)
        else:
            if payload['mimeType'] == 'text/plain':
                data = payload['body']['data']
                body = base64.urlsafe_b64decode(data).decode('utf-8')
            elif payload['mimeType'] == 'text/html':
                data = payload['body']['data']
                html_content = base64.urlsafe_b64decode(data).decode('utf-8')
                body = self._html_to_text(html_content)
        
        return body
    
    def _html_to_text(self, html_content: str) -> str:
        """Convert HTML content to plain text"""
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text and clean up
        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text
    
    def clean_email_body(self, body: str) -> str:
        """Clean email body by removing signatures, quoted text, etc."""
        if not body:
            return ""
        
        # Remove email signatures (common patterns)
        signature_patterns = [
            r'--\s*\n.*',  # Traditional signature separator
            r'Sent from my.*',  # Mobile signatures
            r'Get Outlook for.*',  # Outlook signatures
            r'This email was sent from.*',  # Various email clients
        ]
        
        for pattern in signature_patterns:
            body = re.sub(pattern, '', body, flags=re.IGNORECASE | re.DOTALL)
        
        # Remove quoted text (lines starting with >)
        lines = body.split('\n')
        cleaned_lines = []
        in_quoted_section = False
        
        for line in lines:
            if line.strip().startswith('>'):
                if not in_quoted_section:
                    in_quoted_section = True
                continue
            elif in_quoted_section and line.strip() == '':
                in_quoted_section = False
                continue
            elif not in_quoted_section:
                cleaned_lines.append(line)
        
        body = '\n'.join(cleaned_lines)
        
        # Remove excessive whitespace
        body = re.sub(r'\s+', ' ', body).strip()
        
        return body
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract named entities using spaCy"""
        if not self.nlp or not text:
            return {"persons": [], "dates": [], "organizations": []}
        
        doc = self.nlp(text)
        entities = {
            "persons": [],
            "dates": [],
            "organizations": []
        }
        
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                entities["persons"].append(ent.text)
            elif ent.label_ == "DATE":
                entities["dates"].append(ent.text)
            elif ent.label_ == "ORG":
                entities["organizations"].append(ent.text)
        
        return entities
    
    def preprocess_email(self, email_data: Dict) -> Dict:
        """Complete preprocessing pipeline for an email"""
        # Clean the body
        cleaned_body = self.clean_email_body(email_data['body'])
        
        # Extract entities
        entities = self.extract_entities(cleaned_body)
        
        # Create processed email data
        processed = {
            'id': email_data['id'],
            'thread_id': email_data['thread_id'],
            'timestamp': email_data['timestamp'],
            'sender': email_data['sender'],
            'subject': email_data['subject'],
            'original_body': email_data['body'],
            'cleaned_body': cleaned_body,
            'entities': entities,
            'labels': email_data['labels']
        }
        
        return processed
    
    def send_email(self, to: str, subject: str, body: str) -> bool:
        """Send an email via Gmail API"""
        if not self.service:
            if not self.authenticate_gmail():
                return False
        
        try:
            message = email.mime.text.MIMEText(body)
            message['to'] = to
            message['subject'] = subject
            
            raw_message = base64.urlsafe_b64encode(
                message.as_bytes()).decode('utf-8')
            
            self.service.users().messages().send(
                userId='me',
                body={'raw': raw_message}
            ).execute()
            
            logger.info(f"Email sent successfully to {to}")
            return True
            
        except Exception as e:
            logger.error(f"Error sending email: {e}")
            return False

