"""
Response generation module for creating draft email replies
"""

import re
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import openai
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import RESPONSE_TEMPLATES

logger = logging.getLogger(__name__)

class ResponseGenerator:
    """Generates draft responses for classified emails"""
    
    def __init__(self, openai_api_key: Optional[str] = None):
        self.openai_api_key = openai_api_key
        if openai_api_key:
            openai.api_key = openai_api_key
    
    def extract_sender_name(self, sender: str) -> str:
        """Extract name from sender email address"""
        if not sender:
            return "there"
        
        # Try to extract name from "Name <email@domain.com>" format
        name_match = re.match(r'^(.+?)\s*<', sender)
        if name_match:
            name = name_match.group(1).strip().strip('"')
            return name
        
        # Try to extract name from email address
        email_match = re.match(r'^([^@]+)@', sender)
        if email_match:
            name = email_match.group(1).replace('.', ' ').replace('_', ' ')
            return name.title()
        
        return "there"
    
    def extract_topic(self, subject: str, body: str) -> str:
        """Extract main topic from email subject and body"""
        # Use subject as primary topic
        if subject:
            # Clean subject
            topic = re.sub(r'^(Re:|Fwd?:|AW:)\s*', '', subject, flags=re.IGNORECASE)
            topic = topic.strip()
            if topic:
                return topic
        
        # Fallback to first sentence of body
        if body:
            sentences = re.split(r'[.!?]+', body)
            first_sentence = sentences[0].strip()
            if len(first_sentence) > 10:  # Only use if substantial
                return first_sentence[:100] + "..." if len(first_sentence) > 100 else first_sentence
        
        return "your inquiry"
    
    def generate_response_date(self, days_ahead: int = 3) -> str:
        """Generate a response date"""
        response_date = datetime.now() + timedelta(days=days_ahead)
        return response_date.strftime("%B %d, %Y")
    
    def generate_template_response(self, email: Dict, category: str) -> str:
        """Generate response using predefined templates"""
        sender_name = self.extract_sender_name(email.get('sender', ''))
        topic = self.extract_topic(email.get('subject', ''), email.get('cleaned_body', ''))
        response_date = self.generate_response_date()
        
        # Get template for category
        template = RESPONSE_TEMPLATES.get(category, RESPONSE_TEMPLATES['work'])
        
        # Fill template
        response = template.format(
            name=sender_name,
            topic=topic,
            date=response_date,
            signature="[Your Name]"  # This could be configurable
        )
        
        return response
    
    def generate_ai_response(self, email: Dict, category: str) -> str:
        """Generate response using OpenAI API"""
        if not self.openai_api_key:
            logger.warning("OpenAI API key not provided, falling back to template response")
            return self.generate_template_response(email, category)
        
        try:
            sender_name = self.extract_sender_name(email.get('sender', ''))
            subject = email.get('subject', '')
            body = email.get('cleaned_body', '')
            
            # Create prompt
            prompt = f"""
            You are a professional email assistant. Generate a brief, professional response to this email.
            
            Email Category: {category}
            From: {email.get('sender', '')}
            Subject: {subject}
            Content: {body[:500]}...
            
            Requirements:
            - Be professional and courteous
            - Keep it brief (2-3 sentences)
            - Address the sender by name: {sender_name}
            - Acknowledge the main topic: {subject}
            - Indicate when you'll respond (within 2-3 business days)
            - Sign with "[Your Name]"
            
            Response:
            """
            
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a professional email assistant."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=150,
                temperature=0.7
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Error generating AI response: {e}")
            return self.generate_template_response(email, category)
    
    def generate_response(self, email: Dict, category: str, use_ai: bool = False) -> str:
        """Generate a draft response for the email"""
        if category not in ['support', 'work']:
            return "No response needed for this category."
        
        if use_ai and self.openai_api_key:
            return self.generate_ai_response(email, category)
        else:
            return self.generate_template_response(email, category)
    
    def extract_urgency_indicators(self, email: Dict) -> List[str]:
        """Extract indicators of urgency from email content"""
        urgency_keywords = [
            'urgent', 'asap', 'immediately', 'emergency', 'critical',
            'deadline', 'due today', 'rush', 'priority', 'important'
        ]
        
        text = f"{email.get('subject', '')} {email.get('cleaned_body', '')}".lower()
        
        found_indicators = []
        for keyword in urgency_keywords:
            if keyword in text:
                found_indicators.append(keyword)
        
        return found_indicators
    
    def suggest_response_tone(self, email: Dict, category: str) -> str:
        """Suggest appropriate tone for response based on email content"""
        urgency_indicators = self.extract_urgency_indicators(email)
        
        if urgency_indicators:
            return "urgent"
        elif category == 'support':
            return "helpful"
        elif category == 'work':
            return "professional"
        else:
            return "neutral"
    
    def generate_multiple_options(self, email: Dict, category: str) -> List[Dict[str, str]]:
        """Generate multiple response options"""
        options = []
        
        # Template-based response
        template_response = self.generate_template_response(email, category)
        options.append({
            'type': 'template',
            'content': template_response,
            'description': 'Standard template response'
        })
        
        # AI-generated response (if available)
        if self.openai_api_key:
            ai_response = self.generate_ai_response(email, category)
            options.append({
                'type': 'ai',
                'content': ai_response,
                'description': 'AI-generated response'
            })
        
        # Short response option
        sender_name = self.extract_sender_name(email.get('sender', ''))
        short_response = f"Hi {sender_name},\n\nThanks for your email. I'll get back to you soon.\n\nBest,\n[Your Name]"
        options.append({
            'type': 'short',
            'content': short_response,
            'description': 'Brief acknowledgment'
        })
        
        return options
    
    def validate_response(self, response: str) -> Tuple[bool, List[str]]:
        """Validate generated response for quality and appropriateness"""
        issues = []
        
        # Check length
        if len(response) < 20:
            issues.append("Response is too short")
        elif len(response) > 500:
            issues.append("Response is too long")
        
        # Check for required elements
        if not re.search(r'\b(hi|hello|dear)\b', response.lower()):
            issues.append("Missing greeting")
        
        if not re.search(r'\b(thanks|thank you)\b', response.lower()):
            issues.append("Missing acknowledgment")
        
        # Check for placeholder
        if '[Your Name]' in response:
            issues.append("Contains placeholder signature")
        
        # Check for inappropriate content
        inappropriate_words = ['spam', 'junk', 'delete']
        if any(word in response.lower() for word in inappropriate_words):
            issues.append("Contains potentially inappropriate content")
        
        return len(issues) == 0, issues
