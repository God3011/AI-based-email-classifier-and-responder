"""
Streamlit application for AI Email Classifier and Responder
"""

import streamlit as st
import pandas as pd
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional
import plotly.express as px
import plotly.graph_objects as go

from src.email_processor import EmailProcessor
from src.classifiers.baseline import BaselineEmailClassifier
from src.classifiers.distilbert import DistilBERTEmailClassifier
from src.response_generator import ResponseGenerator
from src.feedback_system import FeedbackSystem
from src.evaluation import ModelEvaluator
from config.settings import PAGE_TITLE, PAGE_ICON, EMAIL_CATEGORIES

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'emails' not in st.session_state:
    st.session_state.emails = []
if 'feedback_system' not in st.session_state:
    st.session_state.feedback_system = FeedbackSystem()
if 'email_processor' not in st.session_state:
    st.session_state.email_processor = EmailProcessor()

def load_classifier(model_type: str):
    """Load the specified classifier"""
    if model_type == 'baseline':
        classifier = BaselineEmailClassifier()
        if classifier.load_model():
            return classifier
    elif model_type == 'distilbert':
        classifier = DistilBERTEmailClassifier()
        if classifier.load_model():
            return classifier
    return None

def fetch_emails():
    """Fetch emails from Gmail"""
    try:
        processor = st.session_state.email_processor
        if not processor.authenticate_gmail():
            st.error("Failed to authenticate with Gmail. Please check your credentials.")
            return []
        
        emails = processor.fetch_emails(max_results=20)
        return emails
    except Exception as e:
        st.error(f"Error fetching emails: {e}")
        return []

def classify_emails(emails: List[Dict], model_type: str) -> List[Dict]:
    """Classify emails using the specified model"""
    classifier = load_classifier(model_type)
    if not classifier:
        st.error(f"Failed to load {model_type} model. Please train it first.")
        return []
    
    processor = st.session_state.email_processor
    classified_emails = []
    
    for email in emails:
        try:
            # Preprocess email
            processed_email = processor.preprocess_email(email)
            
            # Classify
            category, confidence = classifier.predict(processed_email)
            
            # Add classification results
            email_result = {
                **processed_email,
                'predicted_category': category,
                'confidence': confidence,
                'model_type': model_type
            }
            
            classified_emails.append(email_result)
            
        except Exception as e:
            logger.error(f"Error classifying email {email.get('id', 'unknown')}: {e}")
            continue
    
    return classified_emails

def generate_responses(emails: List[Dict]) -> List[Dict]:
    """Generate responses for emails that need them"""
    response_generator = ResponseGenerator()
    emails_with_responses = []
    
    for email in emails:
        email_result = email.copy()
        
        # Check if email has been classified
        if 'predicted_category' in email and email['predicted_category'] in ['support', 'work']:
            response = response_generator.generate_response(
                email, email['predicted_category']
            )
            email_result['suggested_response'] = response
            
            # Validate response
            is_valid, issues = response_generator.validate_response(response)
            email_result['response_validation'] = {
                'is_valid': is_valid,
                'issues': issues
            }
        
        emails_with_responses.append(email_result)
    
    return emails_with_responses

def main():
    st.title("📧 AI Email Classifier & Responder")
    st.markdown("Intelligent email management with automatic classification and response generation")
    
    # Sidebar
    st.sidebar.header("Settings")
    
    # Model selection
    model_type = st.sidebar.selectbox(
        "Select Model",
        ["baseline", "distilbert"],
        help="Choose the classification model to use"
    )
    
    # Gmail authentication
    if st.sidebar.button("🔐 Authenticate Gmail"):
        processor = st.session_state.email_processor
        if processor.authenticate_gmail():
            st.sidebar.success("Gmail authenticated successfully!")
        else:
            
            st.sidebar.error("Gmail authentication failed!")
    
    # Fetch emails
    if st.sidebar.button("📥 Fetch Emails"):
        with st.spinner("Fetching emails..."):
            emails = fetch_emails()
            if emails:
                st.session_state.emails = emails
                st.sidebar.success(f"Fetched {len(emails)} emails!")
            else:
                st.sidebar.error("No emails fetched!")
    
    # Main content
    if not st.session_state.emails:
        st.info("👆 Please authenticate with Gmail and fetch emails to get started!")
        return
    
    # Classify emails
    if st.button("🔍 Classify Emails"):
        with st.spinner("Classifying emails..."):
            classified_emails = classify_emails(st.session_state.emails, model_type)
            st.session_state.emails = classified_emails
            st.success(f"Classified {len(classified_emails)} emails!")
    
    # Generate responses
    if st.button("✍️ Generate Responses"):
        # Check if emails have been classified
        if st.session_state.emails and 'predicted_category' not in st.session_state.emails[0]:
            st.warning("⚠️ Please classify emails first before generating responses!")
        else:
            with st.spinner("Generating responses..."):
                emails_with_responses = generate_responses(st.session_state.emails)
                st.session_state.emails = emails_with_responses
                st.success("Responses generated!")
    
    # Display emails
    if st.session_state.emails:
        display_emails(st.session_state.emails)
    
    # Feedback and analytics
    if st.session_state.emails:
        display_analytics(st.session_state.emails)

def display_emails(emails: List[Dict]):
    """Display classified emails with response options"""
    st.header("📬 Classified Emails")
    
    # Filter options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        category_filter = st.selectbox(
            "Filter by Category",
            ["All"] + EMAIL_CATEGORIES
        )
    
    with col2:
        confidence_threshold = st.slider(
            "Min Confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.1
        )
    
    with col3:
        show_responses_only = st.checkbox("Show only emails with responses")
    
    # Filter emails
    filtered_emails = emails
    
    if category_filter != "All":
        filtered_emails = [e for e in filtered_emails if e.get('predicted_category') == category_filter]
    
    filtered_emails = [e for e in filtered_emails if e.get('confidence', 0) >= confidence_threshold]
    
    if show_responses_only:
        filtered_emails = [e for e in filtered_emails if 'suggested_response' in e]
    
    # Display email cards
    for i, email in enumerate(filtered_emails):
        with st.expander(f"📧 {email.get('subject', 'No Subject')} - {email.get('predicted_category', 'Unknown')}"):
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write(f"**From:** {email.get('sender', 'Unknown')}")
                st.write(f"**Subject:** {email.get('subject', 'No Subject')}")
                st.write(f"**Category:** {email.get('predicted_category', 'Not Classified')}")
                st.write(f"**Confidence:** {email.get('confidence', 0):.2f}")
                
                # Email body
                st.write("**Content:**")
                st.text_area(
                    "Email Body",
                    value=email.get('cleaned_body', ''),
                    height=100,
                    key=f"body_{i}",
                    disabled=True
                )
            
            with col2:
                # Category correction
                st.write("**Correct Category:**")
                current_category = email.get('predicted_category', 'spam')
                try:
                    category_index = EMAIL_CATEGORIES.index(current_category)
                except ValueError:
                    category_index = 0  # Default to first category if not found
                
                corrected_category = st.selectbox(
                    "Category",
                    EMAIL_CATEGORIES,
                    index=category_index,
                    key=f"category_{i}"
                )
                
                # Feedback actions
                col_accept, col_correct = st.columns(2)
                
                with col_accept:
                    if st.button("✅ Accept", key=f"accept_{i}"):
                        log_feedback(
                            email, corrected_category, "accepted",
                            email.get('suggested_response', '')
                        )
                        st.success("Feedback recorded!")
                
                with col_correct:
                    if st.button("✏️ Correct", key=f"correct_{i}"):
                        log_feedback(
                            email, corrected_category, "corrected",
                            email.get('suggested_response', '')
                        )
                        st.success("Correction recorded!")
                
                # Response section
                if 'suggested_response' in email:
                    st.write("**Suggested Response:**")
                    response_text = st.text_area(
                        "Response",
                        value=email['suggested_response'],
                        height=150,
                        key=f"response_{i}"
                    )
                    
                    # Response actions
                    col_send, col_edit = st.columns(2)
                    
                    with col_send:
                        if st.button("📤 Send", key=f"send_{i}"):
                            send_email_response(email, response_text)
                    
                    with col_edit:
                        if st.button("✏️ Edit", key=f"edit_{i}"):
                            log_response_feedback(
                                email, "template", email['suggested_response'],
                                "edited", response_text
                            )
                            st.success("Response edited!")

def display_analytics(emails: List[Dict]):
    """Display analytics and feedback statistics"""
    st.header("📊 Analytics & Feedback")
    
    # Get feedback stats
    feedback_stats = st.session_state.feedback_system.get_feedback_stats()
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["📈 Classification Stats", "📝 Response Stats", "🔄 Feedback History"])
    
    with tab1:
        # Classification distribution
        categories = [email.get('predicted_category', 'Unknown') for email in emails]
        category_counts = pd.Series(categories).value_counts()
        
        fig = px.pie(
            values=category_counts.values,
            names=category_counts.index,
            title="Email Category Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Confidence distribution
        confidences = [email.get('confidence', 0) for email in emails]
        fig = px.histogram(
            x=confidences,
            title="Confidence Score Distribution",
            labels={'x': 'Confidence', 'y': 'Count'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        # Response statistics
        response_emails = [e for e in emails if 'suggested_response' in e]
        
        if response_emails:
            st.write(f"**Emails with suggested responses:** {len(response_emails)}")
            
            # Response validation stats
            valid_responses = sum(1 for e in response_emails 
                                if e.get('response_validation', {}).get('is_valid', False))
            st.write(f"**Valid responses:** {valid_responses}/{len(response_emails)}")
            
            # Show response examples
            st.write("**Response Examples:**")
            for i, email in enumerate(response_emails[:3]):
                with st.expander(f"Response {i+1}: {email.get('subject', 'No Subject')}"):
                    st.write(email.get('suggested_response', ''))
        else:
            st.info("No responses generated yet.")
    
    with tab3:
        # Feedback history
        recent_feedback = st.session_state.feedback_system.get_recent_feedback(limit=20)
        
        if not recent_feedback.empty:
            st.write("**Recent Feedback:**")
            st.dataframe(recent_feedback[['email_id', 'predicted_category', 'user_action', 'timestamp']])
            
            # Feedback summary
            st.write("**Feedback Summary:**")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Feedback", len(recent_feedback))
            
            with col2:
                accepted = len(recent_feedback[recent_feedback['user_action'] == 'accepted'])
                st.metric("Accepted", accepted)
            
            with col3:
                corrected = len(recent_feedback[recent_feedback['user_action'] == 'corrected'])
                st.metric("Corrected", corrected)
        else:
            st.info("No feedback recorded yet.")

def log_feedback(email: Dict, corrected_category: str, action: str, response: str):
    """Log user feedback"""
    feedback_system = st.session_state.feedback_system
    
    feedback_system.log_classification_feedback(
        email_id=email.get('id', 'unknown'),
        original_category=email.get('predicted_category', 'unknown'),
        predicted_category=email.get('predicted_category', 'unknown'),
        confidence=email.get('confidence', 0.0),
        user_action=action,
        corrected_category=corrected_category if action == 'corrected' else None
    )
    
    # Store email data
    feedback_system.store_email_data(email)

def log_response_feedback(email: Dict, response_type: str, original_response: str, 
                         action: str, edited_response: str = None):
    """Log response feedback"""
    feedback_system = st.session_state.feedback_system
    
    feedback_system.log_response_feedback(
        email_id=email.get('id', 'unknown'),
        response_type=response_type,
        original_response=original_response,
        user_action=action,
        edited_response=edited_response
    )

def send_email_response(email: Dict, response_text: str):
    """Send email response via Gmail"""
    processor = st.session_state.email_processor
    
    if processor.send_email(
        to=email.get('sender', ''),
        subject=f"Re: {email.get('subject', '')}",
        body=response_text
    ):
        st.success("Email sent successfully!")
        
        # Log the sent response
        log_response_feedback(
            email, "template", email.get('suggested_response', ''),
            "sent", response_text
        )
    else:
        st.error("Failed to send email!")

if __name__ == "__main__":
    main()
