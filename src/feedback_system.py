"""
Feedback system for collecting user corrections and improving models
"""

import sqlite3
import pandas as pd
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import DATABASE_PATH, FEEDBACK_DIR

logger = logging.getLogger(__name__)

class FeedbackSystem:
    """Manages user feedback collection and model improvement data"""
    
    def __init__(self):
        self.db_path = DATABASE_PATH
        self.feedback_dir = FEEDBACK_DIR
        self._init_database()
    
    def _init_database(self):
        """Initialize SQLite database for feedback storage"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create feedback table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email_id TEXT NOT NULL,
                    original_category TEXT NOT NULL,
                    predicted_category TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    user_action TEXT NOT NULL,
                    corrected_category TEXT,
                    response_used TEXT,
                    response_edited TEXT,
                    user_rating INTEGER,
                    feedback_text TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Create email data table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS email_data (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email_id TEXT UNIQUE NOT NULL,
                    sender TEXT,
                    subject TEXT,
                    body TEXT,
                    cleaned_body TEXT,
                    entities TEXT,
                    category TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Create response feedback table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS response_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email_id TEXT NOT NULL,
                    response_type TEXT NOT NULL,
                    original_response TEXT NOT NULL,
                    user_action TEXT NOT NULL,
                    edited_response TEXT,
                    user_rating INTEGER,
                    feedback_text TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            conn.commit()
            conn.close()
            logger.info("Database initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing database: {e}")
    
    def log_classification_feedback(self, 
                                  email_id: str,
                                  original_category: str,
                                  predicted_category: str,
                                  confidence: float,
                                  user_action: str,
                                  corrected_category: Optional[str] = None,
                                  user_rating: Optional[int] = None,
                                  feedback_text: Optional[str] = None):
        """Log user feedback on classification"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO feedback (
                    email_id, original_category, predicted_category, confidence,
                    user_action, corrected_category, user_rating, feedback_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                email_id, original_category, predicted_category, confidence,
                user_action, corrected_category, user_rating, feedback_text
            ))
            
            conn.commit()
            conn.close()
            logger.info(f"Classification feedback logged for email {email_id}")
            
        except Exception as e:
            logger.error(f"Error logging classification feedback: {e}")
    
    def log_response_feedback(self,
                            email_id: str,
                            response_type: str,
                            original_response: str,
                            user_action: str,
                            edited_response: Optional[str] = None,
                            user_rating: Optional[int] = None,
                            feedback_text: Optional[str] = None):
        """Log user feedback on response generation"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO response_feedback (
                    email_id, response_type, original_response, user_action,
                    edited_response, user_rating, feedback_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                email_id, response_type, original_response, user_action,
                edited_response, user_rating, feedback_text
            ))
            
            conn.commit()
            conn.close()
            logger.info(f"Response feedback logged for email {email_id}")
            
        except Exception as e:
            logger.error(f"Error logging response feedback: {e}")
    
    def store_email_data(self, email_data: Dict):
        """Store email data for potential retraining"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Convert entities to JSON string
            entities_json = json.dumps(email_data.get('entities', {}))
            
            cursor.execute('''
                INSERT OR REPLACE INTO email_data (
                    email_id, sender, subject, body, cleaned_body, entities, category
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                email_data['id'],
                email_data.get('sender', ''),
                email_data.get('subject', ''),
                email_data.get('original_body', ''),
                email_data.get('cleaned_body', ''),
                entities_json,
                email_data.get('category', '')
            ))
            
            conn.commit()
            conn.close()
            logger.info(f"Email data stored for {email_data['id']}")
            
        except Exception as e:
            logger.error(f"Error storing email data: {e}")
    
    def get_feedback_stats(self) -> Dict:
        """Get statistics about user feedback"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Classification feedback stats
            classification_df = pd.read_sql_query(
                "SELECT * FROM feedback", conn
            )
            
            # Response feedback stats
            response_df = pd.read_sql_query(
                "SELECT * FROM response_feedback", conn
            )
            
            conn.close()
            
            stats = {
                'total_classification_feedback': len(classification_df),
                'total_response_feedback': len(response_df),
                'classification_accuracy': self._calculate_classification_accuracy(classification_df),
                'response_acceptance_rate': self._calculate_response_acceptance_rate(response_df),
                'most_common_corrections': self._get_most_common_corrections(classification_df),
                'average_rating': self._calculate_average_rating(classification_df, response_df)
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting feedback stats: {e}")
            return {}
    
    def _calculate_classification_accuracy(self, df: pd.DataFrame) -> float:
        """Calculate classification accuracy from feedback"""
        if len(df) == 0:
            return 0.0
        
        correct_predictions = df[df['user_action'] == 'accepted'].shape[0]
        total_predictions = len(df)
        
        return correct_predictions / total_predictions if total_predictions > 0 else 0.0
    
    def _calculate_response_acceptance_rate(self, df: pd.DataFrame) -> float:
        """Calculate response acceptance rate"""
        if len(df) == 0:
            return 0.0
        
        accepted_responses = df[df['user_action'] == 'accepted'].shape[0]
        total_responses = len(df)
        
        return accepted_responses / total_responses if total_responses > 0 else 0.0
    
    def _get_most_common_corrections(self, df: pd.DataFrame) -> List[Tuple[str, str, int]]:
        """Get most common category corrections"""
        corrections = df[df['user_action'] == 'corrected']
        if len(corrections) == 0:
            return []
        
        correction_counts = corrections.groupby(['predicted_category', 'corrected_category']).size()
        return correction_counts.sort_values(ascending=False).head(10).to_dict()
    
    def _calculate_average_rating(self, classification_df: pd.DataFrame, response_df: pd.DataFrame) -> float:
        """Calculate average user rating"""
        all_ratings = []
        
        # Get ratings from classification feedback
        classification_ratings = classification_df['user_rating'].dropna()
        all_ratings.extend(classification_ratings.tolist())
        
        # Get ratings from response feedback
        response_ratings = response_df['user_rating'].dropna()
        all_ratings.extend(response_ratings.tolist())
        
        return sum(all_ratings) / len(all_ratings) if all_ratings else 0.0
    
    def export_training_data(self, output_path: Optional[str] = None) -> str:
        """Export feedback data for model retraining"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Get corrected classifications
            corrected_df = pd.read_sql_query('''
                SELECT DISTINCT ed.*, f.corrected_category as category
                FROM email_data ed
                JOIN feedback f ON ed.email_id = f.email_id
                WHERE f.user_action = 'corrected' AND f.corrected_category IS NOT NULL
            ''', conn)
            
            # Get accepted classifications
            accepted_df = pd.read_sql_query('''
                SELECT DISTINCT ed.*, f.predicted_category as category
                FROM email_data ed
                JOIN feedback f ON ed.email_id = f.email_id
                WHERE f.user_action = 'accepted'
            ''', conn)
            
            # Combine data
            training_data = pd.concat([corrected_df, accepted_df], ignore_index=True)
            
            conn.close()
            
            # Save to file
            if output_path is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = self.feedback_dir / f"training_data_{timestamp}.csv"
            
            training_data.to_csv(output_path, index=False)
            logger.info(f"Training data exported to {output_path}")
            
            return str(output_path)
            
        except Exception as e:
            logger.error(f"Error exporting training data: {e}")
            return ""
    
    def get_recent_feedback(self, limit: int = 50) -> pd.DataFrame:
        """Get recent feedback for review"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            df = pd.read_sql_query('''
                SELECT f.*, ed.sender, ed.subject
                FROM feedback f
                LEFT JOIN email_data ed ON f.email_id = ed.email_id
                ORDER BY f.timestamp DESC
                LIMIT ?
            ''', conn, params=(limit,))
            
            conn.close()
            return df
            
        except Exception as e:
            logger.error(f"Error getting recent feedback: {e}")
            return pd.DataFrame()
    
    def cleanup_old_data(self, days_old: int = 90):
        """Clean up old feedback data"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Delete old feedback
            cursor.execute('''
                DELETE FROM feedback 
                WHERE timestamp < datetime('now', '-{} days')
            '''.format(days_old))
            
            cursor.execute('''
                DELETE FROM response_feedback 
                WHERE timestamp < datetime('now', '-{} days')
            '''.format(days_old))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Cleaned up data older than {days_old} days")
            
        except Exception as e:
            logger.error(f"Error cleaning up old data: {e}")
    
    def get_model_performance_metrics(self) -> Dict:
        """Get model performance metrics from feedback"""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Get classification performance by category
            category_performance = pd.read_sql_query('''
                SELECT 
                    predicted_category,
                    COUNT(*) as total_predictions,
                    SUM(CASE WHEN user_action = 'accepted' THEN 1 ELSE 0 END) as correct_predictions,
                    AVG(confidence) as avg_confidence
                FROM feedback
                GROUP BY predicted_category
            ''', conn)
            
            # Calculate accuracy by category
            category_performance['accuracy'] = (
                category_performance['correct_predictions'] / 
                category_performance['total_predictions']
            )
            
            conn.close()
            
            return {
                'category_performance': category_performance.to_dict('records'),
                'overall_accuracy': self._calculate_classification_accuracy(
                    pd.read_sql_query("SELECT * FROM feedback", conn)
                )
            }
            
        except Exception as e:
            logger.error(f"Error getting model performance metrics: {e}")
            return {}
