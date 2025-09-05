"""
Evaluation module for model performance metrics and analysis
"""

import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score,
    precision_recall_curve, roc_curve
)
from sklearn.model_selection import cross_val_score
import joblib

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluation and analysis"""
    
    def __init__(self):
        self.results = {}
    
    def evaluate_classifier(self, y_true: List[str], y_pred: List[str], 
                          y_proba: Optional[np.ndarray] = None,
                          class_names: Optional[List[str]] = None) -> Dict:
        """Comprehensive evaluation of a classifier"""
        
        # Convert to numpy arrays
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Calculate basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        
        # ROC AUC (if probabilities available)
        roc_auc = None
        if y_proba is not None:
            try:
                # Convert labels to numeric for multiclass ROC
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                y_true_numeric = le.fit_transform(y_true)
                y_pred_numeric = le.transform(y_pred)
                
                if len(np.unique(y_true_numeric)) > 2:
                    roc_auc = roc_auc_score(y_true_numeric, y_proba, multi_class='ovr', average='weighted')
                else:
                    roc_auc = roc_auc_score(y_true_numeric, y_proba[:, 1])
            except Exception as e:
                logger.warning(f"Could not calculate ROC AUC: {e}")
        
        results = {
            'accuracy': accuracy,
            'precision_weighted': precision,
            'recall_weighted': recall,
            'f1_weighted': f1,
            'precision_per_class': precision_per_class.tolist(),
            'recall_per_class': recall_per_class.tolist(),
            'f1_per_class': f1_per_class.tolist(),
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'roc_auc': roc_auc,
            'class_names': class_names
        }
        
        return results
    
    def cross_validate_model(self, model, X, y, cv: int = 5) -> Dict:
        """Perform cross-validation on a model"""
        try:
            # Accuracy scores
            accuracy_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
            
            # F1 scores
            f1_scores = cross_val_score(model, X, y, cv=cv, scoring='f1_weighted')
            
            # Precision scores
            precision_scores = cross_val_score(model, X, y, cv=cv, scoring='precision_weighted')
            
            # Recall scores
            recall_scores = cross_val_score(model, X, y, cv=cv, scoring='recall_weighted')
            
            results = {
                'accuracy_mean': accuracy_scores.mean(),
                'accuracy_std': accuracy_scores.std(),
                'f1_mean': f1_scores.mean(),
                'f1_std': f1_scores.std(),
                'precision_mean': precision_scores.mean(),
                'precision_std': precision_scores.std(),
                'recall_mean': recall_scores.mean(),
                'recall_std': recall_scores.std(),
                'scores': {
                    'accuracy': accuracy_scores.tolist(),
                    'f1': f1_scores.tolist(),
                    'precision': precision_scores.tolist(),
                    'recall': recall_scores.tolist()
                }
            }
            
            return results
            
        except Exception as e:
            logger.error(f"Error in cross-validation: {e}")
            return {}
    
    def plot_confusion_matrix(self, cm: np.ndarray, class_names: List[str], 
                            title: str = "Confusion Matrix", save_path: Optional[str] = None):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(title)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_classification_report(self, report: Dict, title: str = "Classification Report",
                                 save_path: Optional[str] = None):
        """Plot classification report as heatmap"""
        # Extract metrics for each class
        classes = list(report.keys())
        if 'accuracy' in classes:
            classes.remove('accuracy')
        
        metrics = ['precision', 'recall', 'f1-score']
        data = []
        
        for class_name in classes:
            if isinstance(report[class_name], dict):
                row = [report[class_name].get(metric, 0) for metric in metrics]
                data.append(row)
        
        if not data:
            logger.warning("No valid class data found in report")
            return
        
        data = np.array(data)
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(data, annot=True, fmt='.3f', cmap='YlOrRd',
                   xticklabels=metrics, yticklabels=classes)
        plt.title(title)
        plt.xlabel('Metrics')
        plt.ylabel('Classes')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curves(self, y_true: np.ndarray, y_proba: np.ndarray, 
                       class_names: List[str], save_path: Optional[str] = None):
        """Plot ROC curves for multiclass classification"""
        from sklearn.preprocessing import LabelEncoder
        
        # Convert labels to numeric
        le = LabelEncoder()
        y_true_numeric = le.fit_transform(y_true)
        
        plt.figure(figsize=(10, 8))
        
        # Plot ROC curve for each class
        for i, class_name in enumerate(class_names):
            if i < y_proba.shape[1]:
                fpr, tpr, _ = roc_curve(y_true_numeric == i, y_proba[:, i])
                auc = roc_auc_score(y_true_numeric == i, y_proba[:, i])
                plt.plot(fpr, tpr, label=f'{class_name} (AUC = {auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def compare_models(self, model_results: Dict[str, Dict]) -> pd.DataFrame:
        """Compare performance of multiple models"""
        comparison_data = []
        
        for model_name, results in model_results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results.get('accuracy', 0),
                'Precision': results.get('precision_weighted', 0),
                'Recall': results.get('recall_weighted', 0),
                'F1-Score': results.get('f1_weighted', 0),
                'ROC-AUC': results.get('roc_auc', 0)
            })
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('F1-Score', ascending=False)
        
        return df
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame, 
                            save_path: Optional[str] = None):
        """Plot model comparison chart"""
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            if i < len(axes):
                axes[i].bar(comparison_df['Model'], comparison_df[metric])
                axes[i].set_title(f'{metric} Comparison')
                axes[i].set_ylabel(metric)
                axes[i].tick_params(axis='x', rotation=45)
        
        # Remove empty subplot
        if len(metrics) < len(axes):
            fig.delaxes(axes[-1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_evaluation_report(self, results: Dict, model_name: str = "Model") -> str:
        """Generate a comprehensive evaluation report"""
        report = f"""
# {model_name} Evaluation Report

## Overall Performance
- **Accuracy**: {results.get('accuracy', 0):.4f}
- **Precision (Weighted)**: {results.get('precision_weighted', 0):.4f}
- **Recall (Weighted)**: {results.get('recall_weighted', 0):.4f}
- **F1-Score (Weighted)**: {results.get('f1_weighted', 0):.4f}
- **ROC-AUC**: {results.get('roc_auc', 'N/A')}

## Per-Class Performance
"""
        
        if 'classification_report' in results:
            report += "\n| Class | Precision | Recall | F1-Score | Support |\n"
            report += "|-------|-----------|--------|----------|----------|\n"
            
            for class_name, metrics in results['classification_report'].items():
                if isinstance(metrics, dict) and 'precision' in metrics:
                    report += f"| {class_name} | {metrics['precision']:.3f} | {metrics['recall']:.3f} | {metrics['f1-score']:.3f} | {metrics['support']} |\n"
        
        return report
    
    def save_evaluation_results(self, results: Dict, filepath: str):
        """Save evaluation results to file"""
        try:
            # Convert numpy arrays to lists for JSON serialization
            serializable_results = {}
            for key, value in results.items():
                if isinstance(value, np.ndarray):
                    serializable_results[key] = value.tolist()
                elif isinstance(value, dict):
                    serializable_results[key] = {}
                    for sub_key, sub_value in value.items():
                        if isinstance(sub_value, np.ndarray):
                            serializable_results[key][sub_key] = sub_value.tolist()
                        else:
                            serializable_results[key][sub_key] = sub_value
                else:
                    serializable_results[key] = value
            
            # Save as JSON
            import json
            with open(filepath, 'w') as f:
                json.dump(serializable_results, f, indent=2)
            
            logger.info(f"Evaluation results saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving evaluation results: {e}")
    
    def load_evaluation_results(self, filepath: str) -> Dict:
        """Load evaluation results from file"""
        try:
            import json
            with open(filepath, 'r') as f:
                results = json.load(f)
            
            logger.info(f"Evaluation results loaded from {filepath}")
            return results
            
        except Exception as e:
            logger.error(f"Error loading evaluation results: {e}")
            return {}
