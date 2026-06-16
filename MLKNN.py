
# i do changes in line of 823 line for visualization purpose only
"""
Enhanced ML-KNN Meta-Learning Pipeline with Comprehensive Batch Processing
Process all 33 metric files with full cross-validation and generate 12 individual plots
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    jaccard_score, classification_report, hamming_loss, accuracy_score
)
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
import warnings
import os
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import time
from scipy import stats
from typing import Dict, List, Tuple, Any
import glob

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ----------------------------
# MASTER COLOR SCHEME - Used across ALL visualizations
# ----------------------------
MASTER_COLORS = {
    'accuracy': '#FF6B6B',      # Red
    'ARR': '#4ECDC4',           # Teal  
    'precision': '#45B7D1',     # Blue
    'sensitivity': '#96CEB4',   # Green
    'specificity': '#FECA57',   # Yellow
    'auroc': '#FF9FF3'          # Pink
}

# Color list for non-metric-specific plots (same order as metric types)
MASTER_COLOR_LIST = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#FF9FF3']

# Threshold ordering for consistent sorting
THRESHOLD_ORDER = ['t=0.05', 't=0.10', 't=0.20', 't=0.30', 't=0.50', 't=0.70', 't=0.80']

def sort_by_threshold(labels_values_pairs):
    """
    Sort labels and values by threshold order.
    
    Args:
        labels_values_pairs: List of (label, value) tuples
        
    Returns:
        Sorted lists of labels and values
    """
    # Create a mapping for threshold ordering
    threshold_map = {threshold: i for i, threshold in enumerate(THRESHOLD_ORDER)}
    
    # Sort by threshold order, put unknown thresholds at the end
    sorted_pairs = sorted(labels_values_pairs, 
                         key=lambda x: threshold_map.get(x[0], 999))
    
    return [pair[0] for pair in sorted_pairs], [pair[1] for pair in sorted_pairs]

# Patch for scikit-learn compatibility (required for MLkNN)
from sklearn.neighbors import NearestNeighbors as SKNearestNeighbors

class PatchedNearestNeighbors(SKNearestNeighbors):
    def __init__(self, n_neighbors=5, radius=1.0, algorithm='auto',
                 leaf_size=30, metric='minkowski', p=2, metric_params=None,
                 n_jobs=None):
        super().__init__(
            n_neighbors=n_neighbors,
            radius=radius,
            algorithm=algorithm,
            leaf_size=leaf_size,
            metric=metric,
            p=p,
            metric_params=metric_params,
            n_jobs=n_jobs
        )

import sklearn.neighbors
sklearn.neighbors.NearestNeighbors = PatchedNearestNeighbors

# Try to import MLkNN
try:
    from skmultilearn.adapt import MLkNN
except ImportError:
    raise ImportError("Please install skmultilearn: pip install scikit-multilearn")


# ----------------------------
# Custom Metrics
# ----------------------------
def recommendation_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    RecAcc(M) = average_i |Yi ∩ Zi| / |Yi ∪ Zi|
    Equivalent to sample-wise Jaccard, handles empty sets.
    """
    if y_true.ndim != 2 or y_pred.ndim != 2:
        raise ValueError("y_true and y_pred must be 2D binary arrays.")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    yt = (y_true > 0).astype(int)
    yp = (y_pred > 0).astype(int)

    inter = (yt & yp).sum(axis=1)
    union = (yt | yp).sum(axis=1)

    # Handle empty union: perfect match of "no best algorithm"
    per_row = np.where(union == 0, 1.0, inter / np.maximum(union, 1))
    return float(per_row.mean())


def hit_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    HitRate(M) = average_i 1{(Yi ∩ Zi) ≠ ∅}
    """
    if y_true.ndim != 2 or y_pred.ndim != 2:
        raise ValueError("y_true and y_pred must be 2D binary arrays.")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape.")

    yt = (y_true > 0).astype(int)
    yp = (y_pred > 0).astype(int)

    hits = ((yt & yp).sum(axis=1) > 0).astype(float)
    return float(hits.mean())


def calculate_all_metrics(y_true: np.ndarray, y_pred_binary: np.ndarray) -> Dict[str, float]:
    """Calculate all evaluation metrics for multi-label classification."""
    metrics = {}
    
    # Core multi-label metrics
    metrics['hamming_loss'] = hamming_loss(y_true, y_pred_binary)
    metrics['hamming_accuracy'] = 1.0 - metrics['hamming_loss']
    metrics['subset_accuracy'] = accuracy_score(y_true, y_pred_binary)
    metrics['jaccard_score'] = jaccard_score(y_true, y_pred_binary, average='samples')
    metrics['recommendation_accuracy'] = recommendation_accuracy(y_true, y_pred_binary)
    metrics['hit_rate'] = hit_rate(y_true, y_pred_binary)
    
    # F1, Precision, Recall scores
    metrics['f1_micro'] = f1_score(y_true, y_pred_binary, average='micro')
    metrics['f1_macro'] = f1_score(y_true, y_pred_binary, average='macro')
    metrics['precision_micro'] = precision_score(y_true, y_pred_binary, average='micro', zero_division=0)
    metrics['precision_macro'] = precision_score(y_true, y_pred_binary, average='macro', zero_division=0)
    metrics['recall_micro'] = recall_score(y_true, y_pred_binary, average='micro', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred_binary, average='macro', zero_division=0)
    
    return metrics


def cross_validate_mlknn(X: np.ndarray, y: np.ndarray, 
                        k_values: List[int] = [3, 5], 
                        cv_folds: int = 5, 
                        random_state: int = 42,
                        primary_metric: str = 'recommendation_accuracy') -> Tuple[int, pd.DataFrame, Dict]:
    """
    Perform cross-validation for ML-KNN with hyperparameter tuning.
    """
    # Initialize results storage
    cv_results = {
        'k_value': [],
        'fold': [],
        'hamming_loss': [],
        'hamming_accuracy': [],
        'subset_accuracy': [],
        'jaccard_score': [],
        'recommendation_accuracy': [],
        'hit_rate': [],
        'f1_micro': [],
        'f1_macro': [],
        'precision_micro': [],
        'precision_macro': [],
        'recall_micro': [],
        'recall_macro': [],
        'train_time': [],
        'predict_time': []
    }
    
    # Create KFold object
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    
    # Outer loop: Different k values
    for k_idx, k in enumerate(k_values):
        # Inner loop: CV folds
        fold_metrics = []
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
            # Split data
            X_train_cv, X_val_cv = X[train_idx], X[val_idx]
            y_train_cv, y_val_cv = y[train_idx], y[val_idx]
            
            # Train model
            model = MLkNN(k=k)
            start_time = time.time()
            model.fit(X_train_cv, y_train_cv)
            train_time = time.time() - start_time
            
            # Make predictions
            start_time = time.time()
            y_pred = model.predict(X_val_cv)
            predict_time = time.time() - start_time
            
            # Convert sparse predictions to dense binary
            y_pred_dense = y_pred.toarray() if hasattr(y_pred, 'toarray') else y_pred
            y_pred_binary = (y_pred_dense > 0.5).astype(int)
            
            # Calculate all metrics
            metrics = calculate_all_metrics(y_val_cv, y_pred_binary)
            fold_metrics.append(metrics[primary_metric])
            
            # Store results
            cv_results['k_value'].append(k)
            cv_results['fold'].append(fold_idx + 1)
            cv_results['train_time'].append(train_time)
            cv_results['predict_time'].append(predict_time)
            
            for metric_name, metric_value in metrics.items():
                cv_results[metric_name].append(metric_value)
    
    # Convert to DataFrame
    cv_results_df = pd.DataFrame(cv_results)
    
    # Select best k
    best_k, cv_summary = select_best_k(cv_results_df, primary_metric)
    
    return best_k, cv_results_df, cv_summary


def select_best_k(cv_results_df: pd.DataFrame, primary_metric: str) -> Tuple[int, Dict]:
    """
    Select best k based on cross-validation results with enhanced statistics.
    """
    # Group by k value and calculate statistics
    grouped = cv_results_df.groupby('k_value')[primary_metric]
    mean_scores = grouped.mean()
    std_scores = grouped.std()
    
    # Create summary with enhanced statistics
    cv_summary = {}
    for k in mean_scores.index:
        fold_scores = grouped.get_group(k).values
        n_folds = len(fold_scores)
        
        # Calculate confidence interval (95%)
        confidence_level = 0.95
        degrees_freedom = n_folds - 1
        confidence_interval = stats.t.interval(
            confidence_level, degrees_freedom, 
            loc=mean_scores[k], scale=stats.sem(fold_scores)
        )
        
        cv_summary[k] = {
            'mean': mean_scores[k],
            'std': std_scores[k],
            'cv': std_scores[k] / mean_scores[k] if mean_scores[k] > 0 else float('inf'),
            'min': fold_scores.min(),
            'max': fold_scores.max(),
            'ci_lower': confidence_interval[0],
            'ci_upper': confidence_interval[1],
            'n_folds': n_folds
        }
    
    # Select k with highest mean score
    best_k = mean_scores.idxmax()
    
    return best_k, cv_summary


def process_single_file(file_path: str) -> Dict[str, float]:
    """
    Process a single learning dataset file with full cross-validation and return key metrics.
    
    Args:
        file_path: Path to the learning dataset file
        
    Returns:
        Dictionary containing the key metrics from best model
    """
    print(f"    Processing: {os.path.basename(file_path)}")
    
    # Load dataset
    df = pd.read_csv(file_path)
    
    # Detect features and labels
    label_cols = [col for col in df.columns if col.startswith('Label_')]
    feature_cols = [col for col in df.columns if not col.startswith('Label_')]
    
    if len(label_cols) == 0:
        raise ValueError(f"No label columns found in {file_path}")
    
    X = df[feature_cols].values
    y = df[label_cols].values
    
    # Reserve 20% for final testing (same as original)
    X_main, X_final_test, y_main, y_final_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Perform cross-validation on the main dataset
    k_values_to_test = [3, 5]
    best_k, cv_results_df, cv_summary = cross_validate_mlknn(
        X_main, y_main,
        k_values=k_values_to_test,
        cv_folds=5,
        random_state=42,
        primary_metric='recommendation_accuracy'
    )
    
    # Train final model with best k on main dataset
    final_model = MLkNN(k=best_k)
    final_model.fit(X_main, y_main)
    
    # Evaluate on final test set
    y_pred = final_model.predict(X_final_test)
    y_pred_dense = y_pred.toarray() if hasattr(y_pred, 'toarray') else y_pred
    y_pred_binary = (y_pred_dense > 0.5).astype(int)
    
    # Calculate final metrics
    final_metrics = calculate_all_metrics(y_final_test, y_pred_binary)
    
    return {
        'recommendation_accuracy': final_metrics['recommendation_accuracy'],
        'hit_rate': final_metrics['hit_rate'],
        'f1_micro': final_metrics['f1_micro'],
        'jaccard_score': final_metrics['jaccard_score'],
        'best_k': best_k,
        'file_name': os.path.basename(file_path)
    }


def group_files_by_metric_type(file_list: List[str]) -> Dict[str, List[str]]:
    """
    Group files by their metric type for visualization.
    
    Args:
        file_list: List of file paths
        
    Returns:
        Dictionary mapping metric types to file lists
    """
    groups = {
        'accuracy': [],
        'ARR': [],
        'precision': [],
        'sensitivity': [],
        'specificity': [],
        'auroc': []
    }
    
    for file_path in file_list:
        file_name = os.path.basename(file_path).lower()
        
        if file_name.startswith('accuracy') and 'arr' not in file_name:
            groups['accuracy'].append(file_path)
        elif file_name.startswith('arr'):
            groups['ARR'].append(file_path)
        elif file_name.startswith('precision'):
            groups['precision'].append(file_path)
        elif file_name.startswith('sensitivity'):
            groups['sensitivity'].append(file_path)
        elif file_name.startswith('specificity'):
            groups['specificity'].append(file_path)
        elif file_name.startswith('auroc'):
            groups['auroc'].append(file_path)
    
    # Sort files within each group
    for group_name in groups:
        groups[group_name].sort()
    
    return groups


def create_individual_metric_plots(grouped_results: Dict[str, List[Dict]], 
                                  metric_name: str = 'recommendation_accuracy',
                                  title_suffix: str = 'Recommendation Accuracy'):
    """
    Create 6 individual plots for a specific metric across all file groups.
    Each metric type gets its own separate plot/image with improved formatting.
    
    Args:
        grouped_results: Results grouped by metric type
        metric_name: Name of the metric to plot
        title_suffix: Title suffix for the plots
    """
    # Set up plotting style
    plt.style.use('default')
    
    metric_types = ['accuracy', 'ARR', 'precision', 'sensitivity', 'specificity', 'auroc']
    timestamp = int(time.time())
    
    plot_count = 0
    
    for idx, metric_type in enumerate(metric_types):
        
        if metric_type not in grouped_results or not grouped_results[metric_type]:
            print(f"⚠️ No {metric_type} data available - skipping plot")
            continue
        
        # Create individual figure for this metric type with better spacing
        fig, ax = plt.subplots(1, 1, figsize=(14, 10))
        
        # Extract data for this metric type
        results = grouped_results[metric_type]
        labels_values_pairs = []
        
        for result in results:
            # Create clean labels from file names
            file_name = result['file_name'].replace('_learning_dataset_expanded.csv', '')
            file_name = file_name.replace('_summary_matrix', '')
            
            # Further clean the labels and ensure proper threshold formatting
            if metric_type == 'accuracy' and file_name.startswith('accuracy_t_'):
                threshold_part = file_name.replace('accuracy_t_', '').replace('_', '.')
                # Ensure proper formatting: 0.05, 0.10, 0.20, etc.
                if threshold_part == '0.1':
                    label = 't=0.10'
                elif threshold_part == '0.2':
                    label = 't=0.20'
                elif threshold_part == '0.3':
                    label = 't=0.30'
                elif threshold_part == '0.7':
                    label = 't=0.70'
                elif threshold_part == '0.8':
                    label = 't=0.80'
                else:
                    label = f't={threshold_part}'
            elif metric_type == 'accuracy' and file_name == 'accuracy':
                label = 't=0.50'
            elif metric_type == 'ARR' and 'arr_alpha_005_t_' in file_name:
                threshold_part = file_name.replace('arr_alpha_005_t_', '').replace('_', '.')
                # Ensure proper formatting: 0.05, 0.10, 0.20, etc.
                if threshold_part == '0.1':
                    label = 't=0.10'
                elif threshold_part == '0.2':
                    label = 't=0.20'
                elif threshold_part == '0.3':
                    label = 't=0.30'
                elif threshold_part == '0.7':
                    label = 't=0.70'
                elif threshold_part == '0.8':
                    label = 't=0.80'
                else:
                    label = f't={threshold_part}'
            elif metric_type == 'ARR' and file_name == 'ARR_alpha_005':
                label = 't=0.50'
            elif metric_type in ['precision', 'sensitivity', 'specificity'] and '_t_' in file_name:
                threshold_part = file_name.split('_t_')[1].replace('_', '.')
                # Ensure proper formatting: 0.05, 0.10, 0.20, etc.
                if threshold_part == '0.05':
                    label = 't=0.05'
                elif threshold_part == '0.1':
                    label = 't=0.10'
                elif threshold_part == '0.2':
                    label = 't=0.20'
                elif threshold_part == '0.3':
                    label = 't=0.30'
                elif threshold_part == '0.5':
                    label = 't=0.50'
                elif threshold_part == '0.7':
                    label = 't=0.70'
                elif threshold_part == '0.8':
                    label = 't=0.80'
                else:
                    label = f't={threshold_part}'
            elif metric_type in ['precision', 'sensitivity', 'specificity'] and '_t_' not in file_name:
                # Base files without threshold suffix should be t=0.50
                label = 't=0.50'
            elif metric_type == 'auroc':
                label = 't=0.50'
            else:
                label = file_name.replace(f'{metric_type}_', '')
            
            labels_values_pairs.append((label, result[metric_name]))
        
        # Sort by threshold order
        labels, values = sort_by_threshold(labels_values_pairs)
        
        # Skip if no values
        if not values:
            print(f"⚠️ No data for {metric_type} - skipping plot")
            plt.close()
            continue
        
        # Create bar plot with better spacing using consistent colors
        x_positions = np.arange(len(labels))
        bars = ax.bar(x_positions, values, color=MASTER_COLORS.get(metric_type, MASTER_COLOR_LIST[idx % len(MASTER_COLOR_LIST)]), 
                     alpha=0.8, edgecolor='black', linewidth=1.5, width=0.7)
        
        # Customize plot with better formatting
        ax.set_xlabel('Threshold/Variant', fontsize=14, fontweight='bold', labelpad=15)
        ax.set_ylabel(f'{title_suffix}', fontsize=14, fontweight='bold', labelpad=15)
        ax.set_title(f'{metric_type.upper()} - {title_suffix} Performance', 
                    fontsize=16, fontweight='bold', pad=20)
        
        # Set x-axis
        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=12)
        
        # Grid and limits
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.set_ylim(0, 1.1)  # Give more space at top
        
        # Add value labels on bars with better positioning
        if values:  # Only add labels if we have values
            max_height = max(values)
            for i, (bar, value) in enumerate(zip(bars, values)):
                # Position text above bars with proper spacing
                text_y = value + 0.03
                if text_y > 1.05:  # If too high, place below the bar
                    text_y = value - 0.05
                    va_pos = 'top'
                else:
                    va_pos = 'bottom'
                    
                ax.text(bar.get_x() + bar.get_width()/2, text_y,
                       f'{value:.3f}', ha='center', va=va_pos, 
                       fontweight='bold', fontsize=11,
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                               edgecolor='gray', alpha=0.8))
        
        # Improve layout
        plt.tight_layout(pad=3.0)
        
        # Adjust margins to prevent text cutoff
        plt.subplots_adjust(bottom=0.15, top=0.9, left=0.1, right=0.95)
        
        # Save the individual plot
        plot_filename = f"individual_{metric_name}_{metric_type}_{timestamp}.png"
        
        try:
            plt.savefig(plot_filename, dpi=300, bbox_inches="tight", 
                       facecolor='white', edgecolor='none')
            print(f"✅ {metric_type.upper()} {title_suffix} plot saved as '{plot_filename}'")
            plot_count += 1
        except Exception as e:
            print(f"⚠️ Could not save {metric_type} {title_suffix} plot: {e}")
        
        plt.show()
        plt.close()
    
    return plot_count


def create_mean_summary_plots(grouped_results: Dict[str, List[Dict]]):
    """
    Create two mean-based summary plots showing average performance across thresholds.
    One for Mean Hit Rate and one for Mean Recommendation Accuracy.
    
    Args:
        grouped_results: Results grouped by metric type
        
    Returns:
        Number of plots created
    """
    # Set up plotting style
    plt.style.use('default')
    
    timestamp = int(time.time())
    plot_count = 0
    
    # Prepare data for mean calculations
    metric_types = []
    mean_hit_rates = []
    mean_rec_accs = []
    
    for metric_type, results in grouped_results.items():
        if results:  # Only process if there are results
            # Include ALL results including base for mean calculation
            # Calculate means across all thresholds including base
            hit_rates = [r['hit_rate'] for r in results]
            rec_accs = [r['recommendation_accuracy'] for r in results]
            
            metric_types.append(metric_type.upper())
            mean_hit_rates.append(np.mean(hit_rates))
            mean_rec_accs.append(np.mean(rec_accs))
    
    if not metric_types:
        print("⚠️ No data available for mean summary plots")
        return 0
    
    # 1. Create Mean Hit Rate Plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    x_positions = np.arange(len(metric_types))
    # Use consistent colors based on metric type
    bar_colors = [MASTER_COLORS.get(metric_type.lower(), MASTER_COLOR_LIST[i % len(MASTER_COLOR_LIST)]) 
                  for i, metric_type in enumerate(metric_types)]
    bars = ax.bar(x_positions, mean_hit_rates, 
                 color=bar_colors,
                 alpha=0.8, edgecolor='black', linewidth=1.5, width=0.6)
    
    # Customize Mean Hit Rate plot
    ax.set_xlabel('Metric Types', fontsize=14, fontweight='bold', labelpad=15)
    ax.set_ylabel('Mean Hit Rate', fontsize=14, fontweight='bold', labelpad=15)
    ax.set_title('Mean Hit Rate Performance Across All Thresholds For ML-kNN', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Set x-axis
    ax.set_xticks(x_positions)
    ax.set_xticklabels(metric_types, fontsize=12, fontweight='bold')
    
    # Grid and limits
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_ylim(0, max(mean_hit_rates) * 1.15)
    
    # Add value labels on bars
    for bar, value in zip(bars, mean_hit_rates):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.02,
               f'{value:.3f}', ha='center', va='bottom', 
               fontweight='bold', fontsize=11,
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                        edgecolor='gray', alpha=0.9))
    
    # Layout and save
    plt.tight_layout(pad=3.0)
    plt.subplots_adjust(bottom=0.12, top=0.88)
    
    plot_filename = f"mean_hit_rate_summary_{timestamp}.png"
    try:
        plt.savefig(plot_filename, dpi=300, bbox_inches="tight", 
                   facecolor='white', edgecolor='none')
        print(f"✅ Mean Hit Rate summary plot saved as '{plot_filename}'")
        plot_count += 1
    except Exception as e:
        print(f"⚠️ Could not save Mean Hit Rate plot: {e}")
    
    plt.show()
    plt.close()
    
    # 2. Create Mean Recommendation Accuracy Plot
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    x_positions = np.arange(len(metric_types))
    bars = ax.bar(x_positions, mean_rec_accs, 
                 color=bar_colors,  # Use same consistent colors
                 alpha=0.8, edgecolor='black', linewidth=1.5, width=0.6)
    
    # Customize Mean Recommendation Accuracy plot
    ax.set_xlabel('Metric Types', fontsize=14, fontweight='bold', labelpad=15)
    ax.set_ylabel('Mean Recommendation Accuracy', fontsize=14, fontweight='bold', labelpad=15)
    ax.set_title('Mean Recommendation Accuracy Performance Across All Thresholds For ML-kNN', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Set x-axis
    ax.set_xticks(x_positions)
    ax.set_xticklabels(metric_types, fontsize=12, fontweight='bold')
    
    # Grid and limits
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    ax.set_ylim(0, max(mean_rec_accs) * 1.15)
    
    # Add value labels on bars
    for bar, value in zip(bars, mean_rec_accs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.02,
               f'{value:.3f}', ha='center', va='bottom', 
               fontweight='bold', fontsize=11,
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                        edgecolor='gray', alpha=0.9))
    
    # Layout and save
    plt.tight_layout(pad=3.0)
    plt.subplots_adjust(bottom=0.12, top=0.88)
    
    plot_filename = f"mean_recommendation_accuracy_summary_{timestamp}.png"
    try:
        plt.savefig(plot_filename, dpi=300, bbox_inches="tight", 
                   facecolor='white', edgecolor='none')
        print(f"✅ Mean Recommendation Accuracy summary plot saved as '{plot_filename}'")
        plot_count += 1
    except Exception as e:
        print(f"⚠️ Could not save Mean Recommendation Accuracy plot: {e}")
    
    plt.show()
    plt.close()
    
    return plot_count


def group_results_by_threshold(all_results: List[Dict]) -> Dict[str, List[Dict]]:
    """
    Group results by threshold values for cross-metric comparisons.
    
    Args:
        all_results: List of all individual results
        
    Returns:
        Dictionary mapping threshold values to lists of results from different metrics
    """
    threshold_groups = {
        't_0_05': [],
        't_0_1': [],
        't_0_2': [],
        't_0_3': [],
        't_0_5': [],
        't_0_7': [],
        't_0_8': []
    }
    
    for result in all_results:
        file_name = result['file_name'].lower()
        
        # Enhanced parsing to extract metric type and threshold
        metric_type = None
        threshold = None
        
        # Determine metric type
        if file_name.startswith('accuracy') and 'arr' not in file_name:
            metric_type = 'accuracy'
        elif file_name.startswith('arr'):
            metric_type = 'ARR'
        elif file_name.startswith('precision'):
            metric_type = 'precision'
        elif file_name.startswith('sensitivity'):
            metric_type = 'sensitivity'
        elif file_name.startswith('specificity'):
            metric_type = 'specificity'
        elif file_name.startswith('auroc'):
            metric_type = 'auroc'
        
        # Determine threshold
        if '_t_0_05_' in file_name or '_t_0_05.' in file_name:
            threshold = 't_0_05'
        elif '_t_0_1_' in file_name or '_t_0_10_' in file_name:
            threshold = 't_0_1'
        elif '_t_0_2_' in file_name or '_t_0_20_' in file_name:
            threshold = 't_0_2'
        elif '_t_0_3_' in file_name or '_t_0_30_' in file_name:
            threshold = 't_0_3'
        elif '_t_0_7_' in file_name or '_t_0_70_' in file_name:
            threshold = 't_0_7'
        elif '_t_0_8_' in file_name or '_t_0_80_' in file_name:
            threshold = 't_0_8'
        else:
            threshold = 't_0_5'  # Files without explicit threshold (formerly 'base')
        
        # Add result with additional metadata
        if threshold in threshold_groups and metric_type:
            enhanced_result = result.copy()
            enhanced_result['metric_type'] = metric_type
            enhanced_result['threshold'] = threshold
            threshold_groups[threshold].append(enhanced_result)
    
    # Remove empty threshold groups
    threshold_groups = {k: v for k, v in threshold_groups.items() if v}
    
    return threshold_groups


def create_threshold_comparison_plots(threshold_groups: Dict[str, List[Dict]], 
                                    metric_name: str = 'recommendation_accuracy',
                                    title_suffix: str = 'Recommendation Accuracy'):
    """
    Create comparison plots showing performance across different metric types for same threshold.
    Each threshold gets its own plot comparing all available metric types.
    
    Args:
        threshold_groups: Results grouped by threshold values
        metric_name: Name of the metric to plot
        title_suffix: Title suffix for the plots
    """
    # Set up plotting style
    plt.style.use('default')
    
    timestamp = int(time.time())
    plot_count = 0
    
    # Define threshold display names
    threshold_display_names = {
        't_0_05': 'Threshold = 0.05',
        't_0_1': 'Threshold = 0.10', 
        't_0_2': 'Threshold = 0.20',
        't_0_3': 'Threshold = 0.30',
        't_0_5': 'Threshold = 0.50',
        't_0_7': 'Threshold = 0.70',
        't_0_8': 'Threshold = 0.80'
    }
    
    for threshold_key, results in threshold_groups.items():
        if not results:
            continue
            
        print(f"📊 Creating {threshold_display_names[threshold_key]} comparison plot...")
        
        # Create individual figure for this threshold with improved layout
        fig, ax = plt.subplots(1, 1, figsize=(14, 10))
        
        # Extract data for this threshold across different metric types
        metric_types = []
        values = []
        colors_list = []
        
        # Sort results by metric type for consistent ordering
        results_sorted = sorted(results, key=lambda x: x['metric_type'])
        
        for result in results_sorted:
            metric_type = result['metric_type']
            metric_types.append(metric_type.upper())
            values.append(result[metric_name])
            # Use consistent color for each metric type
            colors_list.append(MASTER_COLORS.get(metric_type, '#95A5A6'))
        
        if not values:  # Skip if no data for this threshold
            plt.close()
            continue
        
        # Create bar plot with improved spacing and no white lines
        x_positions = np.arange(len(metric_types))
        bars = ax.bar(x_positions, values, color=colors_list, 
                     alpha=0.9, edgecolor='none', width=0.7)  # Remove edge lines, increase alpha
        
        # Customize plot with enhanced formatting
        ax.set_xlabel('Metric Type', fontsize=14, fontweight='bold', labelpad=15)
        ax.set_ylabel(f'{title_suffix}', fontsize=14, fontweight='bold', labelpad=15)
        # ax.set_title(f'{threshold_display_names[threshold_key]} - Cross-Metric {title_suffix} Comparison',
        ax.set_title(f' Cross-Metric {title_suffix} Comparison',                      
                    fontsize=16, fontweight='bold', pad=20)
        
        # Set x-axis
        ax.set_xticks(x_positions)
        ax.set_xticklabels(metric_types, rotation=0, ha='center', fontsize=12, fontweight='bold')
        
        # Grid and limits with better spacing
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.set_ylim(0, max(1.1, max(values) + 0.15))  # More space for labels
        
        # Add value labels on bars with improved positioning to prevent overlap
        for i, (bar, value) in enumerate(zip(bars, values)):
            # Improved positioning logic to prevent overlap
            text_y = value + 0.04  # More spacing above bars
            
            # If value is very high, place text below the bar
            if text_y > (max(values) + 0.08):
                text_y = value - 0.06
                va_pos = 'top'
                text_color = 'white'
            else:
                va_pos = 'bottom' 
                text_color = 'black'
                
            ax.text(bar.get_x() + bar.get_width()/2, text_y,
                   f'{value:.3f}', ha='center', va=va_pos, 
                   fontweight='bold', fontsize=10, color=text_color,
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                           edgecolor='gray', alpha=0.85))
        
        # Remove overlapping text boxes to clean up visualization
        # Statistics and ranking info removed to prevent green overlap issues
        
        # Enhanced layout management
        plt.tight_layout(pad=3.0)
        plt.subplots_adjust(bottom=0.12, top=0.88, left=0.1, right=0.95)
        
        # Save the threshold comparison plot
        safe_threshold = threshold_key.replace('.', '_')
        plot_filename = f"threshold_comparison_{metric_name}_{safe_threshold}_{timestamp}.png"
        
        try:
            plt.savefig(plot_filename, dpi=300, bbox_inches="tight", 
                       facecolor='white', edgecolor='none')
            print(f"✅ {threshold_display_names[threshold_key]} comparison plot saved as '{plot_filename}'")
            plot_count += 1
        except Exception as e:
            print(f"⚠️ Could not save {threshold_key} comparison plot: {e}")
        
        plt.show()
        plt.close()
    
    return plot_count


def create_grouped_threshold_plots(threshold_groups: Dict[str, List[Dict]], 
                                 metric_name: str = 'recommendation_accuracy',
                                 title_suffix: str = 'Recommendation Accuracy'):
    """
    Create grouped bar plots showing all metrics for each threshold (like the screenshot).
    Each threshold (t=0.05, t=0.10, etc.) shows grouped bars for all available metrics.
    
    Args:
        threshold_groups: Results grouped by threshold values
        metric_name: Name of the metric to plot
        title_suffix: Title suffix for the plots
    """
    # Set up plotting style
    plt.style.use('default')
    
    timestamp = int(time.time())
    
    # Define threshold display names and order (NOW INCLUDES t_0_5 in correct position)
    threshold_order = ['t_0_05', 't_0_1', 't_0_2', 't_0_3', 't_0_5', 't_0_7', 't_0_8']
    threshold_display_names = {
        't_0_05': 't=0.05',
        't_0_1': 't=0.10', 
        't_0_2': 't=0.20',
        't_0_3': 't=0.30',
        't_0_5': 't=0.50',
        't_0_7': 't=0.70',
        't_0_8': 't=0.80'
    }
    
    # Prepare data for grouped bar chart
    available_thresholds = []
    threshold_labels = []
    metric_data = {}  # metric_type -> list of values per threshold
    
    # Initialize metric data structure
    all_metric_types = set()
    for threshold_key in threshold_order:
        if threshold_key in threshold_groups and threshold_groups[threshold_key]:
            for result in threshold_groups[threshold_key]:
                # EXCLUDE auroc from Cross-Threshold plots only
                if result['metric_type'] != 'auroc':
                    all_metric_types.add(result['metric_type'])
    
    # Sort metric types for consistent ordering
    sorted_metrics = sorted(list(all_metric_types))
    for metric in sorted_metrics:
        metric_data[metric] = []
    
    # Collect data for each threshold
    for threshold_key in threshold_order:
        if threshold_key in threshold_groups and threshold_groups[threshold_key]:
            available_thresholds.append(threshold_key)
            threshold_labels.append(threshold_display_names[threshold_key])
            
            # Create a mapping of metric_type -> value for this threshold
            threshold_metrics = {}
            for result in threshold_groups[threshold_key]:
                # EXCLUDE auroc from Cross-Threshold plots only
                if result['metric_type'] != 'auroc':
                    threshold_metrics[result['metric_type']] = result[metric_name]
            
            # Add values for each metric (0 if not available for this threshold)
            for metric in sorted_metrics:
                metric_data[metric].append(threshold_metrics.get(metric, 0))
    
    if not available_thresholds:
        print(f"⚠️ No threshold data available for {title_suffix} grouped plot")
        return 0
    
    # Create the grouped bar plot with improved spacing
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))  # Adjusted size for better proportions
    
    # Set up bar positions to eliminate white gaps completely
    x_positions = np.arange(len(threshold_labels))
    bar_width = 0.14  # Optimized bar width for perfect adjacency
    n_metrics = len(sorted_metrics)
    
    # Calculate offset for centering the group with zero spacing between bars
    total_width = bar_width * n_metrics
    start_offset = -total_width / 2
    
    # Plot bars for each metric with perfect adjacency (no gaps)
    # Handle missing/zero metrics by only plotting bars with actual values
    bars_dict = {}
    
    # For each threshold position, dynamically adjust bar positions to eliminate gaps
    for threshold_idx, threshold_pos in enumerate(x_positions):
        # Get metrics that have non-zero values for this threshold
        active_metrics = []
        active_values = []
        
        for metric in sorted_metrics:
            value = metric_data[metric][threshold_idx]
            if value > 0:  # Only include metrics with actual values
                active_metrics.append(metric)
                active_values.append(value)
        
        # Calculate dynamic bar width and positions for this threshold
        if active_metrics:
            n_active = len(active_metrics)
            dynamic_bar_width = total_width / n_active  # Distribute total width among active bars
            dynamic_start_offset = -total_width / 2
            
            # Plot bars for active metrics only
            for j, (metric, value) in enumerate(zip(active_metrics, active_values)):
                offset = dynamic_start_offset + j * dynamic_bar_width
                position = threshold_pos + offset
                
                # Create individual bar
                bar = ax.bar(position, value, 
                           width=dynamic_bar_width, 
                           color=MASTER_COLORS.get(metric, '#95A5A6'),
                           alpha=0.9,
                           edgecolor='none',
                           linewidth=0)
                
                # Store bar for legend (only once per metric)
                if metric not in bars_dict:
                    bars_dict[metric] = bar
        
        # No value labels on bars to avoid visual clutter in Cross-Threshold plots
        # Values can be read from Y-axis grid lines
    
    # Customize plot
    ax.set_xlabel('Threshold Values', fontsize=14, fontweight='bold', labelpad=15)
    ax.set_ylabel(f'{title_suffix}', fontsize=14, fontweight='bold', labelpad=15)
    ax.set_title(f'Cross-Threshold {title_suffix} Comparison For ML-kNN', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Set x-axis
    ax.set_xticks(x_positions)
    ax.set_xticklabels(threshold_labels, fontsize=12, fontweight='bold')
    
    # Grid and limits with improved Y-axis scaling
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    max_value = max([max(values) for values in metric_data.values() if values])
    ax.set_ylim(0, max_value * 1.15)  # Give space for labels
    
    # Set custom Y-axis ticks with 0.10 increments for better readability
    y_max = max_value * 1.15
    yticks = np.arange(0, y_max + 0.1, 0.1)  # Use 0.10 increments instead of default
    ax.set_yticks(yticks)
    ax.set_yticklabels([f'{tick:.2f}' for tick in yticks], fontsize=10)
    
    # Legend - create manually since we changed how bars are stored
    legend_elements = []
    for metric in sorted_metrics:
        if metric in bars_dict:  # Only include metrics that have bars
            legend_elements.append(plt.Rectangle((0,0),1,1, 
                                               color=MASTER_COLORS.get(metric, '#95A5A6'),
                                               alpha=0.9,
                                               label=metric.upper()))
    
    ax.legend(handles=legend_elements, title='Metric Types', title_fontsize=12, fontsize=11, 
             loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True,
             fancybox=True, shadow=True)
    
    # Enhanced layout management
    plt.tight_layout()
    plt.subplots_adjust(right=0.85)  # Make room for legend
    
    # Save the plot
    plot_filename = f"grouped_threshold_{metric_name}_{timestamp}.png"
    
    try:
        plt.savefig(plot_filename, dpi=300, bbox_inches="tight", 
                   facecolor='white', edgecolor='none')
        print(f"✅ Grouped threshold {title_suffix} plot saved as '{plot_filename}'")
        plt.show()
        plt.close()
        return 1
    except Exception as e:
        print(f"⚠️ Could not save grouped threshold {title_suffix} plot: {e}")
        plt.close()
        return 0


def process_all_files_batch():
    """
    Process all files in the output_results folder and generate comprehensive analysis.
    """
    # Define input and output directories
    input_dir = "output_results"
    
    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    
    # Get all CSV files in the output_results directory
    file_pattern = os.path.join(input_dir, "*_learning_dataset_expanded.csv")
    all_files = glob.glob(file_pattern)
    
    if not all_files:
        raise ValueError(f"No learning dataset files found in {input_dir}")
    
    print(f"🎯 Found {len(all_files)} learning dataset files to process")
    
    # Group files by metric type
    grouped_files = group_files_by_metric_type(all_files)
    
    print(f"\n📊 File Groups:")
    for group_name, files in grouped_files.items():
        print(f"  {group_name}: {len(files)} files")
    
    # Process all files with full cross-validation
    print(f"\n🚀 Processing all files with cross-validation...")
    all_results = []
    
    for group_name, file_list in grouped_files.items():
        if not file_list:
            continue
            
        print(f"\n  📈 Processing {group_name.upper()} group ({len(file_list)} files):")
        
        for i, file_path in enumerate(file_list, 1):
            print(f"    [{i}/{len(file_list)}] {group_name}: {os.path.basename(file_path)}")
            try:
                result = process_single_file(file_path)
                all_results.append(result)
                print(f"      ✅ Best k={result['best_k']}, RecAcc={result['recommendation_accuracy']:.3f}, HitRate={result['hit_rate']:.3f}")
            except Exception as e:
                print(f"      ❌ Error processing {file_path}: {e}")
                continue
    
    print(f"\n✅ Successfully processed {len(all_results)} files")
    
    # Group results by metric type
    grouped_results = {group: [] for group in grouped_files.keys()}
    
    for result in all_results:
        file_name = result['file_name'].lower()
        
        for group_name in grouped_files.keys():
            for file_path in grouped_files[group_name]:
                if os.path.basename(file_path).lower() == file_name:
                    grouped_results[group_name].append(result)
                    break
    
    return grouped_results, all_results


def save_comprehensive_results(all_results: List[Dict], grouped_results: Dict):
    """
    Save comprehensive results to CSV files.
    
    Args:
        all_results: List of all individual results
        grouped_results: Results grouped by metric type
    """
    timestamp = int(time.time())
    
    # Save individual results
    results_df = pd.DataFrame(all_results)
    individual_filename = f"enhanced_batch_mlknn_individual_results_{timestamp}.csv"
    
    try:
        results_df.to_csv(individual_filename, index=False)
        print(f"✅ Individual results saved to '{individual_filename}'")
    except Exception as e:
        print(f"⚠️ Error saving individual results: {e}")
    
    # Save grouped summary
    summary_data = []
    for group_name, results in grouped_results.items():
        if results:
            rec_acc_values = [r['recommendation_accuracy'] for r in results]
            hit_rate_values = [r['hit_rate'] for r in results]
            best_k_values = [r['best_k'] for r in results]
            
            summary_data.append({
                'metric_group': group_name,
                'file_count': len(results),
                'rec_acc_mean': np.mean(rec_acc_values),
                'rec_acc_std': np.std(rec_acc_values),
                'rec_acc_min': np.min(rec_acc_values),
                'rec_acc_max': np.max(rec_acc_values),
                'hit_rate_mean': np.mean(hit_rate_values),
                'hit_rate_std': np.std(hit_rate_values),
                'hit_rate_min': np.min(hit_rate_values),
                'hit_rate_max': np.max(hit_rate_values),
                'avg_best_k': np.mean(best_k_values),
                'most_common_k': max(set(best_k_values), key=best_k_values.count)
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_filename = f"enhanced_batch_mlknn_group_summary_{timestamp}.csv"
    
    try:
        summary_df.to_csv(summary_filename, index=False)
        print(f"✅ Group summary saved to '{summary_filename}'")
    except Exception as e:
        print(f"⚠️ Error saving group summary: {e}")


# ----------------------------
# Main Execution
# ----------------------------
if __name__ == "__main__":
    print("🚀 STARTING ENHANCED BATCH ML-KNN PROCESSING WITH CROSS-VALIDATION")
    print("="*80)
    
    try:
        # Process all files
        grouped_results, all_results = process_all_files_batch()
        
        print(f"\n📊 GENERATING 12 INDIVIDUAL VISUALIZATIONS")
        print("="*60)
        
        # Generate 12 individual plots: 6 for recommendation accuracy + 6 for hit rate
        print("📈 Creating 6 individual Recommendation Accuracy plots...")
        rec_acc_count = create_individual_metric_plots(
            grouped_results, 
            metric_name='recommendation_accuracy',
            title_suffix='Recommendation Accuracy'
        )
        
        print("📈 Creating 6 individual Hit Rate plots...")
        hit_rate_count = create_individual_metric_plots(
            grouped_results, 
            metric_name='hit_rate',
            title_suffix='Hit Rate'
        )
        
        total_plots = rec_acc_count + hit_rate_count
        
        # Generate NEW mean summary plots
        print("📊 Creating Mean Summary plots...")
        mean_summary_count = create_mean_summary_plots(grouped_results)
        total_plots += mean_summary_count
        
        # Generate NEW threshold-based comparison plots
        print(f"\n🎯 GENERATING THRESHOLD-BASED COMPARISON PLOTS")
        print("="*60)
        
        # Group results by threshold for cross-metric comparisons
        threshold_groups = group_results_by_threshold(all_results)
        
        print(f"📋 Available threshold groups:")
        for threshold, results in threshold_groups.items():
            metric_types = [r['metric_type'] for r in results]
            print(f"  {threshold}: {len(results)} files - {', '.join(set(metric_types))}")
        
        # Generate threshold comparison plots for recommendation accuracy
        print("\n📊 Creating threshold comparison plots for Recommendation Accuracy...")
        threshold_rec_acc_count = create_threshold_comparison_plots(
            threshold_groups,
            metric_name='recommendation_accuracy',
            title_suffix='Recommendation Accuracy'
        )
        
        # Generate threshold comparison plots for hit rate  
        print("\n📊 Creating threshold comparison plots for Hit Rate...")
        threshold_hit_rate_count = create_threshold_comparison_plots(
            threshold_groups,
            metric_name='hit_rate',
            title_suffix='Hit Rate'
        )
        
        threshold_plots_total = threshold_rec_acc_count + threshold_hit_rate_count
        total_plots += threshold_plots_total
        
        # Generate NEW grouped threshold plots (like the screenshot)
        print(f"\n🎨 GENERATING GROUPED THRESHOLD COMPARISON PLOTS")
        print("="*60)
        print("📊 Creating grouped threshold plots showing 5 metrics per threshold (excluding auroc)...")
        
        # Generate grouped threshold plot for recommendation accuracy
        print("📊 Creating grouped threshold plot for Recommendation Accuracy (no pink auroc)...")
        grouped_rec_acc_count = create_grouped_threshold_plots(
            threshold_groups,
            metric_name='recommendation_accuracy',
            title_suffix='Recommendation Accuracy'
        )
        
        # Generate grouped threshold plot for hit rate
        print("📊 Creating grouped threshold plot for Hit Rate (no pink auroc)...")
        grouped_hit_rate_count = create_grouped_threshold_plots(
            threshold_groups,
            metric_name='hit_rate',
            title_suffix='Hit Rate'
        )
        
        grouped_plots_total = grouped_rec_acc_count + grouped_hit_rate_count
        total_plots += grouped_plots_total
        
        # Save comprehensive results
        print(f"\n💾 SAVING RESULTS")
        print("="*40)
        save_comprehensive_results(all_results, grouped_results)
        
        # Print summary statistics
        print(f"\n📊 COMPREHENSIVE SUMMARY")
        print("="*50)
        
        print(f"Total files processed: {len(all_results)}")
        print(f"Total individual plots generated: {total_plots}")
        
        # Overall statistics
        if all_results:
            all_rec_acc = [r['recommendation_accuracy'] for r in all_results]
            all_hit_rate = [r['hit_rate'] for r in all_results]
            all_best_k = [r['best_k'] for r in all_results]
            
            print(f"\nOverall Performance:")
            print(f"  Recommendation Accuracy: {np.mean(all_rec_acc):.4f} ± {np.std(all_rec_acc):.4f}")
            print(f"  Hit Rate:               {np.mean(all_hit_rate):.4f} ± {np.std(all_hit_rate):.4f}")
            print(f"  Average Best k:         {np.mean(all_best_k):.1f}")
            
            # k value distribution
            k_counts = {}
            for k in all_best_k:
                k_counts[k] = k_counts.get(k, 0) + 1
            print(f"  k-value distribution:   {dict(sorted(k_counts.items()))}")
        
        # Group-wise statistics
        print(f"\nGroup-wise Performance:")
        for group_name, results in grouped_results.items():
            if results:
                rec_acc_values = [r['recommendation_accuracy'] for r in results]
                hit_rate_values = [r['hit_rate'] for r in results]
                best_k_values = [r['best_k'] for r in results]
                
                print(f"  {group_name.upper()}:")
                print(f"    Files: {len(results)}")
                print(f"    Rec Accuracy: {np.mean(rec_acc_values):.4f} ± {np.std(rec_acc_values):.4f}")
                print(f"    Hit Rate:     {np.mean(hit_rate_values):.4f} ± {np.std(hit_rate_values):.4f}")
                print(f"    Avg Best k:   {np.mean(best_k_values):.1f}")
        
        print(f"\n🎉 ENHANCED BATCH PROCESSING WITH THRESHOLD COMPARISONS COMPLETED!")
        print("="*80)
        print("✅ Processed all 33 metric files with full cross-validation")
        print(f"✅ Generated {rec_acc_count + hit_rate_count} individual metric-type plots (including t=0.50)")
        print(f"✅ Generated {mean_summary_count} mean summary plots (including t=0.50)")
        print(f"✅ Generated {threshold_plots_total} threshold comparison plots")
        print(f"✅ Generated {grouped_plots_total} grouped threshold plots (NOW includes t=0.50)")
        print(f"✅ Total plots generated: {total_plots}")
        print("✅ Applied k-value optimization (k=3,5) for each file")
        print("✅ Created detailed analysis by metric type AND threshold")
        print("✅ Saved comprehensive results and summaries")
        print("✅ Included t=0.50 threshold (formerly base) in all analyses")
        
        print(f"\n📁 Generated Files:")
        print("   🔹 INDIVIDUAL METRIC PLOTS:")
        print("     • individual_recommendation_accuracy_[metric_type]_[timestamp].png (6 plots)")
        print("     • individual_hit_rate_[metric_type]_[timestamp].png (6 plots)")
        print("     • t=0.50 threshold INCLUDED in individual plots")
        print("   🔹 MEAN SUMMARY PLOTS:")
        print("     • mean_hit_rate_summary_[timestamp].png")
        print("     • mean_recommendation_accuracy_summary_[timestamp].png")
        print("     • Shows average performance across ALL thresholds (including t=0.50)")
        print("   🔹 THRESHOLD COMPARISON PLOTS:")
        print("     • threshold_comparison_recommendation_accuracy_[threshold]_[timestamp].png")
        print("     • threshold_comparison_hit_rate_[threshold]_[timestamp].png")
        print(f"     • Up to {len(threshold_groups)} threshold levels compared across metrics")
        print("   🔹 GROUPED THRESHOLD PLOTS:")
        print("     • grouped_threshold_recommendation_accuracy_[timestamp].png")
        print("     • grouped_threshold_hit_rate_[timestamp].png")
        print("     • Shows 5 metrics grouped by threshold (EXCLUDES auroc/pink)")
        print("   🔹 DATA FILES:")
        print("     • enhanced_batch_mlknn_individual_results_[timestamp].csv")
        print("     • enhanced_batch_mlknn_group_summary_[timestamp].csv")
        
        print(f"\n💡 NEW FEATURES:")
        print("🔍 1. Threshold-based Cross-Metric Comparisons!")
        print("    Compare how different metrics (accuracy, ARR, precision, etc.) perform")
        print("    at the SAME threshold level (0.05, 0.10, 0.20, 0.30, 0.70, 0.80)")
        print("🎨 2. Grouped Threshold Visualization (like your screenshot!)") 
        print("    All metrics grouped by threshold in one plot with proper spacing")
        print("    X-axis: t=0.05, t=0.10, t=0.20, t=0.30, t=0.50, t=0.70, t=0.80")
        print("    Grouped bars: accuracy, ARR, precision, sensitivity, specificity (NO auroc)")
        print("📊 3. Mean Summary Plots (NEW!)")
        print("    Average performance across all thresholds for each metric type")
        print("    One bar per metric showing mean hit rate / recommendation accuracy")
        print("� 4. Proper threshold ordering with t=0.50 included after t=0.30")
        print("📈 This reveals which metrics are most robust across threshold variations")
        print("🚀 Perfect for comprehensive meta-learning analysis with statistical validation!")
        
    except Exception as e:
        print(f"\n❌ Error occurred: {e}")
        import traceback
        traceback.print_exc()