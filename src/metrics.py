"""
Evaluation metrics for anomaly detection.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, roc_curve, precision_recall_curve
)


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Calculate comprehensive anomaly detection metrics.
    
    Args:
        y_true: True binary labels (0: normal, 1: anomaly)
        y_pred: Predicted binary labels
        y_scores: Anomaly scores (optional, for ROC-AUC and PR-AUC)
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Basic classification metrics
    metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['true_positives'] = int(tp)
    metrics['false_positives'] = int(fp)
    metrics['true_negatives'] = int(tn)
    metrics['false_negatives'] = int(fn)
    
    # Specificity and accuracy
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    metrics['accuracy'] = (tp + tn) / (tp + tn + fp + fn)
    
    # ROC-AUC and PR-AUC (if scores provided)
    if y_scores is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_scores)
        except ValueError:
            metrics['roc_auc'] = 0.0
        
        try:
            metrics['pr_auc'] = average_precision_score(y_true, y_scores)
        except ValueError:
            metrics['pr_auc'] = 0.0
    
    return metrics


def predict_from_scores(
    scores: np.ndarray,
    threshold: float
) -> np.ndarray:
    """Convert anomaly scores to binary predictions.

    Args:
        scores: Anomaly scores where larger values are more anomalous.
        threshold: Score threshold for anomaly predictions.

    Returns:
        Binary predictions (0: normal, 1: anomaly).
    """
    return (scores >= threshold).astype(int)


def calculate_early_detection_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    unit_ids: np.ndarray,
    window_size: int = 10
) -> Dict[str, float]:
    """
    Calculate early detection metric: how many cycles before failure
    the model starts consistently detecting anomalies.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted binary labels
        unit_ids: Unit identifiers for each sample
        window_size: Window size for "consistent" detection
        
    Returns:
        Dictionary with early detection metrics
    """
    early_detection_cycles = []
    
    for unit_id in np.unique(unit_ids):
        # Get data for this unit
        unit_mask = unit_ids == unit_id
        unit_true = y_true[unit_mask]
        unit_pred = y_pred[unit_mask]
        
        # Find where true anomalies start
        anomaly_indices = np.where(unit_true == 1)[0]
        if len(anomaly_indices) == 0:
            continue
        
        first_true_anomaly = anomaly_indices[0]
        
        # Find where predictions start being consistently positive
        for i in range(len(unit_pred) - window_size + 1):
            window = unit_pred[i:i + window_size]
            if np.mean(window) >= 0.5:  # At least 50% of window is anomaly
                cycles_early = first_true_anomaly - i
                if cycles_early >= 0:  # Only count if detected before or at true anomaly
                    early_detection_cycles.append(cycles_early)
                break
    
    if len(early_detection_cycles) == 0:
        return {
            'mean_early_detection': 0.0,
            'median_early_detection': 0.0,
            'detection_rate': 0.0
        }
    
    return {
        'mean_early_detection': float(np.mean(early_detection_cycles)),
        'median_early_detection': float(np.median(early_detection_cycles)),
        'detection_rate': len(early_detection_cycles) / len(np.unique(unit_ids))
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    metric: str = 'f1'
) -> Tuple[float, float]:
    """
    Find optimal threshold for anomaly detection based on a metric.
    
    Args:
        y_true: True binary labels
        y_scores: Anomaly scores
        metric: Metric to optimize ('f1', 'precision', 'recall')
        
    Returns:
        Tuple of (optimal_threshold, best_metric_value)
    """
    # Get precision-recall curve
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    
    if metric == 'f1':
        # Calculate F1 scores
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        best_idx = np.argmax(f1_scores)
        best_metric = f1_scores[best_idx]
    elif metric == 'precision':
        best_idx = np.argmax(precisions)
        best_metric = precisions[best_idx]
    elif metric == 'recall':
        best_idx = np.argmax(recalls)
        best_metric = recalls[best_idx]
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    # Handle edge case where best_idx is at the end
    if best_idx >= len(thresholds):
        best_threshold = thresholds[-1]
    else:
        best_threshold = thresholds[best_idx]
    
    return float(best_threshold), float(best_metric)


def calculate_threshold_percentile(
    scores: np.ndarray,
    percentile: float = 95.0
) -> float:
    """
    Calculate threshold based on percentile of scores.
    
    Args:
        scores: Anomaly scores
        percentile: Percentile value (0-100)
        
    Returns:
        Threshold value
    """
    return float(np.percentile(scores, percentile))


def smooth_predictions(
    predictions: np.ndarray,
    window_size: int = 5
) -> np.ndarray:
    """
    Smooth binary predictions using moving average.
    
    Args:
        predictions: Binary predictions
        window_size: Size of smoothing window
        
    Returns:
        Smoothed predictions
    """
    if len(predictions) < window_size:
        return predictions
    
    # Convert to float for averaging
    pred_float = predictions.astype(float)
    
    # Apply moving average
    smoothed = np.convolve(pred_float, np.ones(window_size) / window_size, mode='same')
    
    # Convert back to binary (threshold at 0.5)
    return (smoothed >= 0.5).astype(int)


def filter_short_anomalies(
    predictions: np.ndarray,
    min_duration: int = 3
) -> np.ndarray:
    """
    Filter out anomaly sequences shorter than minimum duration.
    
    Args:
        predictions: Binary predictions
        min_duration: Minimum consecutive anomalies to keep
        
    Returns:
        Filtered predictions
    """
    filtered = predictions.copy()
    
    # Find anomaly sequences
    in_anomaly = False
    start_idx = 0
    
    for i in range(len(predictions)):
        if predictions[i] == 1 and not in_anomaly:
            # Start of anomaly sequence
            in_anomaly = True
            start_idx = i
        elif predictions[i] == 0 and in_anomaly:
            # End of anomaly sequence
            duration = i - start_idx
            if duration < min_duration:
                # Remove short anomaly
                filtered[start_idx:i] = 0
            in_anomaly = False
    
    # Handle case where anomaly extends to end
    if in_anomaly:
        duration = len(predictions) - start_idx
        if duration < min_duration:
            filtered[start_idx:] = 0
    
    return filtered


def print_metrics_report(metrics: Dict[str, float], title: str = "Metrics Report") -> None:
    """
    Print formatted metrics report.
    
    Args:
        metrics: Dictionary of metrics
        title: Report title
    """
    print("\n" + "=" * 60)
    print(f"{title:^60}")
    print("=" * 60)
    
    # Classification metrics
    if 'precision' in metrics:
        print(f"Precision:        {metrics['precision']:.4f}")
    if 'recall' in metrics:
        print(f"Recall:           {metrics['recall']:.4f}")
    if 'f1' in metrics:
        print(f"F1-Score:         {metrics['f1']:.4f}")
    if 'accuracy' in metrics:
        print(f"Accuracy:         {metrics['accuracy']:.4f}")
    if 'specificity' in metrics:
        print(f"Specificity:      {metrics['specificity']:.4f}")
    
    print("-" * 60)
    
    # Confusion matrix
    if 'true_positives' in metrics:
        print(f"True Positives:   {metrics['true_positives']}")
        print(f"False Positives:  {metrics['false_positives']}")
        print(f"True Negatives:   {metrics['true_negatives']}")
        print(f"False Negatives:  {metrics['false_negatives']}")
    
    print("-" * 60)
    
    # AUC metrics
    if 'roc_auc' in metrics:
        print(f"ROC-AUC:          {metrics['roc_auc']:.4f}")
    if 'pr_auc' in metrics:
        print(f"PR-AUC:           {metrics['pr_auc']:.4f}")
    
    # Early detection metrics
    if 'mean_early_detection' in metrics:
        print("-" * 60)
        print(f"Mean Early Detection:   {metrics['mean_early_detection']:.2f} cycles")
        print(f"Median Early Detection: {metrics['median_early_detection']:.2f} cycles")
        print(f"Detection Rate:         {metrics['detection_rate']:.2%}")
    
    print("=" * 60 + "\n")
