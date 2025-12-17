"""
Модуль допоміжних функцій для нормалізації тексту та розрахунку метрик.
"""
import re

def normalize_text_fragment(text):
    """
    Normalizes a text fragment for consistent comparison.
    Converts text to lowercase and replaces multiple spaces with a single space.
    """
    return re.sub(r'\s+', ' ', text.strip().lower())

def calculate_metrics(system_predictions, ground_truth_ambiguities):
    """
    Calculates Precision, Recall, F1-score for ambiguity detection, and classification accuracy.
    """
    # Prepare ground truth dictionary
    gt_fragments = {
        normalize_text_fragment(gt['text_fragment']): {
            'classification_type': gt.get('classification_type', 'Unknown'),
            'is_ambiguous': gt.get('is_ambiguous', False)
        }
        for gt in ground_truth_ambiguities
    }

    # Filter system predictions (only those identified as ambiguous)
    system_identified_ambiguities = [
        p for p in system_predictions
        if p.get('confidence_score', 0.0) >= 0.5 and p.get('classification_type', 'No Ambiguity') != 'No Ambiguity'
    ]

    true_positives = 0
    false_positives = 0
    false_negatives = 0

    # Detection Metrics
    for pred in system_identified_ambiguities:
        normalized_pred_fragment = normalize_text_fragment(pred['text_fragment'])
        matched = False
        for gt_norm_fragment, gt_data in gt_fragments.items():
            if gt_data['is_ambiguous'] and (gt_norm_fragment in normalized_pred_fragment or normalized_pred_fragment in gt_norm_fragment):
                true_positives += 1
                matched = True
                break
        if not matched:
            false_positives += 1

    for gt_norm_fragment, gt_data in gt_fragments.items():
        if gt_data['is_ambiguous']:
            detected = False
            for pred in system_identified_ambiguities:
                normalized_pred_fragment = normalize_text_fragment(pred['text_fragment'])
                if gt_norm_fragment in normalized_pred_fragment or normalized_pred_fragment in gt_norm_fragment:
                    detected = True
                    break
            if not detected:
                false_negatives += 1

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    # Classification Accuracy
    correct_classifications = 0
    total_classified = 0

    for pred in system_identified_ambiguities:
        normalized_pred_fragment = normalize_text_fragment(pred['text_fragment'])
        predicted_class = pred.get('classification_type')

        for gt_norm_fragment, gt_data in gt_fragments.items():
            if gt_data['is_ambiguous'] and (gt_norm_fragment in normalized_pred_fragment or normalized_pred_fragment in gt_norm_fragment):
                total_classified += 1
                if predicted_class == gt_data['classification_type']:
                    correct_classifications += 1
                break

    classification_accuracy = correct_classifications / total_classified if total_classified > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "classification_accuracy": classification_accuracy
    }