import numpy as np
from sklearn.metrics import roc_auc_score
from typing import Dict, List, Optional, Union

TARGET_COLUMNS = [
    "ACL",
    "MCL",
    "Medial Meniscus",
    "Lateral Meniscus",
    "Medial OA",
    "Lateral OA",
    "PF OA",
    "Effusion",
    "Synovitis",
    "Baker's",
    "Contusion",
    "Fracture"
]

def compute_competition_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Optional[List[str]] = None
) -> Dict[str, Union[float, Dict[str, float]]]:
    """
    Computes macro-averaged AUC ROC and individual class AUCs.
    
    Args:
        y_true: Ground truth binary matrix of shape (N, 12).
        y_pred: Predicted confidence probabilities of shape (N, 12).
        target_names: List of column names for the 12 targets.
        
    Returns:
        Dictionary with:
            - 'macro_auc': Average AUC across all 12 targets.
            - 'class_aucs': Dict mapping each target name to its individual AUC.
    """
    if target_names is None:
        target_names = TARGET_COLUMNS
        
    class_aucs = {}
    valid_aucs = []
    
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    for idx, col in enumerate(target_names):
        try:
            if len(np.unique(y_true[:, idx])) > 1:
                auc = roc_auc_score(y_true[:, idx], y_pred[:, idx])
                class_aucs[col] = float(auc)
                valid_aucs.append(auc)
            else:
                class_aucs[col] = 0.5
                valid_aucs.append(0.5)
        except Exception:
            class_aucs[col] = 0.5
            valid_aucs.append(0.5)
            
    macro_auc = float(np.mean(valid_aucs)) if valid_aucs else 0.5
    
    return {
        "macro_auc": macro_auc,
        "class_aucs": class_aucs
    }
