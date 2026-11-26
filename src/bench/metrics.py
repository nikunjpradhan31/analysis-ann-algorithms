import numpy as np
from typing import List, Tuple, Dict, Set, Optional
from collections import Counter


def recall_at_k(
    predicted: List[List[int]],
    ground_truth: List[List[int]],
    k: int
) -> Tuple[float, List[float]]:
    """
    Compute Recall@k for each query and average.
    
    Args:
        predicted: List of predicted neighbor IDs for each query (length k or less)
        ground_truth: List of ground truth neighbor IDs for each query (length k)
        k: Number of neighbors to consider
    
    Returns:
        Tuple of (mean_recall, per_query_recalls)
    """
    if len(predicted) != len(ground_truth):
        raise ValueError("Predicted and ground truth must have same number of queries")
    
    per_query_recalls = []
    
    for pred, gt in zip(predicted, ground_truth):
        gt_set = set(gt[:k])
        pred_set = set(pred[:k])
        
        # Ignore padding IDs (-1) in ground truth
        gt_set = {x for x in gt_set if x != -1}
        
        if len(gt_set) == 0:
            per_query_recalls.append(1.0 if len(pred_set) == 0 else 0.0)
            continue
        
        intersection = pred_set & gt_set
        recall = len(intersection) / min(k, len(gt_set))
        per_query_recalls.append(recall)
    
    mean_recall = float(np.mean(per_query_recalls)) if per_query_recalls else 0.0
    return mean_recall, per_query_recalls


def tie_aware_recall_at_k(
    predicted: List[List[int]],
    ground_truth: List[List[int]],
    ground_truth_scores: List[List[float]],
    k: int
) -> Tuple[float, List[float], Dict]:
    """
    Compute tie-aware Recall@k.
    
    When there are ties at the k-th boundary in ground truth (multiple items with 
    same similarity), we consider a prediction correct if it matches any of the 
    tied items. This avoids penalizing algorithms for arbitrary tie-breaking.
    
    Args:
        predicted: List of predicted neighbor IDs for each query
        ground_truth: List of ground truth neighbor IDs for each query
        ground_truth_scores: List of ground truth similarity scores for each query
        k: Number of neighbors to consider
    
    Returns:
        Tuple of (mean_recall, per_query_recalls, tie_info)
    """
    if len(predicted) != len(ground_truth):
        raise ValueError("Predicted and ground truth must have same number of queries")
    
    per_query_recalls = []
    tie_heavy_queries = []
    total_tied_items = 0
    
    for q_idx, (pred, gt, scores) in enumerate(zip(predicted, ground_truth, ground_truth_scores)):
        gt_k = gt[:k]
        scores_k = scores[:k]
        
        # Find ties at the k-th boundary
        if len(scores_k) > 0:
            kth_score = scores_k[-1]
            # Count how many items in top-k have the k-th score
            tied_at_k = sum(1 for s in scores_k if abs(s - kth_score) < 1e-9)
            total_tied_items += tied_at_k
            
            if tied_at_k > 1:
                # Find all items in ground truth with the same score as k-th
                all_tied = [gt[i] for i, s in enumerate(scores) if abs(s - kth_score) < 1e-9 and gt[i] != -1]
                
                gt_set = set(gt_k)
                gt_set = {x for x in gt_set if x != -1}
                pred_set = set(pred[:k])
                
                # For tie-aware: correct if predicted any of the tied items
                intersection = pred_set & gt_set
                # Add any tied items that were predicted but not in top-k
                for tied_item in all_tied:
                    if tied_item in pred_set:
                        intersection.add(tied_item)
                
                recall = len(intersection) / min(k, len(gt_set)) if gt_set else 1.0
                
                tie_heavy_queries.append({
                    "query_idx": q_idx,
                    "tied_count": tied_at_k,
                    "tied_score": kth_score,
                    "all_tied_items": all_tied,
                    "recall": recall
                })
            else:
                # No ties, standard recall
                gt_set = set(gt_k)
                gt_set = {x for x in gt_set if x != -1}
                pred_set = set(pred[:k])
                intersection = pred_set & gt_set
                recall = len(intersection) / min(k, len(gt_set)) if gt_set else 1.0
        else:
            recall = 1.0 if len(pred) == 0 else 0.0
        
        per_query_recalls.append(recall)
    
    mean_recall = float(np.mean(per_query_recalls)) if per_query_recalls else 0.0
    
    tie_info = {
        "tie_heavy_query_count": len(tie_heavy_queries),
        "total_tied_items_at_k": total_tied_items,
        "tie_heavy_queries": tie_heavy_queries
    }
    
    return mean_recall, per_query_recalls, tie_info


def load_ground_truth(filepath: str) -> Tuple[List[List[int]], List[List[float]]]:
    """
    Load ground truth from file.
    
    Format per line: query_id idx1:score1 idx2:score2 ...
    
    Returns:
        Tuple of (ids_list, scores_list)
    """
    ids_list = []
    scores_list = []
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                ids_list.append([])
                scores_list.append([])
                continue
            
            query_id = int(parts[0])
            pairs = parts[1:]
            
            ids = []
            scores = []
            for pair in pairs:
                if ':' in pair:
                    idx_str, score_str = pair.split(':')
                    ids.append(int(idx_str))
                    scores.append(float(score_str))
                else:
                    # Fallback: just ID without score
                    ids.append(int(pair))
                    scores.append(0.0)
            
            ids_list.append(ids)
            scores_list.append(scores)
    
    return ids_list, scores_list


def compute_recall_from_files(
    predicted_ids: List[List[int]],
    ground_truth_path: str,
    k: int,
    tie_aware: bool = False
) -> Dict:
    """
    Compute recall from predicted IDs and ground truth file.
    
    Returns dict with recall metrics.
    """
    gt_ids, gt_scores = load_ground_truth(ground_truth_path)
    
    if tie_aware:
        mean_recall, per_query, tie_info = tie_aware_recall_at_k(
            predicted_ids, gt_ids, gt_scores, k
        )
        return {
            "mean_recall": mean_recall,
            "per_query_recall": per_query,
            "tie_aware": True,
            "tie_info": tie_info
        }
    else:
        mean_recall, per_query = recall_at_k(predicted_ids, gt_ids, k)
        return {
            "mean_recall": mean_recall,
            "per_query_recall": per_query,
            "tie_aware": False
        }