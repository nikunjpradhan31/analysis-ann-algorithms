"""F8 tie-aware analysis - duplicate datasets (dt >= 1).

For each duplicate-heavy dataset, compares standard recall@10 vs tie-aware
recall@10 per algorithm (ties at the k-th boundary are not penalized), and
reports mean number of tied items at rank k. Writes results/f8_tie_analysis.csv.
"""
from ast import List
import os
import sys
import json
import csv
from typing import List, Dict, Tuple
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import bench_lib
from bench_lib import (data_file, prepare, build_timed, set_search_param,
                       load_ground_truth, GT_DIR, recall_at_k)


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


OUT = os.path.join(os.path.dirname(__file__), "..", "results", "f8_tie_analysis.csv")

CONFIGS = [
    ("FlatIP", {"dim": 768}),
    ("HNSW", {"dim": 768, "M": 16, "ef_construction": 200, "ef_search": 64}),
    ("LSH", {"dim": 768, "bits": 12, "tables": 8, "candidate_budget": 500}),
    ("IVFFlat", {"dim": 768, "nlist": 100, "nprobe": 10}),
    ("IVFPQ", {"dim": 768, "nlist": 100, "m": 32, "nbits": 8, "nprobe": 10}),
]

rows = []
for vt in (0, 1, 2):
    for dt in (1, 2, 3):
        ds = data_file(11000, vt, dt, 768)
        if not os.path.exists(ds):
            continue
        n_rows = sum(1 for _ in open(ds))
        Q = 100 if n_rows <= 2000 else 1000
        db, q, gt_ids, name = prepare(ds, Q, recall_ks=(10,))
        gt_file = os.path.join(GT_DIR, f"{name}_N{db.shape[0] + q.shape[0]}_D{db.shape[1]}_Q{Q}_K10.txt")
        gt_ids2, gt_scores = load_ground_truth(gt_file)
        for algo, params in CONFIGS:
            index, bi, _, _ = build_timed(algo, params, db)
            set_search_param(index, algo, params)
            preds = []
            for i in range(q.shape[0]):
                preds.append([int(i_) for i_, _ in index.search(q[i], 10)])
            std = recall_at_k(preds, gt_ids, 10)
            tie_mean, _, tie_info = tie_aware_recall_at_k(preds, gt_ids, gt_scores, 10)
            rows.append({
                "dataset": name, "vt": vt, "dt": dt, "algorithm": algo,
                "recall_at_10": round(std, 4),
                "tie_aware_recall_at_10": round(tie_mean, 4),
                "tie_heavy_queries": len(tie_info["tie_heavy_queries"]),
                "total_tied_items_at_k": tie_info["total_tied_items_at_k"],
            })
            print(f"vt={vt} dt={dt} {algo}: std={std:.4f} tie={tie_mean:.4f}", flush=True)
            del index

with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("wrote", OUT)
