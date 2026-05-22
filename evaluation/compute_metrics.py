"""
MRGazer2: Evaluation Metrics for FixSacc Classification and Gaze Regression Tasks.

This script aggregates slice-level and frame-level outputs to compute:
  1. FixSacc binary classification report (Macro F1-score, Confusion Matrix).
  2. Gaze coordinate tracking precision (Robust Pearson Correlation Coefficient) 
     using a 20% trimmed lower bound method on continuous slice segments.
"""

import os
import re
import argparse
import yaml
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm


def compute_robust_pcc(y_true, y_pred, batch_size=100, trim_ratio=0.2):
    """
    Computes a robust Pearson Correlation Coefficient (PCC) by partitioning 
    trajectories into segments and removing the bottom X% performing segments.
    """
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if len(yt) < 5:
        return np.nan
        
    r_list = []
    for s in range(0, len(yt), batch_size):
        e = min(s + batch_size, len(yt))
        yt_seg, yp_seg = yt[s:e], yp[s:e]
        mask = np.isfinite(yt_seg) & np.isfinite(yp_seg)
        yt_c, yp_c = yt_seg[mask], yp_seg[mask]
        
        if len(yt_c) < 5: 
            continue
        if np.std(yt_c) > 1e-6 and np.std(yp_c) > 1e-6:
            try:
                r, _ = pearsonr(yt_c, yp_c)
                if not np.isnan(r): 
                    r_list.append(r)
            except: 
                pass
                
    if not r_list: 
        return np.nan
        
    # Sort and trim the bottom performing segments to ensure artifact robust metrics
    r_list = sorted(r_list)
    k = int(len(r_list) * trim_ratio)
    return np.mean(r_list[k:])


def evaluate_fixsacc_and_regression(result_dir):
    """Iterates through subject run files to compile evaluation matrices."""
    if not os.path.exists(result_dir):
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    all_y_true, all_y_pred = [], []
    sub_metrics = defaultdict(lambda: defaultdict(list))
    data_pool = defaultdict(lambda: defaultdict(list))
    
    sub_dirs = [d for d in os.listdir(result_dir) if os.path.isdir(os.path.join(result_dir, d))]
    
    print(">>> Processing Subject Run CSVs for FixSacc Evaluation...")
    for sub_dir in tqdm(sub_dirs, desc="Subject Evaluation"):
        sub_path = os.path.join(result_dir, sub_dir)
        
        for f in os.listdir(sub_path):
            if not f.endswith('.csv'): 
                continue
            
            # 1. Parse File Identifiers 
            parts = f.replace('.csv', '').split('_')
            run_key = "REST"
            for p in parts:
                if 'REST' in p.upper():
                    run_key = p.upper()
                    break
            seq = int(re.search(r'sequence_(\d+)', f).group(1)) if 'sequence_' in f else 0
            
            try:
                # Expecting layout: [true_cls, pred_cls, true_x, pred_x, true_y, pred_y]
                df = pd.read_csv(os.path.join(sub_path, f))
                df_clean = df.dropna()
                
                if df_clean.empty: 
                    continue
                
                # Extract Classification arrays
                y_t = df_clean.iloc[:, 0].values.astype(int)
                y_p = df_clean.iloc[:, 1].values.astype(int)
                
                all_y_true.extend(y_t)
                all_y_pred.extend(y_p)
                
                # Subject-level F1 Accumulation
                sub_metrics[sub_dir]['Fixation'].append(f1_score(y_t, y_p, labels=[0], average='macro', zero_division=0))
                sub_metrics[sub_dir]['Saccade'].append(f1_score(y_t, y_p, labels=[1], average='macro', zero_division=0))
                sub_metrics[sub_dir]['All'].append(f1_score(y_t, y_p, average='macro', zero_division=0))
                
                # Regression Pool Handling (Extract 6 slices per window)
                if len(df) >= 6:
                    val_matrix = df.iloc[:, 2:6].values  # true_x, pred_x, true_y, pred_y
                    mid_idx = (len(df) - 6) // 2
                    data_pool[sub_dir][run_key].append((seq, val_matrix[mid_idx : mid_idx + 6]))
                    
            except Exception as e:
                continue

    if not all_y_true:
        print(" [Warning] No valid inference samples aggregated.")
        return

    # --- 2. Calculate Classification Group Statistics ---
    sub_level_means = {'Fixation': [], 'Saccade': [], 'All': []}
    for sub_id, metrics in sub_metrics.items():
        if metrics['All']:
            sub_level_means['Fixation'].append(np.mean(metrics['Fixation']))
            sub_level_means['Saccade'].append(np.mean(metrics['Saccade']))
            sub_level_means['All'].append(np.mean(metrics['All']))

    cls_means = [np.mean(sub_level_means[k]) for k in ['Fixation', 'Saccade', 'All']]
    cls_stds  = [np.std(sub_level_means[k]) for k in ['Fixation', 'Saccade', 'All']]

    # --- 3. Calculate Gaze Regression Statistics ---
    pcc_x_dist, pcc_y_dist = [], []
    all_tx, all_px, all_ty, all_py = [], [], [], []

    for sub, runs in data_pool.items():
        for run, segments in runs.items():
            segments.sort(key=lambda item: item[0])
            r_tx, r_px, r_ty, r_py = [], [], [], []
            for _, val in segments:
                r_tx.extend(val[:, 0]); r_px.extend(val[:, 1])
                r_ty.extend(val[:, 2]); r_py.extend(val[:, 3])
            
            rx = compute_robust_pcc(r_tx, r_px)
            ry = compute_robust_pcc(r_ty, r_py)
            if not np.isnan(rx): pcc_x_dist.append(rx)
            if not np.isnan(ry): pcc_y_dist.append(ry)
            
            all_tx.extend(r_tx); all_px.extend(r_px)
            all_ty.extend(r_ty); all_py.extend(r_py)

    overall_pcc_x = compute_robust_pcc(all_tx, all_px)
    overall_pcc_y = compute_robust_pcc(all_ty, all_py)

    # --- 4. Report Presentation ---
    print("\n" + "="*70)
    print("      MRgazerII Evaluation: FixSacc & Gaze Tracking Report")
    print("="*70)
    print(classification_report(all_y_true, all_y_pred, labels=[0, 1], 
                                target_names=['Fixation', 'Saccade'], zero_division=0, digits=4))
    
    print("\n>>> Subject-Level Group Statistics (Mean ± Std):")
    print(f"  - Fixation F1-score : {cls_means[0]:.4f} ± {cls_stds[0]:.4f}")
    print(f"  - Saccade F1-score  : {cls_means[1]:.4f} ± {cls_stds[1]:.4f}")
    print(f"  - Macro Average F1  : {cls_means[2]:.4f} ± {cls_stds[2]:.4f}")
    
    print("\n>>> Gaze Coordinate Tracking Accuracy (Robust PCC):")
    print(f"  - Overall X-Direction Correlation (PCC): {overall_pcc_x:.4f}")
    print(f"  - Overall Y-Direction Correlation (PCC): {overall_pcc_y:.4f}")
    print(f"  - Subject Run Metrics Sample Count    : X={len(pcc_x_dist)}, Y={len(pcc_y_dist)}")
    print("="*70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate FixSacc Tasks")
    parser.add_argument('--config', default='configs/default_config.yaml', help='Path to configuration file')
    args = parser.parse_args()
    
    with open(args.config, 'r') as stream:
        config = yaml.safe_load(stream)
        
    target_directory = config['evaluation']['fixsacc_results_dir']
    evaluate_fixsacc_and_regression(target_directory)