"""
MRGazer2: Evaluation Metrics for Blink Multi-Class Classification Tasks.

Analyzes slice-level categorical tracking for three states:
  - Class 0: No Blink
  - Class 1: Blink (Standard Event)
  - Class 2: Long Blink (Micro-sleep/Arousal Event Indicator)
"""

import os
import argparse
import yaml
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm


def evaluate_blink_classification(result_dir):
    """Processes multi-class tracking outputs across subjects for blink states."""
    if not os.path.exists(result_dir):
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    all_y_true, all_y_pred = [], []
    sub_metrics = defaultdict(lambda: defaultdict(list))
    target_names = ['No Blink', 'Blink', 'Long Blink']
    
    sub_dirs = [d for d in os.listdir(result_dir) if os.path.isdir(os.path.join(result_dir, d))]
    
    print(">>> Processing Subject Run CSVs for Blink Multiclass Evaluation...")
    for sub_dir in tqdm(sub_dirs, desc="Blink Evaluation"):
        sub_path = os.path.join(result_dir, sub_dir)
        
        for f in os.listdir(sub_path):
            if not f.endswith('.csv'): 
                continue
                
            try:
                # Expecting layout: [true_label, pred_label]
                df = pd.read_csv(os.path.join(sub_path, f), usecols=[0, 1], header=0).dropna()
                if df.empty: 
                    continue
                
                y_t = df.iloc[:, 0].values.astype(int)
                y_p = df.iloc[:, 1].values.astype(int)
                
                all_y_true.extend(y_t)
                all_y_pred.extend(y_p)
                
                # Compute performance profiles per sequence run
                for class_idx, name in enumerate(target_names):
                    score = f1_score(y_t, y_p, labels=[class_idx], average='macro', zero_division=0)
                    sub_metrics[sub_dir][name].append(score)
                    
                sub_metrics[sub_dir]['All'].append(f1_score(y_t, y_p, average='macro', zero_division=0))
                
            except Exception as e:
                continue

    if not all_y_true:
        print(" [Warning] No valid blink database tokens extracted.")
        return

    # --- Statistical Aggregation Across Subjects ---
    names_to_calc = target_names + ['All']
    sub_level_means = {name: [] for name in names_to_calc}
    
    for sub_id, metrics in sub_metrics.items():
        if metrics['All']:
            for name in names_to_calc:
                sub_level_means[name].append(np.mean(metrics[name]))

    final_means = [np.mean(sub_level_means[n]) for n in names_to_calc]
    final_stds  = [np.std(sub_level_means[n]) for n in names_to_calc]

    # --- Print Outputs ---
    print("\n" + "="*70)
    print("      MRgazerII Evaluation: Multi-Class Blink Metrics Report")
    print("="*70)
    print(classification_report(all_y_true, all_y_pred, labels=[0, 1, 2], 
                                target_names=target_names, zero_division=0, digits=4))
    
    print("\n>>> Subject-Level Group Statistics (Mean ± Std):")
    for idx, name in enumerate(names_to_calc):
        display_name = "Overall Macro Average" if name == 'All' else name
        print(f"  - {display_name:<22}: {final_means[idx]:.4f} ± {final_stds[idx]:.4f}")
    
    cm = confusion_matrix(all_y_true, all_y_pred, labels=[0, 1, 2])
    print(f"\n>>> Raw Aggregated Confusion Matrix:\n{cm.tolist()}")
    print("="*70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Blink Tasks")
    parser.add_argument('--config', default='configs/default_config.yaml', help='Path to configuration file')
    args = parser.parse_args()
    
    with open(args.config, 'r') as stream:
        config = yaml.safe_load(stream)
        
    target_directory = config['evaluation']['blink_results_dir']
    evaluate_blink_classification(target_directory)