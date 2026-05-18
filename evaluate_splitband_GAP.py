import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
import json
import argparse
from tqdm import tqdm
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score

from ConvNeXt_SplitBand_GAP import (
    ConvNeXtTagger, 
    EnhancedAudioFrontend, 
    SONYCUSTDataset, 
    pad_truncate_collate
)

FINE_LABELS = [
    '1-1_small-sounding-engine', '1-2_medium-sounding-engine', '1-3_large-sounding-engine',
    '2-1_rock-drill', '2-2_jackhammer', '2-3_hoe-ram', '2-4_pile-driver',
    '3-1_non-machinery-impact', '4-1_chainsaw', '4-2_small-medium-rotating-saw',
    '4-3_large-rotating-saw', '5-1_car-horn', '5-2_car-alarm', '5-3_siren',
    '5-4_reverse-beeper', '6-1_stationary-music', '6-2_mobile-music', '6-3_ice-cream-truck',
    '7-1_person-or-small-group-talking', '7-2_person-or-small-group-shouting',
    '7-3_large-crowd', '7-4_amplified-speech', '8-1_dog-barking-whining'
]

COARSE_LABELS = [
    '1_engine', '2_machinery-impact', '3_non-machinery-impact', '4_powered-saw',
    '5_alert-signal', '6_music', '7_human-voice', '8_dog'
]

FINE_TO_COARSE = {
    0: 0, 1: 0, 2: 0,          # 1-1, 1-2, 1-3 -> engine
    3: 1, 4: 1, 5: 1, 6: 1,    # 2-1, 2-2, 2-3, 2-4 -> machinery-impact
    7: 2,                       # 3-1 -> non-machinery-impact
    8: 3, 9: 3, 10: 3,         # 4-1, 4-2, 4-3 -> powered-saw
    11: 4, 12: 4, 13: 4, 14: 4, # 5-1, 5-2, 5-3, 5-4 -> alert-signal
    15: 5, 16: 5, 17: 5,       # 6-1, 6-2, 6-3 -> music
    18: 6, 19: 6, 20: 6, 21: 6, # 7-1, 7-2, 7-3, 7-4 -> human-voice
    22: 7                       # 8-1 -> dog
}

COARSE_TO_FINE = {}
for fine_idx, coarse_idx in FINE_TO_COARSE.items():
    if coarse_idx not in COARSE_TO_FINE: COARSE_TO_FINE[coarse_idx] = []
    COARSE_TO_FINE[coarse_idx].append(fine_idx)

def aggregate_to_coarse(fine_array):
    n_samples = fine_array.shape[0]
    coarse_array = np.zeros((n_samples, 8))
    for coarse_idx, fine_indices in COARSE_TO_FINE.items():
        coarse_array[:, coarse_idx] = fine_array[:, fine_indices].max(axis=1)
    return coarse_array

def compute_auprc(targets, predictions, label_names, level_name="Fine"):
    n_classes = targets.shape[1]
    per_class = {}
    valid_aps = []
    for i in range(n_classes):
        n_pos = int(targets[:, i].sum())
        if n_pos > 0:
            ap = average_precision_score(targets[:, i], predictions[:, i])
            valid_aps.append(ap)
            per_class[label_names[i]] = {
                'AUPRC': round(float(ap), 4),
                'n_positive': n_pos,
                'prevalence': round(n_pos / len(targets), 4)
            }
        else:
            per_class[label_names[i]] = {'AUPRC': None, 'n_positive': 0}

    macro_auprc = float(np.mean(valid_aps)) if valid_aps else 0.0
    micro_auprc = float(average_precision_score(targets.ravel(), predictions.ravel()))
    
    auc_scores = [roc_auc_score(targets[:, i], predictions[:, i]) 
                  for i in range(n_classes) if len(np.unique(targets[:, i])) > 1]
    macro_auc = float(np.mean(auc_scores)) if auc_scores else 0.0

    return {
        'level': level_name,
        'macro_AUPRC': round(macro_auprc, 4),
        'micro_AUPRC': round(micro_auprc, 4),
        'macro_AUC_ROC': round(macro_auc, 4),
        'n_classes_evaluated': len(valid_aps),
        'n_classes_total': n_classes,
        'per_class': per_class
    }

def calibrate_thresholds(predictions, targets):
    thresholds = np.zeros(targets.shape[1])
    for i in range(targets.shape[1]):
        best_f1, best_t = 0, 0.5
        for t in np.arange(0.05, 0.96, 0.05):
            p_bin = (predictions[:, i] > t).astype(int)
            f1 = f1_score(targets[:, i], p_bin, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds[i] = best_t
    return thresholds

def evaluate(model_path, dataset_path, split='test', batch_size=16, calibrate=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Evaluating SplitBand-GAP Model: {model_path} on {split} split...")

    # 1. Initialize Model (Architecture must match training exactly)
    convnext_params = {
        'input_channels': 1, 'depths': [2, 2, 6, 2], 'dims': [64, 128, 256, 512],
        'drop_path_rate': 0.0, 'layer_scale_init_value': 1e-6
    }
    # SplitBandGAPPooling: 2 streams (gap_low, gap_high) -> proj to 512
    pooling_params = {'input_dim': 512, 'output_dim': 512, 'dropout': 0.0}
    mlp_params = {'input_dim': 512, 'num_classes': 23, 'dropout_rate': 0.0}

    model = ConvNeXtTagger(convnext_params, pooling_params, mlp_params)
    state_dict = torch.load(model_path, map_location=device)
    if 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    
    model.load_state_dict(state_dict)
    model.to(device); model.eval()

    # 2. Setup Dataset
    csv_path = os.path.join(dataset_path, 'annotations.csv')
    frontend = EnhancedAudioFrontend(n_mels=128)
    dataset  = SONYCUSTDataset(csv_path, dataset_path, split=split, frontend=frontend)
    loader   = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=pad_truncate_collate)

    # 3. Inference
    all_logits, all_targets = [], []
    with torch.no_grad():
        for mels, labels, _ in tqdm(loader, desc=f"Inference"):
            mels, labels = mels.to(device), labels.to(device).float()
            logits = model(mels)
            all_logits.append(logits.cpu().numpy())
            all_targets.append(labels.cpu().numpy())

    logits = np.concatenate(all_logits, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    predictions = 1 / (1 + np.exp(-logits))

    # 4. Comprehensive Evaluation (Official Metrics)
    fine_results = compute_auprc(targets, predictions, FINE_LABELS, "Fine (23 classes)")
    
    coarse_targets = aggregate_to_coarse(targets)
    coarse_preds = aggregate_to_coarse(predictions)
    coarse_results = compute_auprc(coarse_targets, coarse_preds, COARSE_LABELS, "Coarse (8 classes)")
    
    # 5. Thresholds & F1
    if calibrate:
        print("Calibrating per-class thresholds...")
        thresholds = calibrate_thresholds(predictions, targets)
    else:
        thresholds = np.full(23, 0.5)
    
    binary_preds = (predictions > thresholds).astype(int)
    f1_macro = f1_score(targets, binary_preds, average='macro', zero_division=0)
    f1_micro = f1_score(targets, binary_preds, average='micro', zero_division=0)
    
    # 6. Reporting
    print("\n" + "="*70)
    print(f"{'CLASS NAME':45s} | {'AUPRC':7s} | {'PREV':5s}")
    print("-" * 70)
    for name, info in fine_results['per_class'].items():
        auprc_str = f"{info['AUPRC']:.4f}" if info['AUPRC'] is not None else "SKIPPED"
        prev_str  = f"{info['prevalence']:.3f}" if 'prevalence' in info else "0.000"
        print(f"{name:45s} | {auprc_str:7s} | {prev_str:5s}")
    print("="*70)
    
    print(f"\n--- OFFICIAL DCASE 2019 TASK 5 METRICS ---")
    print(f"PRIMARY METRIC (Macro-AUPRC)")
    print(f"   Fine-level Macro-AUPRC:   {fine_results['macro_AUPRC']:.4f}")
    print(f"   Coarse-level Macro-AUPRC: {coarse_results['macro_AUPRC']:.4f}")
    
    print(f"\nSECONDARY METRIC (Micro-AUPRC)")
    print(f"   Fine-level Micro-AUPRC:   {fine_results['micro_AUPRC']:.4f}")
    print(f"   Coarse-level Micro-AUPRC: {coarse_results['micro_AUPRC']:.4f}")
    
    print(f"\nADDITIONAL METRICS")
    print(f"   Fine-level Macro-AUC:     {fine_results['macro_AUC_ROC']:.4f}")
    print(f"   Coarse-level Macro-AUC:   {coarse_results['macro_AUC_ROC']:.4f}")
    print(f"   Macro-F1: {f1_macro:.4f} | Micro-F1: {f1_micro:.4f} (@{'calibrated' if calibrate else '0.50'})")
    print("="*70)

    # 7. Save results
    save_dir = os.path.dirname(model_path)
    output_path = os.path.join(save_dir, f"ConvNeXt_SplitBand_GAP_{split}.json")
    
    # Map thresholds to dict for readability
    threshold_dict = {FINE_LABELS[i]: round(float(thresholds[i]), 4) for i in range(23)}
    
    results = {
        'model_path': model_path,
        'model_type': 'ConvNeXt_SplitBand_GAP',
        'split': split,
        'n_samples': len(targets),
        'fine_level': fine_results,
        'coarse_level': coarse_results,
        'additional': {
            'macro_F1': round(float(f1_macro), 4),
            'micro_F1': round(float(f1_micro), 4),
            'thresholds': threshold_dict
        }
    }
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Full evaluation saved to {output_path}")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--calibrate', action='store_true', help='Find best per-class thresholds')
    args = parser.parse_args()

    evaluate(args.model_path, args.dataset_path, args.split, args.batch_size, args.calibrate)
