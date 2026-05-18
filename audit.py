import glob
import re

files = [
    'ConvNeXt_GAP.py', 'ConvNeXt_GMP.py', 'ConvNeXt_GAPGMP.py',
    'ConvNeXt_SplitBand_GAP.py', 'ConvNeXt_SplitBand_GMP.py', 'ConvNeXt_SplitBand_GAPGMP.py'
]

results = {}

for fpath in files:
    with open(fpath, 'r', encoding='utf-8') as f:
        c = f.read()
    
    dp_rate = re.search(r"'drop_path_rate':\s*([\d\.]+)", c)
    wd = re.search(r"weight_decay=([1e\-\d\.]+)", c)
    cap = re.search(r"np\.clip\(.*?,\s*None,\s*([\d\.]+)\)", c)
    mlp_drop = re.search(r"'dropout_rate':\s*([\d\.]+)", c)
    warmup = re.search(r"warmup_epochs\s*=\s*(\d+)", c)
    base_lr = re.search(r"base_lr\s*=\s*([1e\-\d\.]+)", c)
    
    results[fpath] = {
        'drop_path': dp_rate.group(1) if dp_rate else "MISSING",
        'weight_decay': wd.group(1) if wd else "MISSING",
        'pos_weight_cap': cap.group(1) if cap else "MISSING",
        'mlp_dropout': mlp_drop.group(1) if mlp_drop else "MISSING",
        'warmup_epochs': warmup.group(1) if warmup else "MISSING",
        'base_lr': base_lr.group(1) if base_lr else "MISSING"
    }

print(f"{'Model':30s} | {'DropPath':8s} | {'WeightDecay':12s} | {'PosWeightCap':12s} | {'MLPDropout':10s} | {'BaseLR'}")
print("-" * 90)
for k, v in results.items():
    print(f"{k:30s} | {v['drop_path']:8s} | {v['weight_decay']:12s} | {v['pos_weight_cap']:12s} | {v['mlp_dropout']:10s} | {v['base_lr']}")

