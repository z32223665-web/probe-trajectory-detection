#!/usr/bin/env python3
"""Spatial-drift stream per-sample score extraction.

Reuses model/dataset utilities from infer_drift_auc.py and saves
per-sample (uid, label, score_drift) for downstream fusion.

The cache layout expected per generator is:
    <run_dir>/Zt1/{real,fake}/<uid>.pt
    <run_dir>/Zt2/{real,fake}/<uid>.pt
    <run_dir>/Zi/step{006,015,024}/{real,fake}/<uid>.pt
"""

import os, sys, json, argparse, glob
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from infer_drift_auc import (
    ZtMultiDataset, load_model_from_ckpt, choose_amp_dtype,
    infer_in_ch,
)

DEFAULT_GENERATORS = [
    'Midjourney', 'Dalle3', 'Imagen4', 'SDXL', 'SD3.5', 'flux',
    'stable_diffusion_v_1_4', 'stable_diffusion_v_1_5', 'wukong'
]
GENERATORS = list(DEFAULT_GENERATORS)

def find_run_dir(gen, search_roots):
    """Find the Zt cache run_dir for a generator across search roots."""
    for root in search_roots:
        candidate = os.path.join(root, gen)
        if os.path.isdir(candidate):
            if os.path.isdir(os.path.join(candidate, 'Zt1', 'real')):
                return candidate
            for sub in sorted(glob.glob(os.path.join(candidate, '*'))):
                if os.path.isdir(sub) and os.path.isdir(os.path.join(sub, 'Zt1', 'real')):
                    return sub
    return None

@torch.inference_mode()
def extract_scores(model, dl, device, amp=True):
    """Return (y_true, y_pred, uids) arrays."""
    amp_dtype = choose_amp_dtype() if amp else None
    model.eval()
    ys, ps = [], []

    for x, y in dl:
        x = x.to(device, non_blocking=True)
        if amp and device.startswith('cuda'):
            with torch.autocast(device_type='cuda', dtype=amp_dtype):
                logits = model(x)
        else:
            logits = model(x)
        prob = torch.sigmoid(logits).detach().float().cpu().numpy().reshape(-1)
        ys.append(np.asarray(y, dtype=np.float32).reshape(-1))
        ps.append(prob)

    return np.concatenate(ys), np.concatenate(ps)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True, help='CNN best.pt')
    parser.add_argument('--search_roots', nargs='+', required=True,
                        help='Directories to search for {gen}/Zt1/real/')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--generators', type=str, default=None,
                        help='Comma-separated generator list (overrides default 9)')
    args = parser.parse_args()
    global GENERATORS
    if args.generators:
        GENERATORS = args.generators.split(',')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if 'cuda' in device and not torch.cuda.is_available():
        device = 'cpu'

    model, ckpt = load_model_from_ckpt(args.ckpt, device)
    zi_indices = ckpt.get('zi_indices', [])
    zi_mode = ckpt.get('zi_mode', 'zt1_minus_zi')

    print(f"[Drift] ckpt={args.ckpt}")
    print(f"[Drift] zi_indices={zi_indices}, zi_mode={zi_mode}, in_ch={infer_in_ch(zi_indices)}")

    rows = []
    for gen in GENERATORS:
        run_dir = find_run_dir(gen, args.search_roots)
        if run_dir is None:
            print(f"  [SKIP] {gen}: no Zt cache found")
            continue

        print(f"  {gen}: {run_dir}")
        ds = ZtMultiDataset(run_dir=run_dir, zi_indices=zi_indices, zi_mode=zi_mode)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

        y_true, y_pred = extract_scores(model, dl, device)
        auc = roc_auc_score(y_true, y_pred) if len(np.unique(y_true)) >= 2 else float('nan')

        uids = [os.path.splitext(os.path.basename(s.zt1))[0] for s in ds.samples]
        labels = [s.label for s in ds.samples]

        import pandas as pd
        score_df = pd.DataFrame({
            'uid': uids,
            'label': labels,
            'score_drift': y_pred
        })
        score_df.to_csv(out_dir / f'drift_scores_{gen}.csv', index=False)

        rows.append({'generator': gen, 'n': len(y_true), 'drift_auc': round(auc, 4)})
        print(f"    AUC={auc:.4f}  n={len(y_true)} (real={int((y_true==0).sum())}, fake={int((y_true==1).sum())})")

    import pandas as pd
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / 'cnn_auc_table.csv', index=False)
    mean_auc = summary['drift_auc'].mean()
    print(f"\n  Mean drift-stream AUC: {mean_auc:.4f}")

    with open(out_dir / 'drift_results.json', 'w') as f:
        json.dump({'generators': rows, 'mean_auc': round(mean_auc, 4)}, f, indent=2)

    print(f"[Done] {out_dir}")

if __name__ == '__main__':
    main()
