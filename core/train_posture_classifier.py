#!/usr/bin/env python3
"""Phase 2 v2: NT Classifier with full 30-step .pt features.

Changes from v1:
  - Loads .pt files instead of CSV columns → 30 steps × 4 channels (r_norm, r_tang, r_total, cos)
  - Feature dim: ~200+ (vs v1's 66)
  - Includes dist_end from CSV as additional feature
  - Trains LR + MLP, evaluates on 9 OOD generators
"""

import os, sys, json, argparse, time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib
from concurrent.futures import ThreadPoolExecutor

ALL_STEPS = list(range(30))
WINDOW_STEPS = list(range(12, 22))
CHANNELS = ['r_norm', 'r_tang', 'r_total', 'cos']

GENERATORS = [
    'Midjourney', 'Dalle3', 'Imagen4', 'SDXL', 'SD3.5', 'flux',
    'stable_diffusion_v_1_4', 'stable_diffusion_v_1_5', 'wukong'
]

def load_single_pt(path):
    """Load one NT .pt file, return 4 arrays of shape (30,)."""
    d = torch.load(path, map_location='cpu')
    return {ch: d[ch].numpy().astype(np.float32) for ch in CHANNELS}

def load_pt_batch(paths, max_workers=16):
    """Load multiple .pt files in parallel."""
    results = [None] * len(paths)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(load_single_pt, p): i for i, p in enumerate(paths)}
        for fut in futures:
            results[futures[fut]] = fut.result()
    return results

def extract_features_from_pt(pt_dicts, dist_ends=None):
    """
    Extract rich features from list of .pt dicts.
    Each dict has keys: r_norm, r_tang, r_total, cos  (each shape (30,))

    Returns: feature matrix (N, F)
    """
    eps = 1e-8
    N = len(pt_dicts)

    R = {}
    for ch in CHANNELS:
        R[ch] = np.stack([d[ch] for d in pt_dicts], axis=0)

    features = []
    feat_names = []

    for ch in CHANNELS:
        features.append(R[ch])
        feat_names.extend([f'{ch}_s{i:02d}' for i in range(30)])

    ratio = R['r_tang'] / (R['r_total'] + eps)
    features.append(ratio)
    feat_names.extend([f'tang_ratio_s{i:02d}' for i in range(30)])

    for ch in CHANNELS:
        delta = np.diff(R[ch], axis=1)
        features.append(delta)
        feat_names.extend([f'd_{ch}_s{i:02d}' for i in range(29)])

    win_idx = WINDOW_STEPS
    for ch in CHANNELS:
        win = R[ch][:, win_idx]
        features.append(win.mean(axis=1, keepdims=True))
        features.append(win.std(axis=1, keepdims=True))
        feat_names.extend([f'win_{ch}_mean', f'win_{ch}_std'])
    win_ratio = ratio[:, win_idx]
    features.append(win_ratio.mean(axis=1, keepdims=True))
    features.append(win_ratio.std(axis=1, keepdims=True))
    feat_names.extend(['win_ratio_mean', 'win_ratio_std'])

    for ch in CHANNELS:
        features.append(R[ch].mean(axis=1, keepdims=True))
        features.append(R[ch].std(axis=1, keepdims=True))
        features.append(R[ch].max(axis=1, keepdims=True))
        feat_names.extend([f'glob_{ch}_mean', f'glob_{ch}_std', f'glob_{ch}_max'])
    features.append(ratio.mean(axis=1, keepdims=True))
    features.append(ratio.std(axis=1, keepdims=True))
    features.append(ratio.max(axis=1, keepdims=True))
    feat_names.extend(['glob_ratio_mean', 'glob_ratio_std', 'glob_ratio_max'])

    x = np.arange(30, dtype=np.float32)
    x_n = (x - x.mean()) / (x.std() + eps)
    for ch in CHANNELS:
        centered = R[ch] - R[ch].mean(axis=1, keepdims=True)
        slope = (centered * x_n).mean(axis=1, keepdims=True)
        features.append(slope)
        feat_names.append(f'slope_{ch}')
    slope_ratio = ((ratio - ratio.mean(axis=1, keepdims=True)) * x_n).mean(axis=1, keepdims=True)
    features.append(slope_ratio)
    feat_names.append('slope_ratio')

    early = list(range(0, 10))
    late = list(range(20, 30))
    for ch in ['cos', 'r_tang']:
        contrast = R[ch][:, late].mean(axis=1, keepdims=True) - R[ch][:, early].mean(axis=1, keepdims=True)
        features.append(contrast)
        feat_names.append(f'contrast_{ch}')
    contrast_ratio = ratio[:, late].mean(axis=1, keepdims=True) - ratio[:, early].mean(axis=1, keepdims=True)
    features.append(contrast_ratio)
    feat_names.append('contrast_ratio')
    contrast_total = R['r_total'][:, late].mean(axis=1, keepdims=True) - R['r_total'][:, early].mean(axis=1, keepdims=True)
    features.append(contrast_total)
    feat_names.append('contrast_r_total')

    if dist_ends is not None:
        features.append(dist_ends.reshape(-1, 1))
        feat_names.append('dist_end')

    X = np.concatenate(features, axis=1).astype(np.float32)
    print(f"  Feature dim: {X.shape[1]} ({len(feat_names)} names)")
    return X, feat_names

class NTClassifierMLP(nn.Module):
    def __init__(self, in_dim, hidden_dims=(512, 256, 128)):
        super().__init__()
        layers = [nn.BatchNorm1d(in_dim)]
        prev = in_dim
        dropouts = [0.4, 0.3, 0.2]
        for i, h in enumerate(hidden_dims):
            layers.extend([
                nn.Linear(prev, h), nn.GELU(),
                nn.Dropout(dropouts[i] if i < len(dropouts) else 0.1)
            ])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)

def train_mlp(X_train, y_train, X_val, y_val, device, epochs=80, lr=1e-3,
              weight_decay=1e-4, batch_size=512, patience=10):
    in_dim = X_train.shape[1]
    model = NTClassifierMLP(in_dim=in_dim).to(device)

    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32).to(device)
    yv_np = y_val

    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch_size,
                        shuffle=True, num_workers=0, pin_memory=True)

    best_auc, best_state, wait = 0.0, None, 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            logits = model(Xv).cpu().numpy()
        val_auc = roc_auc_score(yv_np, logits)

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stop at epoch {epoch+1}, best val AUC={best_auc:.4f}")
                break

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}: val AUC={val_auc:.4f} (best={best_auc:.4f})")

    model.load_state_dict(best_state)
    return model, best_auc

def predict_mlp(model, X, device, batch_size=1024):
    model.eval()
    scores = []
    Xt = torch.tensor(X, dtype=torch.float32)
    loader = DataLoader(TensorDataset(Xt), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (xb,) in loader:
            logits = model(xb.to(device))
            scores.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(scores)

def load_dataset_from_csv_and_pt(csv_path, cache_npy=None, max_workers=16):
    """Load CSV for labels/paths, then load .pt files for full 30-step features."""
    df = pd.read_csv(csv_path)

    if cache_npy and os.path.exists(cache_npy):
        print(f"  Loading cached features from {cache_npy}")
        data = np.load(cache_npy, allow_pickle=True).item()
        return data['X'], df['label'].values.astype(np.float32), data.get('feat_names'), df

    print(f"  Loading {len(df)} .pt files...")
    t0 = time.time()
    pt_dicts = load_pt_batch(df['nt_path'].values, max_workers=max_workers)
    print(f"  Loaded in {time.time()-t0:.1f}s")

    dist_ends = df['dist_end'].values.astype(np.float32) if 'dist_end' in df.columns else None
    if dist_ends is not None and np.any(np.isnan(dist_ends)):
        median_val = np.nanmedian(dist_ends)
        dist_ends[np.isnan(dist_ends)] = median_val

    X, feat_names = extract_features_from_pt(pt_dicts, dist_ends)

    if cache_npy:
        os.makedirs(os.path.dirname(cache_npy), exist_ok=True)
        np.save(cache_npy, {'X': X, 'feat_names': feat_names})
        print(f"  Cached features to {cache_npy}")

    labels = df['label'].values.astype(np.float32)
    return X, labels, feat_names, df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_csv', required=True)
    parser.add_argument('--ood_csv_root', required=True,
                        help='Dir containing {gen}/roundtrip_merged.csv')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=16,
                        help='Threads for .pt loading')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Load Training] {args.train_csv}")
    cache_train = str(out_dir / 'train_features_cache.npy')
    X_all, y_all, feat_names, df_all = load_dataset_from_csv_and_pt(
        args.train_csv, cache_npy=cache_train, max_workers=args.workers
    )
    print(f"  Shape: {X_all.shape}, pos={int(y_all.sum())}, neg={int(len(y_all)-y_all.sum())}")

    nan_mask = np.isnan(X_all) | np.isinf(X_all)
    if nan_mask.any():
        print(f"  Warning: {nan_mask.sum()} NaN/Inf values, replacing with 0")
        X_all[nan_mask] = 0.0

    np.random.seed(args.seed)
    idx = np.random.permutation(len(X_all))
    n_val = int(len(idx) * args.val_ratio)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    X_tr, y_tr = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    print(f"  Train: {len(X_tr)}, Val: {len(X_val)}")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    joblib.dump(scaler, out_dir / 'scaler.joblib')

    results = {}

    print("\n[Model A] Logistic Regression")
    lr_model = LogisticRegression(C=0.1, max_iter=1000, class_weight='balanced',
                                  solver='lbfgs', random_state=args.seed)
    lr_model.fit(X_tr_s, y_tr)
    val_proba_lr = lr_model.predict_proba(X_val_s)[:, 1]
    val_auc_lr = roc_auc_score(y_val, val_proba_lr)
    print(f"  Val AUC: {val_auc_lr:.4f}")
    joblib.dump(lr_model, out_dir / 'lr_model.joblib')
    results['LR'] = {'val_auc': round(val_auc_lr, 4), 'ood': {}}

    print(f"\n[Model B] MLP ({args.device})")
    mlp_model, best_mlp_auc = train_mlp(
        X_tr_s, y_tr, X_val_s, y_val,
        device=args.device, epochs=args.epochs, batch_size=args.batch_size
    )
    print(f"  Best Val AUC: {best_mlp_auc:.4f}")
    torch.save(mlp_model.state_dict(), out_dir / 'mlp_model.pt')
    torch.save({'in_dim': X_tr_s.shape[1], 'hidden_dims': (512, 256, 128)},
               out_dir / 'mlp_config.pt')
    results['MLP'] = {'val_auc': round(best_mlp_auc, 4), 'ood': {}}

    print("\n[OOD Evaluation]")
    ood_root = Path(args.ood_csv_root)
    ood_rows = []

    for gen in GENERATORS:
        csv_path = ood_root / gen / 'roundtrip_merged.csv'
        if not csv_path.exists():
            print(f"  [SKIP] {gen}: not found")
            continue

        cache_ood = str(out_dir / f'ood_features_{gen}.npy')
        X_ood, y_ood, _, df_ood = load_dataset_from_csv_and_pt(
            str(csv_path), cache_npy=cache_ood, max_workers=args.workers
        )

        nan_m = np.isnan(X_ood) | np.isinf(X_ood)
        if nan_m.any():
            X_ood[nan_m] = 0.0

        X_ood_s = scaler.transform(X_ood).astype(np.float32)

        proba_lr = lr_model.predict_proba(X_ood_s)[:, 1]
        auc_lr = roc_auc_score(y_ood, proba_lr)
        results['LR']['ood'][gen] = round(auc_lr, 4)

        proba_mlp = predict_mlp(mlp_model, X_ood_s, args.device)
        auc_mlp = roc_auc_score(y_ood, proba_mlp)
        results['MLP']['ood'][gen] = round(auc_mlp, 4)

        score_df = df_ood[['uid', 'label']].copy()
        score_df['score_nt_lr'] = proba_lr
        score_df['score_nt_mlp'] = proba_mlp
        score_df.to_csv(out_dir / f'scores_{gen}.csv', index=False)

        ood_rows.append({
            'generator': gen, 'n': len(y_ood),
            'nt_lr_auc': round(auc_lr, 4), 'nt_mlp_auc': round(auc_mlp, 4)
        })
        print(f"  {gen:30s}: LR={auc_lr:.4f}  MLP={auc_mlp:.4f}")

    ood_df = pd.DataFrame(ood_rows)
    ood_df.to_csv(out_dir / 'ood_auc_table.csv', index=False)

    mean_lr = ood_df['nt_lr_auc'].mean()
    mean_mlp = ood_df['nt_mlp_auc'].mean()
    results['LR']['ood_mean'] = round(mean_lr, 4)
    results['MLP']['ood_mean'] = round(mean_mlp, 4)
    if feat_names:
        results['feature_dim'] = len(feat_names)

    print(f"\n{'─'*60}")
    print(f"  Val AUC:       LR={val_auc_lr:.4f}  MLP={best_mlp_auc:.4f}")
    print(f"  Mean OOD AUC:  LR={mean_lr:.4f}  MLP={mean_mlp:.4f}")
    print(f"{'─'*60}")

    with open(out_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n[Done] Outputs in {out_dir}")

if __name__ == '__main__':
    main()
