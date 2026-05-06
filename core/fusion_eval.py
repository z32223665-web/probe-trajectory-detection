#!/usr/bin/env python3
"""Dual-stream fusion: combine drift-stream and posture-stream scores.

Primary fusion is parameter-free log-odds (logit) addition under a
conditional-independence assumption with a uniform prior:

    s_dual = sigma( logit(s_drift) + logit(s_posture) )

This is the rule reported in the paper. An auxiliary alpha sweep on
probabilities and a confidence-weighted fusion are also reported for
reference / ablation.
"""

import json, argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

DEFAULT_GENERATORS = [
    'Midjourney', 'Dalle3', 'Imagen4', 'SDXL', 'SD3.5', 'flux',
    'stable_diffusion_v_1_4', 'stable_diffusion_v_1_5', 'wukong'
]

def _read_drift_csv(path):
    """Load drift-stream score CSV and normalize to a `score_drift` column."""
    df = pd.read_csv(path)
    if 'score_drift' in df.columns:
        return df
    if 'score_cnn' in df.columns:
        return df.rename(columns={'score_cnn': 'score_drift'})
    raise ValueError(f"No drift-stream score column in {path}")

def _read_posture_csv(path):
    """Load posture-stream score CSV and normalize to a `score_posture` column."""
    df = pd.read_csv(path)
    for c in ('score_posture', 'score_nt_mlp', 'score_nt'):
        if c in df.columns:
            return df.rename(columns={c: 'score_posture'})
    raise ValueError(f"No posture-stream score column in {path}")

def _resolve_csv(score_dir, gen, prefixes):
    """Return the first matching CSV file under `score_dir`."""
    for prefix in prefixes:
        candidate = Path(score_dir) / f'{prefix}{gen}.csv'
        if candidate.exists():
            return candidate
    return None

def load_and_merge(drift_csv, posture_csv):
    """Merge drift and posture score CSVs by uid."""
    df_drift = _read_drift_csv(drift_csv)
    df_post = _read_posture_csv(posture_csv)
    df = df_drift.merge(df_post[['uid', 'score_posture']], on='uid', how='inner')
    if len(df) < len(df_drift) * 0.9:
        print(f"  Warning: only {len(df)}/{len(df_drift)} samples matched by uid")
    return df


def auc_safe(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return float('nan')
    return float(roc_auc_score(y_true, y_score))


def logit(p, eps=1e-6):
    """Numerically stable logit: log(p / (1 - p))."""
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logodds_fusion(s_drift, s_posture, eps=1e-6):
    """Parameter-free log-odds fusion (paper Eq. 'fusion').

    Under a conditional-independence assumption with a uniform prior, the
    posterior log-odds are additive:

        s_dual = sigma( logit(s_drift) + logit(s_posture) )

    No tuning parameters. When one stream is uncertain (s ~ 0.5),
    its logit is near zero and it contributes negligibly to the fused
    score, giving a natural confidence-weighting effect without an
    explicit stream selector.
    """
    return sigmoid(logit(s_drift, eps) + logit(s_posture, eps))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--drift_score_dir', required=True,
                        help='Directory with drift_scores_{gen}.csv (or cnn_scores_{gen}.csv)')
    parser.add_argument('--posture_score_dir', required=True,
                        help='Directory with posture_scores_{gen}.csv or scores_{gen}.csv')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--alpha_steps', type=int, default=21,
                        help='Number of alpha values for the auxiliary probability sweep '
                             '(default 21 -> 0.00, 0.05, ..., 1.00)')
    parser.add_argument('--generators', type=str, default=None,
                        help='Comma-separated generator list (overrides default 9)')
    args = parser.parse_args()

    generators = args.generators.split(',') if args.generators else DEFAULT_GENERATORS

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    alphas = np.linspace(0.0, 1.0, args.alpha_steps)

    all_results = {}
    gen_data = {}

    for gen in generators:
        drift_csv = _resolve_csv(args.drift_score_dir, gen, ['drift_scores_', 'cnn_scores_'])
        posture_csv = _resolve_csv(args.posture_score_dir, gen, ['posture_scores_', 'scores_'])

        if drift_csv is None or posture_csv is None:
            print(f"  [SKIP] {gen}: missing scores")
            continue

        df = load_and_merge(str(drift_csv), str(posture_csv))
        gen_data[gen] = df

        y = df['label'].values
        s_drift = df['score_drift'].values
        s_post = df['score_posture'].values

        auc_drift = auc_safe(y, s_drift)
        auc_post = auc_safe(y, s_post)

        s_logodds = logodds_fusion(s_drift, s_post)
        auc_logodds = auc_safe(y, s_logodds)

        best_alpha, best_auc = 0.0, 0.0
        sweep = {}
        for a in alphas:
            s_dual = a * s_drift + (1 - a) * s_post
            auc_dual = auc_safe(y, s_dual)
            sweep[f'{a:.2f}'] = round(auc_dual, 4)
            if auc_dual > best_auc:
                best_auc = auc_dual
                best_alpha = float(a)

        conf_drift = np.abs(s_drift - 0.5)
        conf_post = np.abs(s_post - 0.5)
        alpha_dyn = conf_drift / (conf_drift + conf_post + 1e-8)
        s_conf = alpha_dyn * s_drift + (1 - alpha_dyn) * s_post
        auc_conf = auc_safe(y, s_conf)

        all_results[gen] = {
            'drift_auc': round(auc_drift, 4),
            'posture_auc': round(auc_post, 4),
            'logodds_auc': round(auc_logodds, 4),
            'best_static_alpha': round(best_alpha, 2),
            'best_static_auc': round(best_auc, 4),
            'conf_weighted_auc': round(auc_conf, 4),
            'alpha_sweep': sweep,
        }

        df['score_dual_logodds'] = s_logodds
        df['score_dual_alpha_best'] = best_alpha * s_drift + (1 - best_alpha) * s_post
        df['score_dual_conf'] = s_conf
        df.to_csv(out_dir / f'fused_scores_{gen}.csv', index=False)

        print(f"  {gen:30s}: drift={auc_drift:.4f}  posture={auc_post:.4f}  "
              f"log-odds={auc_logodds:.4f}  alpha*={best_alpha:.2f}->{best_auc:.4f}  conf={auc_conf:.4f}")

    print(f"\n{'='*70}")
    print("Auxiliary alpha sweep (mean AUC across generators):")

    global_sweep = {}
    for a in alphas:
        aucs = []
        for gen, df in gen_data.items():
            y = df['label'].values
            s_dual = a * df['score_drift'].values + (1 - a) * df['score_posture'].values
            aucs.append(auc_safe(y, s_dual))
        mean_auc = float(np.mean(aucs)) if aucs else float('nan')
        global_sweep[f'{a:.2f}'] = round(mean_auc, 4)

    if global_sweep:
        best_global_alpha = float(max(global_sweep, key=lambda k: global_sweep[k]))
        best_global_auc = global_sweep[f'{best_global_alpha:.2f}']
        for a in [0.0, 0.25, 0.5, 0.75, 1.0]:
            print(f"  alpha={a:.2f}: mean AUC = {global_sweep[f'{a:.2f}']:.4f}")
        print(f"  best:  alpha={best_global_alpha:.2f} -> {best_global_auc:.4f}")
    else:
        best_global_alpha, best_global_auc = float('nan'), float('nan')

    conf_aucs = [all_results[g]['conf_weighted_auc'] for g in gen_data]
    mean_conf_auc = float(np.mean(conf_aucs)) if conf_aucs else float('nan')

    print(f"\n{'='*78}")
    print(f"{'Generator':30s} {'Drift':>7s} {'Posture':>8s} {'LogOdds':>8s} {'AlphaBst':>9s} {'Conf':>7s}")
    print(f"{'-'*78}")

    table_rows = []
    for gen in generators:
        if gen not in all_results:
            continue
        r = all_results[gen]
        table_rows.append({
            'generator': gen,
            'drift_auc': r['drift_auc'],
            'posture_auc': r['posture_auc'],
            'logodds_auc': r['logodds_auc'],
            'best_per_gen_alpha': r['best_static_alpha'],
            'best_per_gen_auc': r['best_static_auc'],
            'conf_weighted_auc': r['conf_weighted_auc'],
        })
        print(f"  {gen:30s} {r['drift_auc']:7.4f} {r['posture_auc']:8.4f} "
              f"{r['logodds_auc']:8.4f} {r['best_static_auc']:9.4f} {r['conf_weighted_auc']:7.4f}")

    table_df = pd.DataFrame(table_rows)
    table_df.to_csv(out_dir / 'fusion_table.csv', index=False)

    if len(table_df) == 0:
        print("\n[Warning] No generator had both score files; nothing to summarise.")
        return

    mean_drift = table_df['drift_auc'].mean()
    mean_post = table_df['posture_auc'].mean()
    mean_logodds = table_df['logodds_auc'].mean()
    mean_best = table_df['best_per_gen_auc'].mean()

    print(f"{'-'*78}")
    print(f"  {'MEAN':30s} {mean_drift:7.4f} {mean_post:8.4f} "
          f"{mean_logodds:8.4f} {mean_best:9.4f} {mean_conf_auc:7.4f}")
    print(f"  Primary fusion (log-odds, parameter-free): mean AUC = {mean_logodds:.4f}")
    print(f"  Aux alpha-sweep best: alpha={best_global_alpha:.2f} -> mean AUC = {best_global_auc:.4f}")
    print(f"{'='*78}")

    final = {
        'fusion_rule': 'sigmoid( logit(s_drift) + logit(s_posture) )',
        'primary_logodds_mean_auc': round(mean_logodds, 4),
        'aux_global_best_alpha': best_global_alpha,
        'aux_global_best_mean_auc': best_global_auc,
        'aux_conf_weighted_mean_auc': round(mean_conf_auc, 4),
        'mean_drift_auc': round(mean_drift, 4),
        'mean_posture_auc': round(mean_post, 4),
        'aux_alpha_sweep': global_sweep,
        'per_generator': all_results,
    }
    with open(out_dir / 'fusion_results.json', 'w') as f:
        json.dump(final, f, indent=2)

    print(f"\n[Done] All outputs in {out_dir}")


if __name__ == '__main__':
    main()
