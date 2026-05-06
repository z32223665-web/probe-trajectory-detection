# Manifold Signatures from Diffusion Inversion

Reference code for the dual-stream AI-generated image detector. A frozen
Stable Diffusion v1.4 probe inverts the input image; the resulting trajectory
yields two complementary signatures that are classified separately and fused.

- **Posture stream** — Normal–Tangent decomposition of each inversion update.
- **Drift stream** — 20-channel spatial differences from cached latents.
- **Fusion** — parameter-free log-odds:
  `s_dual = σ(logit(s_drift) + logit(s_posture))`. No tuning weight; a stream
  whose probability is near 0.5 contributes near zero to the fused logit, so
  the rule self-suppresses uninformative streams under regime shift.

## Layout

```
core/                       method code
  extract_trajectory.py     DDIM inversion + NT/Zt/Zi extraction
  models.py                 ZtZiDualStemConvNeXt (drift stream)
  train_posture_classifier  posture-stream MLP training
  train_drift_classifier    drift-stream ConvNeXt training
  infer_drift_*             drift-stream evaluation / per-sample scores
  fusion_eval.py            log-odds fusion of the two streams
preprocessing/              512x512 strict centre crop
```

## Setup

```bash
pip install -r requirements.txt
```

SD v1.4 weights (`CompVis/stable-diffusion-v1-4`) are pulled from Hugging
Face on first run.

## Pipeline

```bash
# 1. Preprocess: 512x512 strict centre crop (no upscaling)
python preprocessing/preprocess_strict_crop.py \
    --src_root <RAW> --crop_root <PRE> --size 512

# 2. Extract trajectory features (DDIM 30-step inversion, fp16)
#    Single-GPU; for multi-GPU split your data and run one shard per GPU
#    (the script supports --num_shards / --shard_id).
CUDA_VISIBLE_DEVICES=0 python core/extract_trajectory.py \
    --real_dir <PRE>/real --fake_dir <PRE>/fake \
    --output_csv <OUT>/trajectories.csv \
    --model_id CompVis/stable-diffusion-v1-4 \
    --steps 30 --loop_type latent --prompt "" --dtype fp16 \
    --batch_size 32 --num_workers 4 \
    --save_zt --save_zi --zi_indices "6,15,24" --zt_root <OUT>/zt_cache \
    --save_nt --nt_root <OUT>/nt_cache --nt_format per_sample_pt

# 3. Train the two streams
python core/train_posture_classifier.py --nt_root <NT> --train_csv <CSV> --out_dir <CKPT>/posture
python core/train_drift_classifier.py   --zt_root <ZT> --out_dir <CKPT>/drift

# 4. Per-sample scores + fusion
python core/infer_drift_scores.py --ckpt <CKPT>/drift/best.pt \
    --search_roots <ZT_EVAL> --out_dir <RES>/drift_scores
python core/fusion_eval.py --drift_score_dir <RES>/drift_scores \
    --posture_score_dir <RES>/posture_scores --out_dir <RES>/fusion
```

Each script prints its full argument list with `--help`.

## Defaults that matter

- `--steps 30` and `--loop_type latent` define the canonical DDIM inversion.
- `--zi_indices "6,15,24"` selects the intermediate latents fed to the drift
  stream; the 20-channel input expects exactly these three plus the round-trip
  endpoints.
- `--nt_indices` controls which steps are written to the NT cache.
- `--dtype fp16` is the default; switch to `fp32` only if cross-hardware
  reproducibility matters.

## License

Academic, non-commercial use. SD v1.4 weights remain under their original
CreativeML Open RAIL-M license.
