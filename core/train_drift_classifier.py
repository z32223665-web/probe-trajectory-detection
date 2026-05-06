import argparse
import os
import glob
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import roc_auc_score

from models import ZtZiDualStemConvNeXt

def set_seed(seed: int = 42, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)

    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

def safe_replace_zt1_to_zt2(p: str) -> str:
    return p.replace(f"{os.sep}Zt1{os.sep}", f"{os.sep}Zt2{os.sep}")

def get_zi_path_from_zt1(p_zt1: str, zi_index: int) -> str:
    token = f"{os.sep}Zt1{os.sep}"
    if token not in p_zt1:
        raise ValueError(f"Unexpected path (no /Zt1/): {p_zt1}")
    base, tail = p_zt1.split(token, 1)
    return os.path.join(base, "Zi", f"step{zi_index:03d}", tail)

@dataclass
class Sample:
    zt1: str
    zt2: str
    label: int

class ZtMultiDataset(Dataset):
    """
    Build inputs from Zt1/Zt2 plus optional Zi (multiple indices).
    Input:
      base: 8ch = [abs(zt1-zt2), (zt1-zt2)]
      for each Zi: add 4ch diff block
    """
    def __init__(
        self,
        run_dir: str,
        zi_indices: Optional[List[int]] = None,
        zi_mode: str = "zt1_minus_zi",
        limit_per_class: Optional[int] = None,
        aug: bool = False,
        require_all_zi: bool = False,
    ):
        self.samples: List[Sample] = []
        self.zi_indices = zi_indices or []
        self.zi_mode = zi_mode
        self.aug = aug
        self.require_all_zi = require_all_zi

        self._collect(run_dir, label=0, limit=limit_per_class)
        self._collect(run_dir, label=1, limit=limit_per_class)

    def _collect(self, run_dir: str, label: int, limit: Optional[int]):
        cls = "real" if label == 0 else "fake"
        zt1_files = sorted(glob.glob(os.path.join(run_dir, "Zt1", cls, "*.pt")))
        if limit is not None:
            zt1_files = zt1_files[:limit]

        for p1 in zt1_files:
            p2 = safe_replace_zt1_to_zt2(p1)
            if not os.path.exists(p2):
                continue
            self.samples.append(Sample(zt1=p1, zt2=p2, label=label))

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _load_z(path: str) -> torch.Tensor:
        obj = torch.load(path, map_location="cpu")
        z = obj["z"].float()
        return z

    def _build_x(self, zt1: torch.Tensor, zt2: torch.Tensor, z_list: List[torch.Tensor]) -> torch.Tensor:
        dz = zt1 - zt2
        adz = dz.abs()

        parts = [adz, dz]

        for zi in z_list:
            if self.zi_mode == "zt1_minus_zi":
                d = zt1 - zi
            elif self.zi_mode == "zi_minus_zt2":
                d = zi - zt2
            elif self.zi_mode == "zt1_minus_zi_abs":
                d = (zt1 - zi).abs()
            else:
                raise ValueError(f"Unknown zi_mode: {self.zi_mode}")
            parts.append(d)

        x = torch.cat(parts, dim=0)
        return x

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        zt1 = self._load_z(s.zt1)
        zt2 = self._load_z(s.zt2)

        z_list = []
        for zi_idx in self.zi_indices:
            pzi = get_zi_path_from_zt1(s.zt1, zi_idx)
            if os.path.exists(pzi):
                z_list.append(self._load_z(pzi))
            else:
                if self.require_all_zi:
                    raise FileNotFoundError(f"Missing Zi: {pzi}")
                z_list.append(torch.zeros_like(zt1))

        x = self._build_x(zt1, zt2, z_list)
        y = torch.tensor(float(s.label), dtype=torch.float32)

        if self.aug:
            if random.random() > 0.5:
                x = torch.flip(x, dims=[2])
            if random.random() > 0.5:
                x = torch.flip(x, dims=[1])
            k = random.randint(0, 3)
            if k:
                x = torch.rot90(x, k, dims=[1, 2])

        return x, y

def infer_in_ch(zi_indices: List[int]) -> int:
    return 8 + 4 * len(zi_indices)

def stratified_split_indices(labels: List[int], val_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    """
    Stratified split to avoid val being single-class (which crashes AUC).
    """
    rng = random.Random(seed)
    idx0 = [i for i, y in enumerate(labels) if y == 0]
    idx1 = [i for i, y in enumerate(labels) if y == 1]
    rng.shuffle(idx0)
    rng.shuffle(idx1)

    n0_val = int(len(idx0) * val_ratio)
    n1_val = int(len(idx1) * val_ratio)

    val_idx = idx0[:n0_val] + idx1[:n1_val]
    train_idx = idx0[n0_val:] + idx1[n1_val:]

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx

def make_loader(ds: Dataset, batch_size: int, num_workers: int, shuffle: bool,
                pin_memory: bool, persistent_workers: bool, prefetch_factor: int):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(persistent_workers and num_workers > 0),
        prefetch_factor=(prefetch_factor if num_workers > 0 else None),
    )

def choose_amp_dtype(use_amp: bool) -> Optional[torch.dtype]:
    if not use_amp or (not torch.cuda.is_available()):
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16

def train_one_epoch(
    model: nn.Module,
    dl: DataLoader,
    optimizer,
    criterion,
    device: str,
    amp_dtype: Optional[torch.dtype],
    grad_scaler: Optional[torch.cuda.amp.GradScaler],
    grad_accum: int = 1,
    clip_grad: float = 0.0,
):
    model.train()
    total_loss = 0.0
    n = 0

    optimizer.zero_grad(set_to_none=True)

    for step, (x, y) in enumerate(dl, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if amp_dtype is not None:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(x)
                loss = criterion(logits, y) / max(grad_accum, 1)
        else:
            logits = model(x)
            loss = criterion(logits, y) / max(grad_accum, 1)

        if grad_scaler is not None:
            grad_scaler.scale(loss).backward()
        else:
            loss.backward()

        if (step % grad_accum) == 0:
            if clip_grad > 0:
                if grad_scaler is not None:
                    grad_scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)

            if grad_scaler is not None:
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * x.size(0) * max(grad_accum, 1)
        n += x.size(0)

    return total_loss / max(n, 1)

@torch.no_grad()
def eval_metrics(model: nn.Module, dl: DataLoader, device: str) -> Dict[str, float]:
    model.eval()
    ys = []
    ps = []
    for x, y in dl:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        prob = torch.sigmoid(logits).detach().cpu().numpy()
        ys.append(y.numpy())
        ps.append(prob)

    y_true = np.concatenate(ys, axis=0)
    y_pred = np.concatenate(ps, axis=0)

    auc = float("nan")
    uniq = np.unique(y_true)
    if uniq.size >= 2:
        try:
            auc = float(roc_auc_score(y_true, y_pred))
        except Exception:
            auc = float("nan")

    acc = float(((y_pred >= 0.5).astype(np.float32) == y_true.astype(np.float32)).mean())

    return {"auc": auc, "acc": acc}

def main():
    p = argparse.ArgumentParser()

    p.add_argument("--train_dir", required=True, help="dir containing Zt1/{real,fake}, Zt2/{real,fake}, (Zi if used)")
    p.add_argument("--val_dir", type=str, default="", help="optional fixed val dir (same structure as train_dir)")

    p.add_argument("--out_dir", required=True)

    p.add_argument("--zi_indices", type=str, default="", help="e.g. '6,15,24' or empty for only Zt")
    p.add_argument("--zi_mode", type=str, default="zt1_minus_zi",
                  choices=["zt1_minus_zi", "zi_minus_zt2", "zt1_minus_zi_abs"])
    p.add_argument("--require_all_zi", action="store_true", help="if set, missing Zi will error")

    p.add_argument("--val_ratio", type=float, default=0.2)

    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--grad_accum", type=int, default=1, help="gradient accumulation steps")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true")

    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=5e-4)

    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--drop_path", type=float, default=0.1)

    p.add_argument("--width", type=int, default=96)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--width_fine", type=int, default=64)
    p.add_argument("--width_drift", type=int, default=64)

    p.add_argument("--use_gn", action="store_true")
    p.add_argument("--gn_groups", type=int, default=32)
    p.add_argument("--use_gate", action="store_true")

    p.add_argument("--amp", action="store_true", help="use autocast (bf16 if supported, else fp16)")
    p.add_argument("--checkpoint_blocks", action="store_true", help="torch checkpoint to save VRAM")
    p.add_argument("--channels_last", action="store_true", help="use channels_last memory format")
    p.add_argument("--clip_grad", type=float, default=0.0)

    p.add_argument("--limit", type=int, default=0, help="limit per class (0 means no limit)")
    p.add_argument("--no_aug", action="store_true")
    p.add_argument("--pin_memory", action="store_true")
    p.add_argument("--persistent_workers", action="store_true")
    p.add_argument("--prefetch_factor", type=int, default=2)

    args = p.parse_args()
    set_seed(args.seed, deterministic=args.deterministic)

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    zi_indices = []
    if args.zi_indices.strip():
        zi_indices = [int(x) for x in args.zi_indices.split(",") if x.strip()]

    in_ch = infer_in_ch(zi_indices)
    print(f"[Info] zi_indices={zi_indices} -> in_ch={in_ch}")

    limit = args.limit if args.limit > 0 else None

    ds_train_full = ZtMultiDataset(
        run_dir=args.train_dir,
        zi_indices=zi_indices,
        zi_mode=args.zi_mode,
        limit_per_class=limit,
        aug=(not args.no_aug),
        require_all_zi=args.require_all_zi,
    )
    if len(ds_train_full) == 0:
        raise RuntimeError("Train dataset is empty. Check your train_dir paths and Zt cache.")

    if args.val_dir.strip():
        ds_val = ZtMultiDataset(
            run_dir=args.val_dir,
            zi_indices=zi_indices,
            zi_mode=args.zi_mode,
            limit_per_class=limit,
            aug=False,
            require_all_zi=args.require_all_zi,
        )
        if len(ds_val) == 0:
            raise RuntimeError("Val dataset is empty. Check your val_dir.")
        ds_train = ds_train_full
        print(f"[Info] Using fixed val_dir: {args.val_dir} (val={len(ds_val)})")
    else:
        labels = [s.label for s in ds_train_full.samples]
        tr_idx, va_idx = stratified_split_indices(labels, val_ratio=args.val_ratio, seed=args.seed)
        ds_train = Subset(ds_train_full, tr_idx)
        ds_val = Subset(ds_train_full, va_idx)
        print(f"[Info] Stratified split: train={len(ds_train)} val={len(ds_val)} (val_ratio={args.val_ratio})")

    dl_train = make_loader(
        ds_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor,
    )
    dl_val = make_loader(
        ds_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
        prefetch_factor=args.prefetch_factor,
    )

    model = ZtZiDualStemConvNeXt(
        in_ch=in_ch,
        out_dim=1,
        fine_ch=8,

        width=args.width,
        depth=args.depth,

        stage_downsample=(True, True, False),

        use_groupnorm=bool(args.use_gn),
        num_groups=int(args.gn_groups),
        use_gate=bool(args.use_gate),

        drop_path=float(args.drop_path),
        dropout=float(args.dropout),

        checkpoint_blocks=bool(args.checkpoint_blocks),
        channels_last=bool(args.channels_last),

        width_fine=int(args.width_fine),
        width_drift=int(args.width_drift),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    amp_dtype = choose_amp_dtype(args.amp and device.startswith("cuda"))
    grad_scaler = None
    if amp_dtype == torch.float16:
        grad_scaler = torch.cuda.amp.GradScaler(enabled=True)

    best_metric = -1.0
    best_path = os.path.join(args.out_dir, "best.pt")
    last_path = os.path.join(args.out_dir, "last.pt")

    cfg_path = os.path.join(args.out_dir, "train_config.txt")
    with open(cfg_path, "w") as f:
        for k, v in sorted(vars(args).items()):
            f.write(f"{k}={v}\n")
        f.write(f"in_ch={in_ch}\n")
        f.write(f"zi_indices={zi_indices}\n")

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(
            model=model,
            dl=dl_train,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            amp_dtype=amp_dtype,
            grad_scaler=grad_scaler,
            grad_accum=max(1, args.grad_accum),
            clip_grad=float(args.clip_grad),
        )
        metrics = eval_metrics(model, dl_val, device)

        auc = metrics["auc"]
        acc = metrics["acc"]
        if not np.isfinite(auc):
            metric = acc
            metric_name = "acc"
        else:
            metric = auc
            metric_name = "auc"

        print(f"Epoch {epoch:02d}/{args.epochs} | loss={loss:.4f} | val_auc={auc:.4f} | val_acc={acc:.4f} | best_by={metric_name}")

        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_kwargs": {
                    "in_ch": in_ch,
                    "out_dim": 1,
                    "fine_ch": 8,
                    "width": args.width,
                    "depth": args.depth,
                    "stage_downsample": (True, True, False),
                    "use_groupnorm": bool(args.use_gn),
                    "num_groups": int(args.gn_groups),
                    "use_gate": bool(args.use_gate),
                    "drop_path": float(args.drop_path),
                    "dropout": float(args.dropout),
                    "checkpoint_blocks": bool(args.checkpoint_blocks),
                    "channels_last": bool(args.channels_last),
                    "width_fine": int(args.width_fine),
                    "width_drift": int(args.width_drift),
                },
                "zi_indices": zi_indices,
                "zi_mode": args.zi_mode,
                "epoch": epoch,
                "val_auc": float(auc) if np.isfinite(auc) else float("nan"),
                "val_acc": float(acc),
            },
            last_path,
        )

        if metric > best_metric:
            best_metric = metric
            torch.save(torch.load(last_path, map_location="cpu"), best_path)

    print(f"[Done] best_metric={best_metric:.4f} saved -> {best_path}")
    print(f"[Done] last saved -> {last_path}")

if __name__ == "__main__":
    main()
