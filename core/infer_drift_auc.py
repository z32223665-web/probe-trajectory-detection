#!/usr/bin/env python3

import argparse
import os
import glob
import json
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score

from models import ZtZiDualStemConvNeXt

def safe_replace_zt1_to_zt2(p: str) -> str:
    return p.replace(f"{os.sep}Zt1{os.sep}", f"{os.sep}Zt2{os.sep}")

def get_zi_path_from_zt1(p_zt1: str, zi_index: int) -> str:
    token = f"{os.sep}Zt1{os.sep}"
    if token not in p_zt1:
        raise ValueError(f"Unexpected path (no /Zt1/): {p_zt1}")
    base, tail = p_zt1.split(token, 1)
    return os.path.join(base, "Zi", f"step{zi_index:03d}", tail)

def parse_zi_indices(s: str) -> List[int]:
    s = (s or "").strip()
    if not s:
        return []
    out = []
    for part in s.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    out = sorted(list(set(out)))
    return out

@dataclass
class Sample:
    zt1: str
    zt2: str
    label: int

class ZtMultiDataset(Dataset):
    """
    Input channels:
      base 8ch = [abs(zt1-zt2), (zt1-zt2)]
      + for each Zi: 4ch diff block
    """

    def __init__(
        self,
        run_dir: str,
        zi_indices: Optional[List[int]] = None,
        zi_mode: str = "zt1_minus_zi",
        limit_per_class: Optional[int] = None,
        require_all_zi: bool = False,
    ):
        self.run_dir = run_dir
        self.zi_indices = zi_indices or []
        self.zi_mode = zi_mode
        self.limit_per_class = limit_per_class
        self.require_all_zi = require_all_zi

        self.samples: List[Sample] = []
        self._collect(label=0)
        self._collect(label=1)

        if len(self.samples) == 0:
            raise RuntimeError(f"Empty dataset: {run_dir}")

    def _collect(self, label: int):
        cls = "real" if label == 0 else "fake"
        zt1_files = sorted(glob.glob(os.path.join(self.run_dir, "Zt1", cls, "*.pt")))
        if self.limit_per_class is not None:
            zt1_files = zt1_files[: self.limit_per_class]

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
        y = float(s.label)
        return x, y

def infer_in_ch(zi_indices: List[int]) -> int:
    return 8 + 4 * len(zi_indices)

@torch.inference_mode()
def eval_auc_acc(
    model: torch.nn.Module,
    dl: DataLoader,
    device: str,
    amp: bool = False,
    amp_dtype: Optional[torch.dtype] = None,
    channels_last: bool = False,
) -> Dict[str, float]:
    model.eval()

    ys = []
    ps = []

    for x, y in dl:
        x = x.to(device, non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)

        if amp and (device.startswith("cuda")):
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                logits = model(x)
        else:
            logits = model(x)

        prob = torch.sigmoid(logits).detach().float().cpu().numpy().reshape(-1)
        ys.append(np.asarray(y, dtype=np.float32).reshape(-1))
        ps.append(prob)

    y_true = np.concatenate(ys, axis=0)
    y_pred = np.concatenate(ps, axis=0)

    uniq = np.unique(y_true)
    auc = float("nan")
    if uniq.size >= 2:
        auc = float(roc_auc_score(y_true, y_pred))

    acc = float(((y_pred >= 0.5).astype(np.float32) == y_true.astype(np.float32)).mean())

    n_real = int((y_true == 0).sum())
    n_fake = int((y_true == 1).sum())

    return {
        "auc": auc,
        "acc": acc,
        "n": int(len(y_true)),
        "n_real": n_real,
        "n_fake": n_fake,
    }

def choose_amp_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16

def load_model_from_ckpt(ckpt_path: str, device: str) -> Tuple[torch.nn.Module, Dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "model_kwargs" not in ckpt or "state_dict" not in ckpt:
        raise RuntimeError(f"Bad ckpt format: {ckpt_path} (need state_dict + model_kwargs)")

    mk = dict(ckpt["model_kwargs"])
    model = ZtZiDualStemConvNeXt(**mk).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model, ckpt

def looks_like_run_dir(d: str) -> bool:
    return (
        os.path.isdir(os.path.join(d, "Zt1", "real")) and
        os.path.isdir(os.path.join(d, "Zt1", "fake")) and
        os.path.isdir(os.path.join(d, "Zt2", "real")) and
        os.path.isdir(os.path.join(d, "Zt2", "fake"))
    )

def list_run_dirs(data_root: str) -> List[str]:
    subs = []
    for p in sorted(glob.glob(os.path.join(data_root, "*"))):
        if os.path.isdir(p) and looks_like_run_dir(p):
            subs.append(p)
    return subs

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--ckpt", required=True, help="best.pt from training")

    ap.add_argument("--data_dir", default="", help="single run_dir to eval")
    ap.add_argument("--data_root", default="", help="eval all subdirs under this root (each is a run_dir)")

    ap.add_argument("--out_json", default="", help="optional: save results json")
    ap.add_argument("--out_csv", default="", help="optional: save per-run summary csv (when using data_root)")

    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--pin_memory", action="store_true")
    ap.add_argument("--persistent_workers", action="store_true")

    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--amp", action="store_true", help="use autocast for inference")
    ap.add_argument("--channels_last", action="store_true")

    ap.add_argument("--limit_per_class", type=int, default=0)
    ap.add_argument("--require_all_zi", action="store_true")

    ap.add_argument("--override_zi_indices", default="", help="optional override, e.g. '6,15'")
    ap.add_argument("--override_zi_mode", default="", help="optional override")

    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    model, ckpt = load_model_from_ckpt(args.ckpt, device=device)

    zi_indices = ckpt.get("zi_indices", [])
    zi_mode = ckpt.get("zi_mode", "zt1_minus_zi")

    if args.override_zi_indices.strip():
        zi_indices = parse_zi_indices(args.override_zi_indices)
    if args.override_zi_mode.strip():
        zi_mode = args.override_zi_mode.strip()

    in_ch_expected = ckpt["model_kwargs"].get("in_ch", None)
    in_ch_actual = infer_in_ch(zi_indices)
    if in_ch_expected is not None and int(in_ch_expected) != int(in_ch_actual):
        raise RuntimeError(
            f"in_ch mismatch: ckpt expects {in_ch_expected}, but zi_indices={zi_indices} -> {in_ch_actual}. "
            f"Do not override zi_indices unless you also retrain."
        )

    limit = args.limit_per_class if args.limit_per_class > 0 else None

    amp_dtype = choose_amp_dtype() if (args.amp and device.startswith("cuda")) else None

    def make_loader_for_dir(run_dir: str) -> DataLoader:
        ds = ZtMultiDataset(
            run_dir=run_dir,
            zi_indices=zi_indices,
            zi_mode=zi_mode,
            limit_per_class=limit,
            require_all_zi=args.require_all_zi,
        )
        dl = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(args.pin_memory and device.startswith("cuda")),
            persistent_workers=(args.persistent_workers and args.num_workers > 0),
        )
        return dl

    results = {
        "ckpt": args.ckpt,
        "device": device,
        "amp": bool(args.amp),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "none",
        "channels_last": bool(args.channels_last),
        "zi_indices": zi_indices,
        "zi_mode": zi_mode,
        "model_kwargs": ckpt.get("model_kwargs", {}),
        "runs": [],
    }

    if args.data_dir.strip():
        run_dir = args.data_dir
        dl = make_loader_for_dir(run_dir)
        m = eval_auc_acc(
            model=model,
            dl=dl,
            device=device,
            amp=args.amp,
            amp_dtype=amp_dtype,
            channels_last=args.channels_last,
        )
        item = {"name": os.path.basename(run_dir.rstrip("/")), "run_dir": run_dir, **m}
        results["runs"].append(item)

        print(json.dumps(item, indent=2))

    elif args.data_root.strip():
        run_dirs = list_run_dirs(args.data_root)
        if not run_dirs:
            raise RuntimeError(f"No valid run dirs found under data_root: {args.data_root}")

        rows = []
        for rd in run_dirs:
            name = os.path.basename(rd.rstrip("/"))
            dl = make_loader_for_dir(rd)
            m = eval_auc_acc(
                model=model,
                dl=dl,
                device=device,
                amp=args.amp,
                amp_dtype=amp_dtype,
                channels_last=args.channels_last,
            )
            item = {"name": name, "run_dir": rd, **m}
            results["runs"].append(item)
            rows.append(item)
            print(f"[{name}] AUC={m['auc']:.6f} ACC={m['acc']:.6f} n={m['n']} (real={m['n_real']} fake={m['n_fake']})")

        if args.out_csv.strip():
            import csv
            os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
            with open(args.out_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["name","run_dir","auc","acc","n","n_real","n_fake"])
                w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k, "") for k in w.fieldnames})
            print(f"[OK] saved csv -> {args.out_csv}")

        aucs = [r["auc"] for r in rows if np.isfinite(r["auc"])]
        accs = [r["acc"] for r in rows]
        if aucs:
            print(f"[MEAN] AUC={float(np.mean(aucs)):.6f} over {len(aucs)} runs (nan excluded)")
        print(f"[MEAN] ACC={float(np.mean(accs)):.6f} over {len(accs)} runs")

    else:
        raise RuntimeError("Provide either --data_dir or --data_root")

    if args.out_json.strip():
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[OK] saved json -> {args.out_json}")

if __name__ == "__main__":
    main()
