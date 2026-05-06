#!/usr/bin/env python3

import argparse
import csv
import os
import json
import time
import hashlib
import logging
import tempfile
from dataclasses import asdict, dataclass
from typing import List, Tuple, Dict, Any, Optional, Set

import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from diffusers import StableDiffusionPipeline, DDIMScheduler

try:
    from diffusers import PixArtAlphaPipeline
    _HAS_PIXART = True
except Exception:
    _HAS_PIXART = False

LATENT_SCALE = 0.18215
UID_HEX_LENGTH = 16
CSV_FLUSH_ROWS = 500

class ImageDataset(Dataset):
    """
    Samples: (abs_path, rel_path, label, uid_hex16, uid_int)
    label: 0 = real, 1 = fake

    Sharding: keep sample iff (uid_int % num_shards == shard_id)
    """

    def __init__(
        self,
        real_dir: str,
        fake_dir: str,
        image_size: int = 512,
        num_shards: int = 1,
        shard_id: int = 0,
    ):
        assert num_shards >= 1
        assert 0 <= shard_id < num_shards

        self.image_size = image_size
        self.num_shards = num_shards
        self.shard_id = shard_id

        self.samples: List[Tuple[str, str, int, str, int]] = []
        self._collect(real_dir, label=0)
        self._collect(fake_dir, label=1)
        self.samples.sort(key=lambda x: x[1])

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    @staticmethod
    def make_uid(rel_path: str) -> str:
        return hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:UID_HEX_LENGTH]

    def _collect(self, root: str, label: int):
        valid_exts = {".png", ".jpg", ".jpeg"}
        root = os.path.abspath(root)
        for dp, _, filenames in os.walk(root):
            for f in filenames:
                if os.path.splitext(f)[1].lower() not in valid_exts:
                    continue
                abs_path = os.path.join(dp, f)
                rel_path = os.path.relpath(abs_path, root)
                rel_path = ("real/" if label == 0 else "fake/") + rel_path
                uid = self.make_uid(rel_path)
                uid_int = int(uid, 16)
                if (uid_int % self.num_shards) != self.shard_id:
                    continue
                self.samples.append((abs_path, rel_path, label, uid, uid_int))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        abs_path, rel_path, label, uid, _ = self.samples[idx]
        try:
            img = Image.open(abs_path).convert("RGB")
            if img.size != (self.image_size, self.image_size):
                img = img.resize((self.image_size, self.image_size), Image.BICUBIC)
            x = self.transform(img)
            return {"pixel_values": x, "path": abs_path, "rel_path": rel_path,
                    "uid": uid, "label": label, "ok": True}
        except Exception as e:
            logging.warning(f"Failed to load {abs_path}: {e}")
            x = torch.zeros(3, self.image_size, self.image_size)
            return {"pixel_values": x, "path": abs_path, "rel_path": rel_path,
                    "uid": uid, "label": label, "ok": False}

class RoundTripBatchExecutor:
    def __init__(self, model_id: str, device: str, dtype: torch.dtype,
                 probe_type: str = "sd"):
        self.device = device
        self.dtype = dtype
        self.probe_type = probe_type

        if probe_type == "pixart":
            if not _HAS_PIXART:
                raise RuntimeError("PixArtAlphaPipeline not available; upgrade diffusers")
            self.pipe = PixArtAlphaPipeline.from_pretrained(
                model_id, torch_dtype=dtype,
            ).to(device)
            self.pipe.set_progress_bar_config(disable=True)
            self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

            self.vae          = self.pipe.vae.eval()
            self.transformer  = self.pipe.transformer.eval()
            self.unet         = None
            self.tokenizer    = self.pipe.tokenizer
            self.text_encoder = self.pipe.text_encoder.eval()
        else:
            self.pipe = StableDiffusionPipeline.from_pretrained(
                model_id, torch_dtype=dtype, safety_checker=None,
            ).to(device)
            self.pipe.set_progress_bar_config(disable=True)
            self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)

            self.vae          = self.pipe.vae.eval()
            self.unet         = self.pipe.unet.eval()
            self.transformer  = None
            self.tokenizer    = self.pipe.tokenizer
            self.text_encoder = self.pipe.text_encoder.eval()

        self._t_index_cache:  Dict[int, Dict[int, int]] = {}
        self._text_emb_cache: Dict[Tuple[str, int], Any] = {}

        self.save_zt: bool = False
        self.save_zi: bool = False
        self.zi_indices: List[int] = []
        self.save_recon: bool = False
        self.overwrite: bool = False
        self.run_id: str = ""
        self.zt_root: Optional[str] = None
        self.nt_root: Optional[str] = None
        self.zt_dtype: torch.dtype = torch.float16
        self.strict_capture: bool = True
        self.nt_format: str = "per_sample_pt"

        self.dir_zt1_real: Optional[str] = None
        self.dir_zt1_fake: Optional[str] = None
        self.dir_zt2_real: Optional[str] = None
        self.dir_zt2_fake: Optional[str] = None
        self.dir_recon_real: Optional[str] = None
        self.dir_recon_fake: Optional[str] = None
        self.dir_zi_real: Dict[int, str] = {}
        self.dir_zi_fake: Dict[int, str] = {}
        self.dir_nt_real: Optional[str] = None
        self.dir_nt_fake: Optional[str] = None
        self.run_meta: Dict[str, Any] = {}

        self.save_nt: bool = False
        self.nt_indices: List[int] = []
        self.save_eps: bool = False
        self.dir_eps_real: Dict[int, str] = {}
        self.dir_eps_fake: Dict[int, str] = {}
        self.resume_skipped_samples: int = 0

        self.projection_mode: str = "ref"
        self.proj_seed: int = 42
        self.proj_rng: Optional[torch.Generator] = None

    def configure_cache(
        self,
        save_zt: bool,
        zt_root: Optional[str],
        nt_root: Optional[str],
        run_id: str,
        save_recon: bool,
        overwrite: bool,
        zt_dtype: torch.dtype,
        run_meta: Dict[str, Any],
        save_zi: bool = False,
        zi_indices: Optional[List[int]] = None,
        save_nt: bool = False,
        nt_indices: Optional[List[int]] = None,
        nt_format: str = "per_sample_pt",
        save_eps: bool = False,
        strict_capture: bool = True,
    ):
        self.save_zt    = bool(save_zt)
        self.save_zi    = bool(save_zi)
        self.zi_indices = list(zi_indices) if zi_indices else []
        self.zt_root    = os.path.abspath(zt_root) if zt_root else None
        self.nt_root    = os.path.abspath(nt_root) if nt_root else None
        self.run_id     = run_id
        self.save_recon = bool(save_recon)
        self.overwrite  = bool(overwrite)
        self.zt_dtype   = zt_dtype
        self.run_meta   = dict(run_meta)
        self.save_nt    = bool(save_nt)
        self.nt_indices = list(nt_indices) if nt_indices else []
        self.nt_format  = nt_format
        self.save_eps   = bool(save_eps)
        self.strict_capture = bool(strict_capture)

        if self.save_nt and self.nt_format != "per_sample_pt":
            raise ValueError(f"Unsupported nt_format={self.nt_format!r}; only 'per_sample_pt' is supported.")

        needs_disk = self.save_zt or self.save_zi or self.save_nt or self.save_eps
        if not needs_disk:
            return
        if (self.save_zt or self.save_zi or self.save_eps) and not self.zt_root:
            raise ValueError("save_zt/save_zi/save_eps=True but zt_root is None")
        if self.save_nt and not self.nt_root:
            raise ValueError("save_nt=True but nt_root is None")

        base = os.path.join(self.zt_root, self.run_id) if self.zt_root else None

        if self.save_zt:
            assert base is not None
            for sub in ("Zt1/real", "Zt1/fake", "Zt2/real", "Zt2/fake"):
                os.makedirs(os.path.join(base, sub), exist_ok=True)
            self.dir_zt1_real = os.path.join(base, "Zt1", "real")
            self.dir_zt1_fake = os.path.join(base, "Zt1", "fake")
            self.dir_zt2_real = os.path.join(base, "Zt2", "real")
            self.dir_zt2_fake = os.path.join(base, "Zt2", "fake")
            if self.save_recon:
                self.dir_recon_real = os.path.join(base, "recon", "real")
                self.dir_recon_fake = os.path.join(base, "recon", "fake")
                os.makedirs(self.dir_recon_real, exist_ok=True)
                os.makedirs(self.dir_recon_fake, exist_ok=True)

        if self.save_zi:
            assert base is not None
            for k in self.zi_indices:
                dr = os.path.join(base, "Zi", f"step{k:03d}", "real")
                df_ = os.path.join(base, "Zi", f"step{k:03d}", "fake")
                os.makedirs(dr, exist_ok=True)
                os.makedirs(df_, exist_ok=True)
                self.dir_zi_real[k] = dr
                self.dir_zi_fake[k] = df_

        if self.save_nt:
            nt_base = os.path.join(self.nt_root, self.run_id, "NT")
            self.dir_nt_real = os.path.join(nt_base, "real")
            self.dir_nt_fake = os.path.join(nt_base, "fake")
            os.makedirs(self.dir_nt_real, exist_ok=True)
            os.makedirs(self.dir_nt_fake, exist_ok=True)

        if self.save_eps:
            assert base is not None
            for k in self.nt_indices:
                dr = os.path.join(base, "Eps", f"step{k:03d}", "real")
                df_ = os.path.join(base, "Eps", f"step{k:03d}", "fake")
                os.makedirs(dr, exist_ok=True)
                os.makedirs(df_, exist_ok=True)
                self.dir_eps_real[k] = dr
                self.dir_eps_fake[k] = df_

    @staticmethod
    def _atomic_torch_save(obj: Any, dst_path: str):
        dir_name = os.path.dirname(dst_path)
        os.makedirs(dir_name, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
        try:
            os.close(fd)
            torch.save(obj, tmp_path)
            os.replace(tmp_path, dst_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    def _zt_path(self, which: str, label: int, uid: str) -> str:
        d = (self.dir_zt1_fake if label == 1 else self.dir_zt1_real) if which == "Zt1" \
            else (self.dir_zt2_fake if label == 1 else self.dir_zt2_real)
        assert d is not None
        return os.path.join(d, f"{uid}.pt")

    def _zi_path(self, step: int, label: int, uid: str) -> str:
        d = (self.dir_zi_fake if label == 1 else self.dir_zi_real).get(step)
        if d is None:
            raise RuntimeError(f"Zi dir not configured for step {step}")
        return os.path.join(d, f"{uid}.pt")

    def _nt_path(self, label: int, uid: str) -> str:
        d = self.dir_nt_fake if label == 1 else self.dir_nt_real
        if d is None:
            raise RuntimeError("NT dir not configured")
        return os.path.join(d, f"{uid}.pt")

    def _eps_path(self, step: int, label: int, uid: str) -> str:
        d = (self.dir_eps_fake if label == 1 else self.dir_eps_real).get(step)
        if d is None:
            raise RuntimeError(f"Eps dir not configured for step {step}")
        return os.path.join(d, f"{uid}.pt")

    def _recon_path(self, label: int, uid: str) -> Optional[str]:
        if not self.save_recon:
            return None
        d = self.dir_recon_fake if label == 1 else self.dir_recon_real
        assert d is not None
        return os.path.join(d, f"{uid}.png")

    @torch.no_grad()
    def get_text_embeddings(self, prompt: str, batch_size: int):
        """For SD probes returns Tensor [B,L,D]. For PixArt returns
        (Tensor [B,L,D], attention_mask [B,L]).
        """
        key = (prompt, batch_size)
        if key not in self._text_emb_cache:
            text_input = self.tokenizer(
                prompt, padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True, return_tensors="pt",
            )
            ids = text_input.input_ids.to(self.device)
            if self.probe_type == "pixart":
                mask = text_input.attention_mask.to(self.device)
                emb = self.text_encoder(ids, attention_mask=mask)[0]
                self._text_emb_cache[key] = (
                    emb.expand(batch_size, -1, -1).contiguous(),
                    mask.expand(batch_size, -1).contiguous(),
                )
            else:
                emb = self.text_encoder(ids)[0]
                self._text_emb_cache[key] = emb.expand(batch_size, -1, -1).contiguous()
        return self._text_emb_cache[key]

    @torch.no_grad()
    def _predict_noise(self, z: torch.Tensor, t_int: int, emb_data) -> torch.Tensor:
        """Unified noise predictor for SD UNet and PixArt-α DiT."""
        if self.probe_type == "pixart":
            assert self.transformer is not None
            emb, mask = emb_data
            bsz, _, h_lat, w_lat = z.shape
            res = h_lat * 8
            device = z.device
            dt = z.dtype
            added = {
                "resolution":   torch.tensor([[res, res]] * bsz, device=device, dtype=dt),
                "aspect_ratio": torch.tensor([[1.0]] * bsz,      device=device, dtype=dt),
            }
            t_tensor = torch.tensor([t_int] * bsz, device=device, dtype=torch.long)
            pred = self.transformer(
                hidden_states=z,
                encoder_hidden_states=emb,
                encoder_attention_mask=mask,
                timestep=t_tensor,
                added_cond_kwargs=added,
                return_dict=False,
            )[0]
            in_ch = z.shape[1]
            if pred.shape[1] == 2 * in_ch:
                pred, _ = pred.chunk(2, dim=1)
            return pred
        else:
            assert self.unet is not None
            return self.unet(z, t_int, encoder_hidden_states=emb_data).sample

    def _build_t_index(self, steps: int):
        if steps in self._t_index_cache:
            return
        self.pipe.scheduler.set_timesteps(steps)
        ts = self.pipe.scheduler.timesteps
        self._t_index_cache[steps] = {int(ts[i].item()): i for i in range(len(ts))}

    def _alpha_cumprod(self, t: int, ref: torch.Tensor) -> torch.Tensor:
        a = self.pipe.scheduler.alphas_cumprod[t]
        if not torch.is_tensor(a):
            a = torch.tensor(a)
        return a.to(device=ref.device, dtype=ref.dtype)

    @torch.no_grad()
    def invert_ddim_one_step(
        self, x_t: torch.Tensor, eps_pred: torch.Tensor, t: int, t_next: int
    ) -> torch.Tensor:
        """Deterministic DDIM inversion step: x_t → x_{t_next}.
        Reference: Song et al. (2021), DDIM eq. (12) inverted.
        """
        alpha_t    = self._alpha_cumprod(t, x_t)
        alpha_next = self._alpha_cumprod(t_next, x_t)
        beta_t     = 1.0 - alpha_t
        denom      = torch.sqrt(alpha_t).clamp(min=1e-8)
        x0_hat = (x_t - torch.sqrt(beta_t) * eps_pred) / denom
        x_next = torch.sqrt(alpha_next) * x0_hat + torch.sqrt(1.0 - alpha_next) * eps_pred
        return x_next

    @torch.no_grad()
    def _denoise(self, latents: torch.Tensor, emb, steps: int) -> torch.Tensor:
        self.pipe.scheduler.set_timesteps(steps)
        curr = latents
        for t in self.pipe.scheduler.timesteps:
            t_int = int(t.item())
            eps   = self._predict_noise(curr, t_int, emb)
            curr  = self.pipe.scheduler.step(eps, t_int, curr).prev_sample
        return curr

    @torch.no_grad()
    def _invert_with_zi(
        self,
        latents: torch.Tensor,
        emb: torch.Tensor,
        steps: int,
        capture_steps_1based:    Optional[Set[int]] = None,
        capture_nt_steps_1based: Optional[Set[int]] = None,
        collect_nt_full:         bool = False,
        keep_eps_in_captures:    bool = False,
    ) -> Tuple[torch.Tensor, Dict[int, Dict[str, Any]], Optional[Dict[str, Any]]]:
        """
        Invert z0 → zT (ascending DDIM), capturing per-step information.

        capture_steps_1based    : steps at which to keep z tensor in cap["z"]
                                  (used by save_zi / save_zt consumers)
        capture_nt_steps_1based : steps at which to compute NT decomposition
                                  (r_norm, r_tang written to cap)
        keep_eps_in_captures    : also store raw ε_θ in cap["eps"] (for save_eps)

        BUG B fix — timestep semantics
          cap["t_curr"] = t_int   ← what ε_θ was conditioned on
          cap["t_next"] = t_next  ← what z corresponds to (z = x_{t_next})
          cap["z"]      = z after inversion step (lives at t_next)
          cap["eps"]    = ε_θ prediction (conditioned at t_curr)
        """
        self.pipe.scheduler.set_timesteps(steps)
        ts = self.pipe.scheduler.timesteps
        self._build_t_index(steps)
        t_to_i = self._t_index_cache[steps]

        iter_ts = list(reversed(ts.tolist()))
        curr    = latents
        captures: Dict[int, Dict[str, Any]] = {}
        nt_steps: List[int] = []
        nt_t_curr: List[int] = []
        nt_t_next: List[int] = []
        nt_r_norm: List[torch.Tensor] = []
        nt_r_tang: List[torch.Tensor] = []
        nt_r_total: List[torch.Tensor] = []
        nt_cos: List[torch.Tensor] = []

        all_capture: Set[int] = set()
        if capture_steps_1based:
            all_capture |= capture_steps_1based
        if capture_nt_steps_1based:
            all_capture |= capture_nt_steps_1based
        if collect_nt_full:
            all_capture |= set(range(1, steps + 1))

        for step_idx0, t_val in enumerate(iter_ts):
            t_int = int(t_val)

            need_nt_sparse = bool(capture_nt_steps_1based and
                                  (step_idx0 + 1) in capture_nt_steps_1based)
            need_nt = bool(collect_nt_full or need_nt_sparse)
            z_before = curr if need_nt else None

            eps = self._predict_noise(curr, t_int, emb)

            i      = t_to_i[t_int]
            t_next = int(ts[i - 1].item()) if i - 1 >= 0 else t_int

            curr = self.invert_ddim_one_step(curr, eps, t_int, t_next)

            step_1based = step_idx0 + 1
            if step_1based not in all_capture:
                continue

            cap: Dict[str, Any] = {
                "t_curr": t_int,
                "t_next": t_next,
            }

            need_z = capture_steps_1based and (step_1based in capture_steps_1based)
            if need_z:
                cap["z"] = curr.detach()

            if need_nt:
                dz = curr - z_before

                if self.projection_mode == "random":
                    if self.proj_rng is None:
                        self.proj_rng = torch.Generator(device=eps.device)
                        self.proj_rng.manual_seed(self.proj_seed)
                    u = torch.randn(eps.shape, device=eps.device, dtype=torch.float32,
                                    generator=self.proj_rng).to(eps.dtype)
                    u_fnorm = torch.linalg.vector_norm(
                        u.reshape(u.shape[0], -1), dim=1
                    ).view(-1, 1, 1, 1).clamp(min=1e-8)
                    eps_hat = u / u_fnorm
                else:
                    eps_fnorm = torch.linalg.vector_norm(
                        eps.reshape(eps.shape[0], -1), dim=1
                    ).view(-1, 1, 1, 1).clamp(min=1e-8)
                    eps_hat = eps / eps_fnorm

                proj = (dz * eps_hat).sum(dim=[1, 2, 3], keepdim=True)
                dz_norm = proj * eps_hat
                dz_tang = dz - dz_norm
                dz_total = torch.linalg.vector_norm(dz.reshape(dz.shape[0], -1), dim=1)
                cos = proj.view(proj.shape[0]) / dz_total.clamp(min=1e-8)

                r_norm_cpu = torch.linalg.vector_norm(
                    dz_norm.reshape(dz_norm.shape[0], -1), dim=1
                ).detach().float().cpu()
                r_tang_cpu = torch.linalg.vector_norm(
                    dz_tang.reshape(dz_tang.shape[0], -1), dim=1
                ).detach().float().cpu()
                r_total_cpu = dz_total.detach().float().cpu()
                cos_cpu = cos.detach().float().cpu()

                if collect_nt_full:
                    nt_steps.append(step_1based)
                    nt_t_curr.append(t_int)
                    nt_t_next.append(t_next)
                    nt_r_norm.append(r_norm_cpu)
                    nt_r_tang.append(r_tang_cpu)
                    nt_r_total.append(r_total_cpu)
                    nt_cos.append(cos_cpu)

                if need_nt_sparse:
                    cap["r_norm"] = r_norm_cpu
                    cap["r_tang"] = r_tang_cpu

                if keep_eps_in_captures and need_nt_sparse:
                    cap["eps"] = eps.detach()

            captures[step_1based] = cap

        nt_full: Optional[Dict[str, Any]] = None
        if collect_nt_full:
            if len(nt_steps) != steps:
                raise RuntimeError(
                    f"NT capture length mismatch: expected {steps}, got {len(nt_steps)}."
                )
            nt_full = {
                "timesteps_desc": [int(x) for x in ts.tolist()],
                "capture_order": "ascending_inversion",
                "step_1based": nt_steps,
                "t_curr": nt_t_curr,
                "t_next": nt_t_next,
                "r_norm": torch.stack(nt_r_norm, dim=0),
                "r_tang": torch.stack(nt_r_tang, dim=0),
                "r_total": torch.stack(nt_r_total, dim=0),
                "cos": torch.stack(nt_cos, dim=0),
            }

        return curr, captures, nt_full

    def _exists_all_outputs(self, uid: str, label: int) -> bool:
        """
        FIX A: Return False immediately when no disk outputs are requested.
        save_nt is now also a disk output (NT/<label>/<uid>.pt), so resume
        checks must include it to avoid silent partial outputs.
        """
        if not (self.save_zt or self.save_zi or self.save_nt or self.save_eps):
            return False

        if self.overwrite:
            return False

        if self.save_zt:
            if not (os.path.exists(self._zt_path("Zt1", label, uid)) and
                    os.path.exists(self._zt_path("Zt2", label, uid))):
                return False

        if self.save_zi:
            for k in self.zi_indices:
                if not os.path.exists(self._zi_path(k, label, uid)):
                    return False

        if self.save_nt:
            if not os.path.exists(self._nt_path(label, uid)):
                return False

        if self.save_eps:
            for k in self.nt_indices:
                if not os.path.exists(self._eps_path(k, label, uid)):
                    return False

        return True

    @torch.no_grad()
    def process_batch(
        self,
        batch:     Dict[str, Any],
        prompt:    str,
        steps:     int,
        loop_type: str,
    ) -> List[Dict[str, Any]]:
        assert loop_type in ("pixel", "latent")

        ok_mask = batch["ok"]
        if not torch.is_tensor(ok_mask):
            ok_mask = torch.tensor(ok_mask, dtype=torch.bool)
        if ok_mask.sum().item() == 0:
            return []

        imgs_all     = batch["pixel_values"][ok_mask]
        paths_all    = [p  for p,  ok in zip(batch["path"],     ok_mask.tolist()) if ok]
        rel_paths_all= [rp for rp, ok in zip(batch["rel_path"], ok_mask.tolist()) if ok]
        uids_all     = [u  for u,  ok in zip(batch["uid"],      ok_mask.tolist()) if ok]
        labels_all   = [int(l) for l, ok in zip(batch["label"], ok_mask.tolist()) if ok]

        keep_idx = [i for i in range(len(uids_all))
                    if not self._exists_all_outputs(uids_all[i], labels_all[i])]
        self.resume_skipped_samples += (len(uids_all) - len(keep_idx))
        if not keep_idx:
            return []

        keep_t = torch.tensor(keep_idx, dtype=torch.long)
        imgs   = imgs_all[keep_t].to(self.device, dtype=self.dtype)

        paths     = [paths_all[i]     for i in keep_idx]
        rel_paths = [rel_paths_all[i] for i in keep_idx]
        uids      = [uids_all[i]      for i in keep_idx]
        labels    = [labels_all[i]    for i in keep_idx]
        bs        = imgs.shape[0]

        emb = self.get_text_embeddings(prompt, bs)

        z0 = self.vae.encode(imgs).latent_dist.mode() * LATENT_SCALE

        zi_cap_set = set(self.zi_indices) if self.save_zi else None
        nt_cap_set = set(self.nt_indices) if self.save_nt else None

        zT1, zi_caps, nt_full = self._invert_with_zi(
            z0, emb, steps,
            capture_steps_1based    = zi_cap_set,
            capture_nt_steps_1based = nt_cap_set,
            collect_nt_full         = self.save_nt,
            keep_eps_in_captures    = self.save_eps,
        )

        recon_paths: List[Optional[str]] = [None] * bs
        if loop_type == "pixel":
            z0_rec    = self._denoise(zT1, emb, steps)
            pixel_rec = self.vae.decode(z0_rec / LATENT_SCALE).sample

            if self.save_recon:
                for i in range(bs):
                    out_img = self._recon_path(labels[i], uids[i])
                    recon_paths[i] = out_img
                    if out_img is None:
                        continue
                    if (not self.overwrite) and os.path.exists(out_img):
                        continue
                    x = (pixel_rec[i].detach().float().cpu().clamp(-1, 1) + 1.0) * 0.5
                    x = (x * 255.0).clamp(0, 255).byte()
                    img_pil = Image.fromarray(x.permute(1, 2, 0).numpy())
                    tmp = out_img + ".tmp"
                    img_pil.save(tmp, format="PNG")
                    os.replace(tmp, out_img)

            z0_new = self.vae.encode(pixel_rec).latent_dist.mode() * LATENT_SCALE
        else:
            z0_new = self._denoise(zT1, emb, steps)

        zT2, _, _ = self._invert_with_zi(z0_new, emb, steps)

        dist_end = (zT1 - zT2).pow(2).mean(dim=[1, 2, 3]).detach().cpu().numpy()

        zt1_paths: List[Optional[str]] = [None] * bs
        zt2_paths: List[Optional[str]] = [None] * bs
        if self.save_zt:
            for i in range(bs):
                p1, p2 = self._zt_path("Zt1", labels[i], uids[i]), \
                         self._zt_path("Zt2", labels[i], uids[i])
                zt1_paths[i], zt2_paths[i] = p1, p2
                meta = {"uid": uids[i], "label": labels[i],
                        "src_abs": paths[i], "src_rel": rel_paths[i],
                        "run_id": self.run_id, "run_meta": self.run_meta}
                if self.overwrite or not os.path.exists(p1):
                    self._atomic_torch_save(
                        {**meta, "z": zT1[i].detach().to("cpu", dtype=self.zt_dtype),
                         "which": "Zt1"}, p1)
                if self.overwrite or not os.path.exists(p2):
                    self._atomic_torch_save(
                        {**meta, "z": zT2[i].detach().to("cpu", dtype=self.zt_dtype),
                         "which": "Zt2"}, p2)

        zi_paths_per: List[Dict[int, Optional[str]]] = [dict() for _ in range(bs)]
        if self.save_zi:
            for k in self.zi_indices:
                cap = zi_caps.get(k)
                if cap is None or "z" not in cap:
                    if self.strict_capture:
                        raise RuntimeError(
                            f"strict_capture=True: Zi step {k} was not captured. "
                            "Check that zi_indices ⊆ [1, steps]."
                        )
                    logging.warning(f"Zi step {k} missing for batch; writing None.")
                    for i in range(bs):
                        zi_paths_per[i][k] = None
                    continue

                z_k = cap["z"]
                t_next_k = int(cap["t_next"])

                for i in range(bs):
                    pz = self._zi_path(k, labels[i], uids[i])
                    zi_paths_per[i][k] = pz
                    if (not self.overwrite) and os.path.exists(pz):
                        continue
                    self._atomic_torch_save(
                        {"z": z_k[i].detach().to("cpu", dtype=self.zt_dtype),
                         "uid": uids[i], "label": labels[i],
                         "src_abs": paths[i], "src_rel": rel_paths[i],
                         "which": f"Zi_step{k:03d}", "phase": "invert1",
                         "step_1based": k,
                         "timestep": t_next_k,
                         "run_id": self.run_id, "run_meta": self.run_meta},
                        pz,
                    )

        if self.save_eps:
            for k in self.nt_indices:
                cap = zi_caps.get(k)
                if cap is None or "eps" not in cap:
                    if self.strict_capture:
                        raise RuntimeError(
                            f"strict_capture=True: Eps step {k} was not captured. "
                            "Ensure save_nt=True and nt_indices contains this step."
                        )
                    logging.warning(f"Eps step {k} missing; skipping.")
                    continue

                eps_k   = cap["eps"]
                t_curr_k = int(cap["t_curr"])

                for i in range(bs):
                    pe = self._eps_path(k, labels[i], uids[i])
                    if (not self.overwrite) and os.path.exists(pe):
                        continue
                    self._atomic_torch_save(
                        {"eps": eps_k[i].detach().to("cpu", dtype=self.zt_dtype),
                         "uid": uids[i], "label": labels[i],
                         "src_abs": paths[i], "src_rel": rel_paths[i],
                         "which": f"Eps_step{k:03d}", "phase": "invert1",
                         "step_1based": k,
                         "timestep": t_curr_k,
                         "run_id": self.run_id, "run_meta": self.run_meta},
                        pe,
                    )

        nt_paths: List[Optional[str]] = [None] * bs
        if self.save_nt:
            if nt_full is None:
                raise RuntimeError("save_nt=True but NT series was not returned from inversion.")

            required_seq_keys = ("step_1based", "t_curr", "t_next")
            for k in required_seq_keys:
                if len(nt_full[k]) != steps:
                    raise RuntimeError(f"NT {k} length mismatch: expected {steps}, got {len(nt_full[k])}.")

            required_tensor_keys = ("r_norm", "r_tang", "r_total", "cos")
            for k in required_tensor_keys:
                v = nt_full[k]
                if not torch.is_tensor(v):
                    raise RuntimeError(f"NT {k} must be a torch.Tensor, got {type(v)}")
                if v.ndim != 2 or v.shape[0] != steps or v.shape[1] != bs:
                    raise RuntimeError(
                        f"NT {k} shape mismatch: expected [{steps}, {bs}], got {list(v.shape)}"
                    )
                if not torch.isfinite(v).all():
                    raise RuntimeError(f"NT {k} contains NaN/Inf values.")

            step_1based_list = list(nt_full["step_1based"])
            t_curr_list = list(nt_full["t_curr"])
            t_next_list = list(nt_full["t_next"])
            timesteps_desc = list(nt_full["timesteps_desc"])
            capture_order = nt_full.get("capture_order", "ascending_inversion")

            for i in range(bs):
                pn = self._nt_path(labels[i], uids[i])
                nt_paths[i] = pn
                if (not self.overwrite) and os.path.exists(pn):
                    continue
                self._atomic_torch_save(
                    {
                        "uid": uids[i],
                        "label": labels[i],
                        "src_abs": paths[i],
                        "src_rel": rel_paths[i],
                        "run_id": self.run_id,
                        "run_meta": self.run_meta,
                        "steps": int(steps),
                        "loop_type": loop_type,
                        "timesteps_desc": timesteps_desc,
                        "capture_order": capture_order,
                        "step_1based": step_1based_list,
                        "t_curr": t_curr_list,
                        "t_next": t_next_list,
                        "r_norm": nt_full["r_norm"][:, i].contiguous().to(torch.float32).cpu(),
                        "r_tang": nt_full["r_tang"][:, i].contiguous().to(torch.float32).cpu(),
                        "r_total": nt_full["r_total"][:, i].contiguous().to(torch.float32).cpu(),
                        "cos": nt_full["cos"][:, i].contiguous().to(torch.float32).cpu(),
                    },
                    pn,
                )

        results: List[Dict[str, Any]] = []
        for i in range(bs):
            row: Dict[str, Any] = {
                "uid":        uids[i],
                "filename":   paths[i],
                "rel_path":   rel_paths[i],
                "label":      labels[i],
                "zt1_path":   zt1_paths[i],
                "zt2_path":   zt2_paths[i],
                "recon_path": recon_paths[i],
                "nt_path":    nt_paths[i],
                "dist_end":   float(dist_end[i]),
            }

            if self.save_zi:
                for k in self.zi_indices:
                    row[f"zi{k:03d}_path"] = zi_paths_per[i].get(k)

            if self.save_nt:
                for k in self.nt_indices:
                    cap = zi_caps.get(k)
                    if cap is not None and "r_norm" in cap:
                        row[f"r_norm_step{k:03d}"] = float(cap["r_norm"][i])
                        row[f"r_tang_step{k:03d}"] = float(cap["r_tang"][i])
                    else:
                        if self.strict_capture:
                            raise RuntimeError(
                                f"strict_capture=True: NT step {k} r_norm/r_tang missing "
                                f"for uid={uids[i]}. Check nt_indices vs steps."
                            )
                        row[f"r_norm_step{k:03d}"] = None
                        row[f"r_tang_step{k:03d}"] = None

            results.append(row)

        return results

@dataclass
class RunConfig:
    real_dir:    str
    fake_dir:    str
    output_csv:  str

    prompt:      str  = ""
    steps:       int  = 30
    loop_type:   str  = "latent"
    batch_size:  int  = 64
    num_workers: int  = 4

    model_id:    str  = "CompVis/stable-diffusion-v1-4"
    probe_type:  str  = "sd"
    device:      str  = "cuda"
    dtype:       str  = "fp16"
    image_size:  int  = 512

    num_shards:  int  = 1
    shard_id:    int  = 0

    save_zt:     bool = False
    save_zi:     bool = False
    zi_indices:  str  = "6,15,24"
    zt_root:     str  = ""
    run_id:      str  = ""
    save_recon:  bool = False
    overwrite:   bool = False
    zt_dtype:    str  = "fp16"

    save_nt:         bool = False
    nt_root:         str  = ""
    nt_format:       str  = "per_sample_pt"
    nt_indices:      str  = "3,6,9,12,15,18,21,24,27,29"
    save_eps:        bool = False
    strict_capture:  bool = True

    projection_mode: str  = "ref"
    proj_seed:       int  = 42

def parse_indices(s: str) -> List[int]:
    s = (s or "").strip()
    if not s:
        return []
    return sorted({int(p.strip()) for p in s.split(",") if p.strip()})

def resolve_dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16}.get(name, torch.float32)

def auto_run_id(cfg: RunConfig) -> str:
    prompt_tag = ("empty" if not cfg.prompt.strip()
                  else hashlib.sha1(cfg.prompt.encode()).hexdigest()[:8])
    model_slug = cfg.model_id.split("/")[-1]
    model_slug = model_slug[:16].replace(" ", "_")
    zi_tag  = ("__zi"  + "-".join(str(x) for x in parse_indices(cfg.zi_indices))
               if cfg.save_zi else "")
    nt_tag  = ("__nt"  + "-".join(str(x) for x in parse_indices(cfg.nt_indices))
               if cfg.save_nt else "")
    eps_tag = "__eps" if cfg.save_eps else ""
    proj_tag = (f"__proj{cfg.projection_mode}_s{cfg.proj_seed}"
                if cfg.projection_mode != "ref" else "")
    return (f"{model_slug}__steps{cfg.steps}__loop{cfg.loop_type}"
            f"__prompt{prompt_tag}__dtype{cfg.dtype}__img{cfg.image_size}"
            f"{zi_tag}{nt_tag}{eps_tag}{proj_tag}")

def parse_args() -> RunConfig:
    p = argparse.ArgumentParser(
        description="Round-trip diffusion probe with NT decomposition"
    )
    p.add_argument("--real_dir",    required=True)
    p.add_argument("--fake_dir",    required=True)
    p.add_argument("--output_csv",  required=True)
    p.add_argument("--prompt",      default="")
    p.add_argument("--steps",       type=int,   default=30)
    p.add_argument("--loop_type",   default="latent", choices=["pixel", "latent"])
    p.add_argument("--batch_size",  type=int,   default=64)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--model_id",    default="CompVis/stable-diffusion-v1-4")
    p.add_argument("--probe_type",  default="sd", choices=["sd", "pixart"],
                   help="Pipeline class: 'sd' = StableDiffusion (UNet+CLIP), "
                        "'pixart' = PixArtAlpha (DiT+T5)")
    p.add_argument("--device",      default="cuda")
    p.add_argument("--dtype",       default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--image_size",  type=int,   default=512)
    p.add_argument("--num_shards",  type=int,   default=1)
    p.add_argument("--shard_id",    type=int,   default=0)
    p.add_argument("--save_zt",     action="store_true")
    p.add_argument("--save_zi",     action="store_true")
    p.add_argument("--zi_indices",  default="6,15,24")
    p.add_argument("--zt_root",     default="")
    p.add_argument("--run_id",      default="")
    p.add_argument("--save_recon",  action="store_true")
    p.add_argument("--overwrite",   action="store_true")
    p.add_argument("--zt_dtype",    default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--save_nt",     action="store_true",
                   help="Compute NT decomposition; writes per-sample NT .pt files and CSV NT stats.")
    p.add_argument("--nt_root",     default="",
                   help="Root directory for NT outputs (defaults to --zt_root).")
    p.add_argument("--nt_format",   default="per_sample_pt",
                   choices=["per_sample_pt"],
                   help="NT output format.")
    p.add_argument("--nt_indices",  default="3,6,9,12,15,18,21,24,27,29",
                   help="1-based step indices for NT decomposition.")
    p.add_argument("--save_eps",    action="store_true",
                   help="Save raw eps tensors to disk. Requires --save_nt. "
                        "~32 KB per image per step (fp16).")
    p.add_argument("--strict_capture",    dest="strict_capture",
                   action="store_true",  default=True,
                   help="Raise on missing NT/Zi capture steps (default: True).")
    p.add_argument("--no-strict_capture", dest="strict_capture",
                   action="store_false",
                   help="Allow missing NT/Zi steps; write None to CSV instead of raising.")
    p.add_argument("--projection_mode", default="ref", choices=["ref", "random"],
                   help="NT decomposition reference direction. 'ref'=eps_hat (paper "
                        "default). 'random'=random unit vector per (image, step). "
                        "Used for the reviewer Q4 ablation.")
    p.add_argument("--proj_seed", type=int, default=42,
                   help="Seed for random direction sampling (only used when "
                        "--projection_mode random).")

    args = p.parse_args()
    return RunConfig(
        real_dir=args.real_dir, fake_dir=args.fake_dir, output_csv=args.output_csv,
        prompt=args.prompt, steps=args.steps, loop_type=args.loop_type,
        batch_size=args.batch_size, num_workers=args.num_workers,
        model_id=args.model_id, probe_type=args.probe_type,
        device=args.device, dtype=args.dtype,
        image_size=args.image_size, num_shards=args.num_shards, shard_id=args.shard_id,
        save_zt=args.save_zt, save_zi=args.save_zi, zi_indices=args.zi_indices,
        zt_root=args.zt_root, run_id=args.run_id, save_recon=args.save_recon,
        overwrite=args.overwrite, zt_dtype=args.zt_dtype,
        save_nt=args.save_nt, nt_root=args.nt_root, nt_format=args.nt_format,
        nt_indices=args.nt_indices,
        save_eps=args.save_eps, strict_capture=args.strict_capture,
        projection_mode=args.projection_mode, proj_seed=args.proj_seed,
    )

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    cfg = parse_args()

    zi_list = parse_indices(cfg.zi_indices)
    nt_list = parse_indices(cfg.nt_indices)

    if not os.path.isdir(cfg.real_dir):
        raise ValueError(f"real_dir does not exist: {cfg.real_dir}")
    if not os.path.isdir(cfg.fake_dir):
        raise ValueError(f"fake_dir does not exist: {cfg.fake_dir}")

    if cfg.save_eps and not cfg.save_nt:
        raise ValueError("--save_eps requires --save_nt (eps is only captured during NT computation).")

    if (cfg.save_zt or cfg.save_zi or cfg.save_eps) and not cfg.zt_root.strip():
        raise ValueError("--save_zt / --save_zi / --save_eps require --zt_root")
    if cfg.save_nt and not (cfg.nt_root.strip() or cfg.zt_root.strip()):
        raise ValueError("--save_nt requires --nt_root or --zt_root (NT files need a cache root).")

    nt_root_eff = cfg.nt_root.strip() or cfg.zt_root.strip()

    if cfg.save_zi:
        bad = [x for x in zi_list if not (1 <= x <= cfg.steps)]
        if bad:
            raise ValueError(f"--zi_indices out of range [1,{cfg.steps}]: {bad}")

    if cfg.save_nt and nt_list:
        bad = [x for x in nt_list if not (1 <= x <= cfg.steps)]
        if bad:
            raise ValueError(f"--nt_indices out of range [1,{cfg.steps}]: {bad}")
        logging.info(f"NT decomposition at steps: {nt_list}")
        if cfg.save_eps:
            per_100 = len(nt_list) * 100 * 4 * 64 * 64 * 2 / 1e6
            logging.warning(f"save_eps=True: ~{per_100:.0f} MB per 100 images.")

    if cfg.run_id.strip() == "":
        cfg.run_id = auto_run_id(cfg)

    logging.info(
        "Run config: steps=%d loop_type=%s zi_indices=%s save_nt=%s overwrite=%s",
        cfg.steps, cfg.loop_type, zi_list, cfg.save_nt, cfg.overwrite,
    )

    out_dir = os.path.dirname(os.path.abspath(cfg.output_csv))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(cfg.output_csv)[0]
    config_dict = asdict(cfg)
    config_dict.update({
        "parsed_zi_indices": zi_list,
        "parsed_nt_indices": nt_list,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    })
    try:
        import diffusers
        config_dict["diffusers_version"] = diffusers.__version__
    except Exception:
        config_dict["diffusers_version"] = "unknown"
    with open(stem + "_config.json", "w") as f:
        json.dump(config_dict, f, indent=2)

    dtype    = resolve_dtype(cfg.dtype)
    zt_dtype = resolve_dtype(cfg.zt_dtype)

    dataset = ImageDataset(cfg.real_dir, cfg.fake_dir, cfg.image_size,
                           cfg.num_shards, cfg.shard_id)
    if len(dataset) == 0:
        logging.warning(f"[Shard {cfg.shard_id}/{cfg.num_shards}] No samples.")
        pd.DataFrame(columns=["uid", "filename", "rel_path", "label",
                              "zt1_path", "zt2_path", "recon_path", "nt_path", "dist_end"]).to_csv(
            cfg.output_csv, index=False)
        return

    loader_kw: Dict[str, Any] = dict(
        dataset=dataset, batch_size=cfg.batch_size,
        shuffle=False, num_workers=cfg.num_workers,
        pin_memory=cfg.device.startswith("cuda"),
        persistent_workers=cfg.num_workers > 0,
    )
    if cfg.num_workers > 0:
        loader_kw["prefetch_factor"] = 2
    loader = DataLoader(**loader_kw)

    executor = RoundTripBatchExecutor(cfg.model_id, cfg.device, dtype,
                                      probe_type=cfg.probe_type)
    executor.projection_mode = cfg.projection_mode
    executor.proj_seed       = cfg.proj_seed + cfg.shard_id
    executor.configure_cache(
        save_zt=cfg.save_zt, save_zi=cfg.save_zi, zi_indices=zi_list,
        zt_root=cfg.zt_root if (cfg.save_zt or cfg.save_zi or cfg.save_eps) else None,
        nt_root=nt_root_eff if cfg.save_nt else None,
        run_id=cfg.run_id, save_recon=cfg.save_recon,
        overwrite=cfg.overwrite, zt_dtype=zt_dtype,
        run_meta={"model_id": cfg.model_id, "prompt": cfg.prompt,
                  "steps": cfg.steps, "loop_type": cfg.loop_type,
                  "dtype": cfg.dtype, "image_size": cfg.image_size,
                  "save_zi": cfg.save_zi, "zi_indices": zi_list,
                  "num_shards": cfg.num_shards, "shard_id": cfg.shard_id,
                  "save_nt": cfg.save_nt, "nt_indices": nt_list,
                  "nt_format": cfg.nt_format,
                  "save_eps": cfg.save_eps},
        save_nt=cfg.save_nt, nt_indices=nt_list,
        nt_format=cfg.nt_format, save_eps=cfg.save_eps,
        strict_capture=cfg.strict_capture,
    )

    csv_path  = cfg.output_csv
    part_path = csv_path + ".partial"
    csv_file: Any = None
    csv_writer: Any = None
    header_written = False
    pending_rows: List[Dict[str, Any]] = []

    def flush_pending():
        nonlocal csv_file, csv_writer, header_written
        if not pending_rows:
            return
        if csv_file is None:
            csv_file = open(part_path, "w", newline="", encoding="utf-8")
        if not header_written:
            csv_writer = csv.DictWriter(csv_file, fieldnames=list(pending_rows[0].keys()))
            csv_writer.writeheader()
            header_written = True
        csv_writer.writerows(pending_rows)
        csv_file.flush()
        pending_rows.clear()

    t0   = time.time()
    seen = 0
    logging.info(f"[Shard {cfg.shard_id}/{cfg.num_shards}] samples: {len(dataset)}")

    pbar = tqdm(loader, desc=f"Shard{cfg.shard_id}", mininterval=5)
    try:
        for batch in pbar:
            rows = executor.process_batch(batch, cfg.prompt, cfg.steps, cfg.loop_type)
            if rows:
                pending_rows.extend(rows)
                seen += len(rows)
            dt = max(time.time() - t0, 1e-6)
            pbar.set_postfix({"written": seen, "img/s": f"{seen/dt:.1f}"})
            if len(pending_rows) >= CSV_FLUSH_ROWS:
                flush_pending()
    finally:
        flush_pending()
        if csv_file is not None:
            csv_file.close()

    if os.path.exists(part_path):
        os.replace(part_path, csv_path)
        logging.info(f"CSV saved: {csv_path}  rows={seen}")
    else:
        empty_cols = ["uid", "filename", "rel_path", "label",
                      "zt1_path", "zt2_path", "recon_path", "nt_path", "dist_end"]
        for k in zi_list:
            empty_cols.append(f"zi{k:03d}_path")
        for k in nt_list:
            empty_cols.append(f"r_norm_step{k:03d}")
            empty_cols.append(f"r_tang_step{k:03d}")
        pd.DataFrame(columns=empty_cols).to_csv(csv_path, index=False)
        logging.info(f"CSV saved (empty — all resumed): {csv_path}")

    logging.info("Resume skipped samples: %d", executor.resume_skipped_samples)

if __name__ == "__main__":
    main()
