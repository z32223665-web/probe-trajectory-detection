import math
from typing import Optional, Sequence, Tuple, Union, List

import torch
import torch.nn as nn
import torch.nn.functional as F

def _pick_gn_groups(c: int, prefer: int = 32) -> int:
    """Pick a GN group number that divides c."""
    g = min(prefer, c)
    while g > 1 and (c % g) != 0:
        g -= 1
    return g

class DropPath(nn.Module):
    """Stochastic Depth (per-sample)."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or (not self.training):
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep + torch.rand(shape, device=x.device, dtype=x.dtype)
        mask = torch.floor(rand)
        return x.div(keep) * mask

class LayerNorm2d(nn.Module):
    """LayerNorm over channel dim for NCHW (channels-first)."""
    def __init__(self, num_channels: int, eps: float = 1e-6, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_channels))
            self.bias = nn.Parameter(torch.zeros(num_channels))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        if self.affine:
            x = x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
        return x

def make_norm2d(num_channels: int, use_groupnorm: bool, num_groups: int) -> nn.Module:
    if use_groupnorm:
        g = _pick_gn_groups(num_channels, prefer=num_groups)
        return nn.GroupNorm(g, num_channels, affine=True)
    else:
        return LayerNorm2d(num_channels)

class InputSplitNorm(nn.Module):
    """
    Split channels into:
      - fine: first fine_ch channels (usually Zt1/Zt2 diffs)
      - drift: remaining channels (Zi diffs)
    Normalize separately to avoid scale dominance.

    Also includes learnable re-scales:
      scale_fine, scale_drift
    """
    def __init__(
        self,
        in_ch: int,
        fine_ch: int = 8,
        use_groupnorm: bool = True,
        num_groups: int = 8,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert in_ch >= fine_ch, f"in_ch={in_ch} must >= fine_ch={fine_ch}"
        self.in_ch = in_ch
        self.fine_ch = fine_ch
        self.drift_ch = in_ch - fine_ch

        self.norm_fine = make_norm2d(fine_ch, use_groupnorm=True, num_groups=_pick_gn_groups(fine_ch, prefer=min(num_groups, fine_ch)))
        if self.drift_ch > 0:
            self.norm_drift = make_norm2d(self.drift_ch, use_groupnorm=use_groupnorm, num_groups=num_groups)
        else:
            self.norm_drift = None

        self.scale_fine = nn.Parameter(torch.ones(1))
        self.scale_drift = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x[:, :self.fine_ch]
        xf = self.norm_fine(xf) * self.scale_fine

        if self.drift_ch > 0:
            xd = x[:, self.fine_ch:]
            xd = self.norm_drift(xd) * self.scale_drift
            return torch.cat([xf, xd], dim=1)
        return xf

class ConvNeXtBlock(nn.Module):
    """
    DWConv -> Norm -> 1x1 expand -> GELU -> 1x1 project
    with optional LayerScale + DropPath
    """
    def __init__(
        self,
        dim: int,
        mlp_ratio: int = 4,
        kernel_size: int = 7,
        drop_path: float = 0.0,
        layer_scale_init: float = 1e-6,
        use_groupnorm: bool = True,
        num_groups: int = 32,
    ):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = make_norm2d(dim, use_groupnorm=use_groupnorm, num_groups=num_groups)

        hidden = int(dim * mlp_ratio)
        self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1)

        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim)) if layer_scale_init > 0 else None
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dwconv(x)
        y = self.norm(y)
        y = self.pw1(y)
        y = self.act(y)
        y = self.pw2(y)
        if self.gamma is not None:
            y = y * self.gamma.view(1, -1, 1, 1)
        return x + self.drop_path(y)

class ZtZiDualStemConvNeXt(nn.Module):
    """
    A memory-safe feature extractor / binary classifier for (Zt1,Zt2,Zi) tensors.

    Key points:
    - InputSplitNorm: normalize fine/drift separately
    - Dual stem: separate early convs for fine/drift
    - Stage downsampling (default): 64 -> 32 -> 16 -> 8 (much lower activation memory)
    - ConvNeXt blocks with GN/LN
    - forward_features() returns embedding for GMM

    Compatibility:
    accepts: use_groupnorm, num_groups, use_gate, weights
    """

    def __init__(
        self,
        in_ch: int,
        out_dim: int = 1,
        fine_ch: int = 8,

        width: int = 96,
        depth: int = 8,

        stage_depths: Optional[Sequence[int]] = None,
        width_mults: Sequence[int] = (1, 2, 4, 4),
        stage_downsample: Sequence[bool] = (True, True, True),

        use_groupnorm: bool = True,
        num_groups: int = 32,
        use_gate: bool = False,
        weights: Optional[Union[Sequence[float], torch.Tensor]] = None,

        mlp_ratio: int = 4,
        kernel_size: int = 7,
        drop_path: float = 0.1,
        layer_scale_init: float = 1e-6,
        dropout: float = 0.1,

        checkpoint_blocks: bool = False,
        channels_last: bool = False,

        width_fine: Optional[int] = None,
        width_drift: Optional[int] = None,
    ):
        super().__init__()
        assert in_ch >= fine_ch, f"in_ch={in_ch} must >= fine_ch={fine_ch}"
        self.in_ch = in_ch
        self.fine_ch = fine_ch
        self.drift_ch = in_ch - fine_ch

        self.use_groupnorm = bool(use_groupnorm)
        self.num_groups = int(num_groups)
        self.use_gate = bool(use_gate)
        self.checkpoint_blocks = bool(checkpoint_blocks)
        self.channels_last = bool(channels_last)

        if stage_depths is None:
            base = depth // 4
            rem = depth % 4
            stage_depths = [max(1, base + (1 if i < rem else 0)) for i in range(4)]
        else:
            stage_depths = list(stage_depths)
            assert len(stage_depths) == 4, "stage_depths must have length 4"

        self.stage_depths = tuple(int(x) for x in stage_depths)

        widths = [int(width * m) for m in width_mults]
        widths = [min(w, 512) for w in widths]
        self.stage_widths = tuple(widths)

        self.branch_weight_fine = 1.0
        self.branch_weight_drift = 1.0
        if weights is not None:
            if isinstance(weights, torch.Tensor):
                w = weights.detach().cpu().flatten().tolist()
            else:
                w = list(weights)
            if len(w) >= 2:
                self.branch_weight_fine = float(w[0])
                self.branch_weight_drift = float(w[1])

        self.in_norm = InputSplitNorm(
            in_ch=in_ch,
            fine_ch=fine_ch,
            use_groupnorm=self.use_groupnorm,
            num_groups=min(8, self.num_groups),
        )

        wf = width_fine if width_fine is not None else max(32, widths[0] // 2)
        wd = width_drift if width_drift is not None else max(32, widths[0] // 2)

        self.stem_fine = nn.Sequential(
            nn.Conv2d(fine_ch, wf, kernel_size=7, stride=1, padding=3, bias=False),
            make_norm2d(wf, use_groupnorm=self.use_groupnorm, num_groups=min(16, self.num_groups)),
            nn.GELU(),
        )
        if self.drift_ch > 0:
            self.stem_drift = nn.Sequential(
                nn.Conv2d(self.drift_ch, wd, kernel_size=7, stride=1, padding=3, bias=False),
                make_norm2d(wd, use_groupnorm=self.use_groupnorm, num_groups=min(16, self.num_groups)),
                nn.GELU(),
            )
        else:
            self.stem_drift = None

        if self.use_gate:
            self.gate_fine = nn.Parameter(torch.ones(1))
            self.gate_drift = nn.Parameter(torch.ones(1))
        else:
            self.register_parameter("gate_fine", None)
            self.register_parameter("gate_drift", None)

        fuse_in = wf + (wd if self.drift_ch > 0 else 0)
        self.fuse = nn.Sequential(
            nn.Conv2d(fuse_in, widths[0], kernel_size=1, bias=False),
            make_norm2d(widths[0], use_groupnorm=self.use_groupnorm, num_groups=self.num_groups),
            nn.GELU(),
        )

        total_blocks = sum(self.stage_depths)
        dpr = [drop_path * i / max(total_blocks - 1, 1) for i in range(total_blocks)]

        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()

        cur = 0
        in_dim = widths[0]
        for si in range(4):
            dim = widths[si]
            blocks = []
            for bi in range(self.stage_depths[si]):
                blocks.append(
                    ConvNeXtBlock(
                        dim=dim,
                        mlp_ratio=mlp_ratio,
                        kernel_size=kernel_size,
                        drop_path=dpr[cur + bi],
                        layer_scale_init=layer_scale_init,
                        use_groupnorm=self.use_groupnorm,
                        num_groups=self.num_groups,
                    )
                )
            cur += self.stage_depths[si]
            self.stages.append(nn.Sequential(*blocks))

            if si < 3:
                do_down = bool(stage_downsample[si]) if si < len(stage_downsample) else True
                if do_down:
                    self.downs.append(
                        nn.Sequential(
                            make_norm2d(widths[si], use_groupnorm=self.use_groupnorm, num_groups=self.num_groups),
                            nn.Conv2d(widths[si], widths[si + 1], kernel_size=2, stride=2, padding=0, bias=False),
                        )
                    )
                else:
                    self.downs.append(
                        nn.Sequential(
                            make_norm2d(widths[si], use_groupnorm=self.use_groupnorm, num_groups=self.num_groups),
                            nn.Conv2d(widths[si], widths[si + 1], kernel_size=1, stride=1, padding=0, bias=False),
                        )
                    )

        self.head_norm = make_norm2d(widths[-1], use_groupnorm=self.use_groupnorm, num_groups=self.num_groups)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(widths[-1], out_dim)
        self.num_feats = widths[-1]

    def _maybe_checkpoint(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if (not self.checkpoint_blocks) or (not self.training):
            return module(x)
        from torch.utils.checkpoint import checkpoint
        return checkpoint(module, x, use_reentrant=False)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)

        x = self.in_norm(x)

        xf = x[:, :self.fine_ch]
        xf = self.stem_fine(xf) * self.branch_weight_fine
        if self.use_gate:
            xf = xf * self.gate_fine

        if self.drift_ch > 0:
            xd = x[:, self.fine_ch:]
            xd = self.stem_drift(xd) * self.branch_weight_drift
            if self.use_gate:
                xd = xd * self.gate_drift
            x = torch.cat([xf, xd], dim=1)
        else:
            x = xf

        x = self.fuse(x)

        for si in range(4):
            x = self._maybe_checkpoint(self.stages[si], x)
            if si < 3:
                x = self.downs[si](x)

        x = self.head_norm(x)
        x = x.mean(dim=(2, 3))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        feats = self.dropout(feats)
        logits = self.fc(feats).squeeze(1)
        return logits
