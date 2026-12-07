from __future__ import annotations
from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F


def _clean_state_dict(state):
    if isinstance(state, dict):
        for k in ("teacher", "student", "model", "state_dict"):
            if k in state and isinstance(state[k], dict):
                state = state[k]
                break
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported DINO checkpoint type: {type(state)}")
    cleaned = {}
    for k, v in state.items():
        nk = k
        for prefix in ("module.", "backbone.", "teacher.backbone."):
            if nk.startswith(prefix):
                nk = nk[len(prefix):]
        cleaned[nk] = v
    return cleaned


class LocalDINOv2Backbone(nn.Module):
    """Offline DINOv2 ViT-S/14 loader matching the project's original torch.hub model."""

    def __init__(self, repo: str | Path, weights: str | Path, last_n_layers: int = 4):
        super().__init__()
        repo = Path(repo).resolve()
        weights = Path(weights).resolve()
        if not repo.is_dir():
            raise FileNotFoundError(f"DINOv2 source tree not found: {repo}")
        if not weights.is_file():
            raise FileNotFoundError(f"DINOv2 pretrained weight not found: {weights}")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        from dinov2.models import vision_transformer as vits

        # These arguments are the defaults used by dinov2_vits14 in the bundled DINOv2 hub code.
        model = vits.vit_small(
            patch_size=14,
            img_size=518,
            init_values=1.0,
            ffn_layer="mlp",
            block_chunks=0,
            num_register_tokens=0,
            interpolate_antialias=False,
            interpolate_offset=0.1,
        )
        try:
            ckpt = torch.load(str(weights), map_location="cpu", weights_only=True)
        except TypeError:
            ckpt = torch.load(str(weights), map_location="cpu")
        state = _clean_state_dict(ckpt)
        incompatible = model.load_state_dict(state, strict=False)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        if len(missing) > 8:
            raise RuntimeError(
                f"Backbone/weight mismatch: {len(missing)} missing keys; first={missing[:8]}"
            )
        if unexpected:
            print(f"[runtime] DINOv2 unexpected keys ignored: {unexpected[:8]}", flush=True)
        if missing:
            print(f"[runtime] DINOv2 missing keys: {missing[:8]}", flush=True)

        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.last_n_layers = int(last_n_layers)
        self.embed_dim = int(model.embed_dim)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor):
        outs = self.model.get_intermediate_layers(
            x,
            n=self.last_n_layers,
            reshape=True,
            return_class_token=False,
            norm=True,
        )
        return list(outs) if isinstance(outs, (list, tuple)) else [outs]


class FixedFeatureProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, n_layers: int, seed: int = 3407):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim) if int(out_dim) > 0 else int(in_dim)
        self.n_layers = int(n_layers)
        weights = torch.arange(1, self.n_layers + 1, dtype=torch.float32)
        weights = weights / weights.sum()
        self.register_buffer("layer_weights", weights)
        if self.out_dim == self.in_dim:
            proj = torch.eye(self.in_dim)
        else:
            g = torch.Generator().manual_seed(int(seed))
            a = torch.randn(self.in_dim, self.out_dim, generator=g)
            q, _ = torch.linalg.qr(a, mode="reduced")
            proj = q.T.contiguous()
        self.register_buffer("proj", proj)

    def forward(self, feats):
        if len(feats) != self.n_layers:
            raise ValueError(f"Expected {self.n_layers} features, got {len(feats)}")
        fused = 0.0
        for w, f in zip(self.layer_weights, feats):
            fused = fused + w * F.normalize(f.float(), dim=1)
        z = torch.einsum("bchw,dc->bhwd", fused, self.proj.float())
        return F.normalize(z, dim=-1)
