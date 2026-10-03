"""Embedding stage for decontamination (feat-012; Env A: torch).

Backends:
- sscd (default): Meta's SSCD copy-detection descriptor (sscd_disc_mixup, ResNet50, 512-d, MIT-licensed code),
  trained to match edited copies (crops, overlays, re-encodes) while separating merely similar images.
  Input: whole image resized to 320x320 (no crop). Weights pinned by sha256.
- dinov2: global DINOv2 CLS embedding. Measured NOT discriminative for copy detection on same-family medical
  scans (hard negatives up to 0.961 cosine vs. benchmark-style copies down to 0.755), kept only for comparison.
Embeddings are L2-normalized float16 rows aligned with the hash rows (<set>_emb.npy next to <set>.npz).

Status: on synthetic same-family scans (fine random texture is the only difference) SSCD does not separate
copies (min 0.747) from hard negatives (max 0.910) either, while the long DCT hash does. COS_T therefore stays
None (stage disabled) until it is calibrated on REAL known duplicates during the Tier-1 build (e.g. HAM10000
images inside ISIC 2019, Kvasir-SEG inside HyperKvasir, CVC-ClinicDB inside PolypGen), with real same-dataset
hard negatives. Decisions rely on the hash stage until then.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

SSCD_PATH = Path("/home/prachh/work/mmbu/cache/models/sscd_disc_mixup.torchscript.pt")
SSCD_SHA256 = "9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56"
DINOV2 = "facebook/dinov2-large"
COS_T: float | None = None          # uncalibrated: the embedding stage is disabled
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Embedder:
    def __init__(self, backend: str = "sscd", device: str | None = None, batch: int = 64):
        import torch
        self.torch, self.backend, self.batch = torch, backend, batch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if backend == "sscd":
            digest = hashlib.sha256(SSCD_PATH.read_bytes()).hexdigest()
            if digest != SSCD_SHA256:
                raise RuntimeError(f"SSCD weights checksum mismatch: {digest}")
            self.model = torch.jit.load(str(SSCD_PATH), map_location=self.device).eval()
            self.dtype, self.size = torch.float32, 320
        elif backend == "dinov2":
            from transformers import AutoModel

            from data_engine.guard import assert_allowed_hf_repo
            assert_allowed_hf_repo(DINOV2, purpose="eval")
            self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            self.model = AutoModel.from_pretrained(DINOV2, dtype=self.dtype).to(self.device).eval()
            self.size = 224
        else:
            raise ValueError(f"unknown backend {backend!r}")
        self.mean = torch.tensor(MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(STD).view(1, 3, 1, 1)

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        torch = self.torch
        out = []
        for i in range(0, len(images), self.batch):
            x = np.stack([np.asarray(im.convert("RGB").resize((self.size, self.size), Image.BICUBIC), dtype=np.float32) / 255
                          for im in images[i:i + self.batch]])
            t = ((torch.from_numpy(x).permute(0, 3, 1, 2) - self.mean) / self.std).to(self.device, self.dtype)
            with torch.no_grad():
                e = self.model(t) if self.backend == "sscd" else self.model(pixel_values=t).pooler_output
            out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
        dim = 512 if self.backend == "sscd" else 1024
        return np.concatenate(out).astype(np.float16) if out else np.zeros((0, dim), np.float16)


def max_similarity(query: np.ndarray, refs: np.ndarray, block: int = 8192) -> np.ndarray:
    """Max cosine similarity of each query row against all reference rows (both L2-normalized)."""
    q = query.astype(np.float32)
    best = np.full(len(q), -1.0, dtype=np.float32)
    for s in range(0, len(refs), block):
        best = np.maximum(best, (q @ refs[s:s + block].astype(np.float32).T).max(axis=1, initial=-1.0))
    return best


def embed_hits_fn(embedder: Embedder, ref_emb: np.ndarray, load: Callable[[str], Image.Image] = Image.open,
                  threshold: float | None = COS_T) -> Callable[[list[dict]], set[int]]:
    """Hook for Deduper(embed_hits=...). Requires a threshold calibrated on real known duplicates."""
    if threshold is None:
        raise ValueError("embedding stage is uncalibrated (COS_T=None); calibrate on real known duplicates first")
    def fn(records: list[dict]) -> set[int]:
        if not records or len(ref_emb) == 0:
            return set()
        sims = max_similarity(embedder([load(r["image"]) for r in records]), ref_emb)
        return {i for i, s in enumerate(sims) if s >= threshold}
    return fn
