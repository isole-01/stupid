import os
import gc
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import torch
import librosa
import mauve
from processors import Processor
from embedding_models import MERT330M
from tqdm import tqdm

# ====== HARD-CODED PATHS ======
HARD_CODED_REF_DIR = Path("generated_audio")  # change if you want a different fixed folder
AUDIO_DURATION = 15 
# Embeddings will be saved under a sibling folder named "<ref>_embedding/ref_embs.pt"
EMB_DIR = HARD_CODED_REF_DIR.with_name(HARD_CODED_REF_DIR.name + "_embedding")
EMB_PATH = EMB_DIR / "ref_embs.pt"


def _downmix_resample_to_mono(x, sr, target_sr):
    """
    Keep it simple: (a) downmix to mono if needed, (b) resample if needed.
    """
    x = np.asarray(x)
    if x.ndim != 1:
        # assume channel axis is the smaller dimension
        if x.shape[0] <= x.shape[-1]:  # [C, T]
            x = x.mean(axis=0)
        else:                           # [T, C]
            x = x.mean(axis=-1)
    if sr != target_sr:
        x = librosa.resample(x.astype(np.float32, copy=False), orig_sr=sr, target_sr=target_sr)
    return x.astype(np.float32, copy=False)


def _featurize_dir_with_model(
    model: "MERT330M",
    input_dir: str | Path,
    batch_size: int = 8,
    layer: int = 24,
    aggregation: str = "max",
    audio_duration: float = AUDIO_DURATION,
) -> torch.Tensor:
    """
    Build embeddings for the reference set by chunking each audio file into
    non-overlapping AUDIO_DURATION-second segments. The final short segment
    is zero-padded to full length so batches are uniform.
    """
    input_dir = Path(input_dir)
    audio_paths = [
        p for p in input_dir.rglob("*")
        if p.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg"}
    ]

    seg_len = int(round(audio_duration * model.sr))
    assert seg_len > 0, "AUDIO_DURATION must be > 0"
    
    MIN_CHUNK_DURATION_SEC = 5.0
    min_seg_len = int(round(MIN_CHUNK_DURATION_SEC * model.sr))
    outs: list[torch.Tensor] = []
    batch: list[np.ndarray] = []
    print("Using: ",model.device)
    for p in tqdm(audio_paths):
        # Load resampled to the model's SR
        x, _sr = librosa.load(p.as_posix(), sr=model.sr)
        if x.ndim != 1:
            x = x.mean(axis=0)

        # Create non-overlapping segments
        n = len(x)
        if n == 0:
            continue

        for start in range(0, n, seg_len):
            end = min(start + seg_len, n)
            chunk = x[start:end]


            if len(chunk) < min_seg_len:
                # Skip this chunk as it's too short (less than 5 seconds)
                continue

            # Pad last chunk if short so tensors are consistent in the batch
            if len(chunk) < seg_len:
                pad = seg_len - len(chunk)
                chunk = np.pad(chunk, (0, pad), mode="constant")

            # (Optional) cap ridiculous lengths; not really needed now
            # chunk = chunk[:seg_len]

            batch.append(chunk.astype(np.float32, copy=False))

            if len(batch) == batch_size:
                emb = model.get_embedding(batch, layer, aggregation)  # [B, D] on device
                outs.append(emb.detach().cpu())
                batch.clear()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if batch:
        emb = model.get_embedding(batch, layer, aggregation)
        outs.append(emb.detach().cpu())

    return torch.cat(outs, dim=0) if outs else torch.empty(0, dtype=torch.float32)




# ----------------- script entrypoint -----------------
def _build_and_save_ref_embeddings(
    ref_dir: Path = HARD_CODED_REF_DIR,
    emb_path: Path = EMB_PATH,
    batch_size: int = 8,
    layer: int = 24,
    aggregation: str = "max",
    device: Optional[torch.device] = None,
) -> None:
    """
    One-time builder: loads audio from ref_dir, computes embeddings with MERT330M,
    and saves to emb_path (creating the folder if needed).
    """
    ref_dir = Path(ref_dir)
    if not ref_dir.exists():
        raise FileNotFoundError(f"Reference directory '{ref_dir}' does not exist.")
    device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    print(f"[MAD] Using reference dir: {ref_dir.resolve()}")
    print(f"[MAD] Target embedding file: {emb_path.resolve()}")
    model = MERT330M(device)

    embs = _featurize_dir_with_model(
        model=model,
        input_dir=ref_dir,
        batch_size=batch_size,
        layer=layer,
        aggregation=aggregation,
    )

    EMB_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(embs, emb_path)
    print(f"[MAD] Saved {embs.shape} embeddings to {emb_path.resolve()}")



class MADProcessor(Processor):
    """
    Leave-one-out MAUVE rewarder against a fixed reference dataset on disk.

    CHANGE: Reference directory & embedding location are now hard-coded:
      - REF DIR:  HARD_CODED_REF_DIR (e.g., "Chopin/")
      - EMB FILE: EMB_PATH           (e.g., "Chopin_embedding/ref_embs.pt")

    Runtime behavior:
      - On init, this class LOADS precomputed embeddings from EMB_PATH.
      - It will NOT recompute them. If the file is missing, it raises FileNotFoundError
        with instructions to run this module as a script to create them.
    """

    def __init__(
        self,
        batch_size: int = 8,
        model_name: str = "mert_330m",
        layer: int = 24,
        aggregation: str = "max",
        device: Optional[torch.device] = None,
        eps: float = 1e-12,                   # clamp to avoid log(0)
    ):
        self.batch_size = batch_size
        self.model_name = model_name
        self.layer = layer
        self.aggregation = aggregation
        self.eps = float(eps)

        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        if model_name != "mert_330m":
            raise ValueError("Only 'mert_330m' is supported in this simple processor.")
        self.model = MERT330M(self.device)

        # ---- always load precomputed reference embeddings from the hard-coded path ----
        if not EMB_PATH.exists():
            raise FileNotFoundError(
                f"Reference embeddings not found at '{EMB_PATH}'.\n"
                f"Please run this file as a script to generate them:\n\n"
                f"    python {Path(__file__).name}\n\n"
                f"Make sure your reference audio folder exists at '{HARD_CODED_REF_DIR}'."
            )
        self.ref_embs = torch.load(EMB_PATH, map_location="cpu")


    
    def _embed_audios(self, audios: List[np.ndarray]) -> torch.Tensor:
        """
        Batch through MERT.get_embedding. Returns CPU tensor [N, D].
        """
        outs = []
        batch = []
        for x in audios:
            batch.append(x)
            if len(batch) == self.batch_size:
                emb = self.model.get_embedding(batch, self.layer, self.aggregation)  # [B, D] on device
                outs.append(emb.detach().cpu())
                batch = []
        if batch:
            emb = self.model.get_embedding(batch, self.layer, self.aggregation)
            outs.append(emb.detach().cpu())

        if outs:
            return torch.cat(outs, dim=0)
        else:
            return torch.empty(0, dtype=torch.float32)

    def _embed_records(self, records: List[Dict[str, Any]]) -> tuple[torch.Tensor, List[int]]:
        """
        Pull audio from records (either r['audio'] with r['sample_rate'] OR r['path']), preproc, and embed.
        Returns (embeddings [M, D], valid_indices) so we can map back to records.
        """
        audios = []
        valid_idx = []
        for i, r in enumerate(records):
            audio = r.get("audio", None)
            sr = r.get("sample_rate", None)

            if audio is None and r.get("path"):
                p = Path(r["path"])
                if p.exists():
                    audio, sr = librosa.load(p.as_posix(), sr=None)  # load native SR
                else:
                    continue

            if audio is None or sr is None:
                continue

            x = _downmix_resample_to_mono(audio, sr, self.model.sr)
            audios.append(x)
            valid_idx.append(i)

        embs = self._embed_audios(audios)
        return embs, valid_idx

    # ---------- divergence / reward ----------

    def _divergence(self, p_features: torch.Tensor) -> float:
        """
        Compute D = -log(MAUVE) with clamping.
        """
        if p_features.numel() == 0 or self.ref_embs.numel() == 0:
            return float("nan")
        out = mauve.compute_mauve(p_features=p_features, q_features=self.ref_embs)
        m = float(out.mauve)
        m = max(m, self.eps)
        return float(-np.log(m))

    # ---------- public API ----------

    @torch.no_grad()
    def __call__(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Adds per-record (group-aware):
        - r['mad_reward']               (raw, >= 0, within-group LOO gain)
        - r['mad_impact']               (signed delta within group)
        - r['mad_baseline_divergence']  (group baseline; same within a group)
        - r['normalized_rewards']['MAD'](positives normalized to 1 per group)
        """
        def _prompt_key(r):
            p = r.get("prompt", None)
            if p is None:
                return None
            if isinstance(p, torch.Tensor):
                return ("tensor", p.dtype, tuple(p.size()), p.cpu().numpy().tobytes())
            elif isinstance(p, (list, tuple)):
                return ("list", bytes(memoryview(np.asarray(p, dtype=np.int64))))
            elif isinstance(p, np.ndarray):
                return ("nd", p.dtype.str, p.shape, p.tobytes())
            else:
                # last resort: string repr (still stable across repeats)
                return ("other", str(p))

        for r in records:
            r.setdefault("normalized_rewards", {})

        # 1) embed all (since all valid)
        eval_embs, _ = self._embed_records(records)

        # 2) build groups over ALL records (since all are valid)
        groups = {}
        for rec_idx, r in enumerate(records):
            k = _prompt_key(r)
            groups.setdefault(k, []).append(rec_idx)

        # 3) process each group
        for gkey, rec_indices in groups.items():
            if len(rec_indices) < 2:
                for i in rec_indices:
                    records[i]["mad_reward"] = 0.0
                    records[i]["mad_impact"] = 0.0
                    records[i]["mad_baseline_divergence"] = float("nan")
                    records[i]["normalized_rewards"]["MAD"] = 0.0
                continue

            # embeddings line up 1:1 with records
            group_embs = eval_embs[rec_indices]

            D_all = self._divergence(group_embs)
            for i in rec_indices:
                records[i]["mad_baseline_divergence"] = D_all

            G = group_embs.shape[0]
            impacts = []
            for j in range(G):
                mask = torch.ones(G, dtype=torch.bool); mask[j] = False
                D_minus_j = self._divergence(group_embs[mask])
                impacts.append(D_minus_j - D_all)

            pos = [max(0.0, float(d)) for d in impacts]
            total_pos = float(sum(pos))
            for i, raw_reward, impact in zip(rec_indices, pos, impacts):
                records[i]["mad_reward"] = raw_reward
                records[i]["mad_impact"] = float(impact)
                records[i]["normalized_rewards"]["MAD"] = (raw_reward / total_pos) if total_pos > 0 else 0.0

        # 4) clean up GPU mem (model is kept for reuse)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        return records
if __name__ == "__main__":
    # Run this file once to create the embeddings for the hard-coded ref dir.
    # Example:
    #   python mad_processor.py
    #
    # Make sure the folder "Chopin/" exists (or change HARD_CODED_REF_DIR above).
    _build_and_save_ref_embeddings()
