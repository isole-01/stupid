# discriminator_reward_processor.py

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple, Literal
from pathlib import Path
import gc
import math
import numpy as np
import librosa
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from collections import deque
from embedding_models import MERT330M  # <- your embedder

# Paths
DEFAULT_MODEL_PATH = "./discriminator_checkpoints/mlp_ref_vs_gen.pt"
DEFAULT_SCALER_PATH = "./discriminator_checkpoints/scaler_stats.pt"
REF_PATH = "./chopin_embedding/ref_embs.pt"            # label 0

# ---------- Audio helper ----------
def _downmix_resample_to_mono(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    x = audio
    if x.ndim == 2:
        x = x.mean(axis=0)
    if sr_in != sr_out:
        x = librosa.resample(x, orig_sr=sr_in, target_sr=sr_out)
    return x.astype(np.float32, copy=False)

# ---------- Models (must match training for loading) ----------
class GaussianNoise(nn.Module):
    def __init__(self, std: float = 0.0): super().__init__(); self.std = float(std)
    def forward(self, x): return x + torch.randn_like(x) * self.std if self.training and self.std > 0 else x

class SimpleMLP(nn.Module):
    def __init__(self, in_dim=1024, hidden=64, in_drop=0.0, hidden_drop=0.0, noise_std=0.0, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            GaussianNoise(noise_std),
            nn.Dropout(in_drop),
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(hidden_drop),
            nn.Linear(hidden, num_classes),
        )
    def forward(self, x): return self.net(x)

class LinearBaseline(nn.Module):
    def __init__(self, in_dim=1024, in_drop=0.0, noise_std=0.0, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(GaussianNoise(noise_std), nn.Dropout(in_drop), nn.Linear(in_dim, num_classes))
    def forward(self, x): return self.net(x)

# ---------- Misc helpers ----------
def _zscore_fit(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return mean, std

def _zscore_apply(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x - mean) / std

def _load_embeddings_file(path: str) -> torch.Tensor:
    """Load a 2D tensor from .pt/.pth. If [1024, N], transpose to [N, 1024]."""
    obj = torch.load(path, map_location="cpu")
    ten = None
    if isinstance(obj, torch.Tensor):
        ten = obj
    elif isinstance(obj, dict):
        for k in ["embeddings", "feats", "features", "reps", "repr", "z"]:
            if k in obj and isinstance(obj[k], torch.Tensor) and obj[k].dim() == 2:
                ten = obj[k]; break
        if ten is None:
            for v in obj.values():
                if isinstance(v, torch.Tensor) and v.dim() == 2: ten = v; break
    elif isinstance(obj, (list, tuple)):
        t = torch.tensor(obj); ten = t if t.dim() == 2 else None
    if ten is None: raise ValueError(f"Could not find a 2D tensor in file: {path}")
    ten = ten.float().contiguous()
    if ten.shape[0] == 1024 and ten.shape[1] != 1024:
        ten = ten.t().contiguous()
    return ten  # [N, D]

def _stratified_split_indices(y: torch.Tensor, train_ratio: float = 0.8) -> Tuple[torch.Tensor, torch.Tensor]:
    y = y.cpu()
    classes = torch.unique(y)
    tr, va = [], []
    for c in classes:
        idx = torch.nonzero(y == c, as_tuple=False).squeeze(1)
        perm = idx[torch.randperm(idx.numel())]
        ntr = int(math.floor(train_ratio * perm.numel()))
        tr.append(perm[:ntr]); va.append(perm[ntr:])
    tr = torch.cat(tr)[torch.randperm(sum(map(len, tr)))]
    va = torch.cat(va)[torch.randperm(sum(map(len, va)))]
    return tr, va

# ===============================================================


# ===============================================================
class DiscriminatorRewardProcessor:
    """
    Scores records with P(reference) from a trained discriminator.
    Auto-retrain: when mean reward of the current call >= threshold and we have
    at least ref_size recent generated embeddings; fine-tune the existing model.
    """

    def __init__(
        self,
        model_ckpt: str = DEFAULT_MODEL_PATH,
        scaler_path: Optional[str] = None,
        batch_size: int = 8,
        model_name: str = "mert_330m",
        layer: int = 24,
        aggregation: str = "max",
        device: Optional[torch.device] = None,
        eps: float = 1e-12,

        # --- Auto-retrain options ---
        autoretrain: bool = True,
        retrain_ref_path: Optional[str] = REF_PATH,
        retrain_epochs: int = 25,
        retrain_lr: float = 1e-3,
        retrain_weight_decay: float = 1e-4,
        retrain_batch_size: int = 128,
        retrain_hidden_dim: Optional[int] = None,  # unused (we reuse existing model)
        retrain_patience: int = 8,
        retrain_use_linear: Optional[bool] = None, # unused (we reuse existing model)
        reward_retrain_threshold: float = 0.2,     # <-- trigger on mean P(ref) >= this
    ):
        # ---- embedder ----
        self.batch_size = int(batch_size)
        self.model_name = model_name
        self.layer = int(layer)
        self.aggregation = str(aggregation)
        self.eps = float(eps)
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        if model_name != "mert_330m":
            raise ValueError("Only 'mert_330m' is supported here.")
        self.embedder = MERT330M(self.device)

        # ---- load classifier checkpoint ----
        ckpt_path = Path(model_ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Discriminator checkpoint not found at '{ckpt_path}'.")
        state = torch.load(ckpt_path.as_posix(), map_location="cpu")

        self.use_linear = bool(state.get("use_linear", False))
        self.in_dim     = int(state.get("in_dim", 1024))
        self.hidden_dim = int(state.get("hidden_dim", 64 if not self.use_linear else self.in_dim))
        self.dropout    = float(state.get("dropout", 0.0))
        self.in_drop    = float(state.get("input_dropout", 0.0))
        self.noise_std  = float(state.get("noise_std", 0.0))

        # Reuse existing model (for warm-start fine-tuning)
        self.classifier = (LinearBaseline(self.in_dim, self.in_drop, self.noise_std)
                           if self.use_linear else
                           SimpleMLP(self.in_dim, self.hidden_dim, self.in_drop, self.dropout, self.noise_std))
        self.classifier.load_state_dict(state["model_state_dict"])
        self.classifier.to(self.device).eval()

        # ---- normalization stats ----
        if scaler_path is not None:
            scaler = torch.load(Path(scaler_path).as_posix(), map_location="cpu")
            mean, std = scaler["mean"], scaler["std"]
        else:
            mean, std = state.get("mean"), state.get("std")
            if mean is None or std is None:
                mean = torch.zeros(1, self.in_dim); std = torch.ones(1, self.in_dim)
        self.mean = mean.float().to(self.device)
        self.std  = std.float().clamp_min(1e-6).to(self.device)

        # ---- autoretrain config ----
        self.ckpt_path = ckpt_path
        self.autoretrain = bool(autoretrain)
        self.retrain_epochs = int(retrain_epochs)
        self.retrain_lr = float(retrain_lr)
        self.retrain_weight_decay = float(retrain_weight_decay)
        self.retrain_batch_size = int(retrain_batch_size)
        self.retrain_patience = int(retrain_patience)
        self.reward_retrain_threshold = float(reward_retrain_threshold)

        # rolling buffer of latest generated examples (raw, CPU), maxlen = ref_size
        if self.autoretrain:
            if retract_ref_path := (retrain_ref_path and Path(retrain_ref_path)):
                if not retract_ref_path.exists():
                    raise FileNotFoundError(f"autoretrain=True but 'retrain_ref_path' is missing: {retrain_ref_path}")
                ref = _load_embeddings_file(str(retract_ref_path))
                self._ref_size = int(ref.shape[0])
                del ref
                self._gen_buffer = deque(maxlen=self._ref_size)  # store rows as CPU tensors [D]
                self._retrain_ref_path = retract_ref_path
            else:
                raise FileNotFoundError("autoretrain=True but 'retrain_ref_path' not provided.")
        else:
            self._ref_size = 0
            self._gen_buffer = deque()
            self._retrain_ref_path = None

    # ---------- embedding helpers ----------
    def _transform(self, X: torch.Tensor) -> torch.Tensor:
        return _zscore_apply(X, self.mean, self.std)

    # ---------- (re)training ----------
    def _train_discriminator(self, X_ref: torch.Tensor, X_gen: torch.Tensor) -> Dict[str, Any]:
        """
        Fine-tune the existing classifier on provided ref/gen RAW embeddings (CPU).
        Returns updated state (including new mean/std).
        """
        device = self.device
        X_ref = X_ref.float()
        X_gen = X_gen.float()
        y_ref = torch.zeros(X_ref.size(0), dtype=torch.long)
        y_gen = torch.ones(X_gen.size(0), dtype=torch.long)

        X = torch.cat([X_ref, X_gen], dim=0)
        y = torch.cat([y_ref, y_gen], dim=0)

        tr_idx, va_idx = _stratified_split_indices(y, train_ratio=0.8)
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        mean, std = _zscore_fit(X_tr)
        X_tr = _zscore_apply(X_tr, mean, std)
        X_va = _zscore_apply(X_va, mean, std)

        tr_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=self.retrain_batch_size, shuffle=True)
        va_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=self.retrain_batch_size, shuffle=False)

        model = self.classifier  # warm-start
        model.to(device)

        try:
            criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        except TypeError:
            criterion = nn.CrossEntropyLoss()
        optim = torch.optim.AdamW(model.parameters(), lr=self.retrain_lr, weight_decay=self.retrain_weight_decay)

        best_val = float("inf")
        best_state = None
        patience = 0

        # enable grads even if caller is in no_grad()
        with torch.enable_grad():
            for epoch in range(1, self.retrain_epochs + 1):
                model.train()
                for xb, yb in tr_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    optim.zero_grad(set_to_none=True)
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim.step()

                # val
                model.eval()
                val_loss, nb = 0.0, 0
                with torch.no_grad():
                    for xb, yb in va_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        logits = model(xb)
                        loss = criterion(logits, yb)
                        val_loss += loss.item(); nb += 1
                val_loss /= max(1, nb)

                if val_loss + 1e-6 < best_val:
                    best_val = val_loss; patience = 0
                    best_state = {
                        "model_state_dict": model.state_dict(),
                        "in_dim": self.in_dim,
                        "hidden_dim": self.hidden_dim,
                        "dropout": self.dropout,
                        "input_dropout": self.in_drop,
                        "noise_std": self.noise_std,
                        "use_linear": self.use_linear,
                        "mean": mean, "std": std,
                    }
                else:
                    patience += 1
                    if patience >= self.retrain_patience:
                        break

        model.eval()
        return best_state

    def _maybe_autoretrain(self, call_mean_reward: Optional[float]):
        """Trigger fine-tune only if mean reward crosses threshold and we have enough recent samples."""
        if not self.autoretrain or self._ref_size <= 0:
            return
        if call_mean_reward is None or not np.isfinite(call_mean_reward) or call_mean_reward < self.reward_retrain_threshold:
            return
        if len(self._gen_buffer) < self._ref_size:
            return  # need at least ref_size recent samples

        # Pack newest ref_size generated samples into X_gen
        # deque keeps newest at the right; take all entries
        X_gen = torch.stack(list(self._gen_buffer), dim=0).cpu()  # [ref_size, D]

        # Load reference RAW embeddings
        X_ref = _load_embeddings_file(self._retrain_ref_path.as_posix()).cpu()

        # Fine-tune in place
        state = self._train_discriminator(X_ref, X_gen)
        if state is not None:
            # Save and hot-swap (no re-init)
            torch.save(state, self.ckpt_path.as_posix())
            torch.save({"mean": state["mean"], "std": state["std"]},
                       (self.ckpt_path.parent / "scaler_stats.pt").as_posix())

            self.classifier.load_state_dict(state["model_state_dict"])
            self.classifier.eval()
            self.mean = state["mean"].to(self.device)
            self.std  = state["std"].to(self.device)

    # ---------- public API ----------
    @torch.no_grad()
    def __call__(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # embed
        audios, valid_idx = [], []
        for i, r in enumerate(records):
            audio = r.get("audio"); sr = r.get("sample_rate")
            if audio is None and r.get("path"):
                p = Path(r["path"])
                if p.exists(): audio, sr = librosa.load(p.as_posix(), sr=None)
                else: continue
            if audio is None or sr is None: continue
            x = _downmix_resample_to_mono(audio, sr, self.embedder.sr)
            audios.append(x); valid_idx.append(i)

        # batch embed (normalized for scoring; raw kept for buffer)
        outs_raw, outs_norm = [], []
        batch = []
        for x in audios:
            batch.append(x)
            if len(batch) == self.batch_size:
                emb_raw = self.embedder.get_embedding(batch, self.layer, self.aggregation)
                outs_raw.append(emb_raw.detach())
                outs_norm.append(self._transform(emb_raw.detach()))
                batch = []
        if batch:
            emb_raw = self.embedder.get_embedding(batch, self.layer, self.aggregation)
            outs_raw.append(emb_raw.detach()); outs_norm.append(self._transform(emb_raw.detach()))

        E_raw  = torch.cat(outs_raw, dim=0).float()  if outs_raw  else torch.empty(0, self.in_dim, device=self.device)
        E_norm = torch.cat(outs_norm, dim=0).float() if outs_norm else torch.empty(0, self.in_dim, device=self.device)

        for r in records:
            r.setdefault("normalized_rewards", {})

        # score everything at once
        probs_ref_all: List[float] = []
        if E_norm.shape[0] > 0:
            logits = self.classifier(E_norm)
            probs_ref = torch.softmax(logits, dim=-1)[:, 0].detach().float().cpu()  # [M]
            probs_ref_all = probs_ref.tolist()
        else:
            probs_ref = torch.empty(0, dtype=torch.float32)

        # write per-record with simple per-call mean/std context (no min-max scaling)
        if len(probs_ref_all) > 0:
            mean = float(np.mean(probs_ref_all))
            std  = float(np.std(probs_ref_all, ddof=0))
        else:
            mean, std = float("nan"), float("nan")

        j = 0
        for i in range(len(records)):
            if j < len(valid_idx) and valid_idx[j] == i:
                p_ref = probs_ref_all[j]
                z = (p_ref - (mean if np.isfinite(mean) else 0.0)) / (std if (np.isfinite(std) and std > 1e-12) else 1.0)
                records[i]["reward_method"]     = "disc"
                records[i]["reward_raw"]        = float(p_ref)
                records[i]["reward_group_z"]    = float(z)
                records[i]["reward_norm01"]     = float(p_ref)  # softmax already [0,1]
                records[i]["group_mean"]        = mean
                records[i]["group_std"]         = std
                records[i]["normalized_rewards"]["DISC"] = float(p_ref)
                j += 1
            else:
                records[i]["reward_method"] = "disc"
                records[i]["reward_raw"] = 0.0
                records[i]["reward_group_z"] = 0.0
                records[i]["reward_norm01"] = 0.0
                records[i]["group_mean"] = float("nan")
                records[i]["group_std"] = float("nan")

        # update rolling buffer with newest generated embeddings (assume all valid are generated)
        if self.autoretrain and E_raw.shape[0] > 0 and self._ref_size > 0:
            # push rows individually to respect maxlen
            E_cpu = E_raw.detach().to("cpu")
            for row in E_cpu:  # row shape: [D]
                self._gen_buffer.append(row.clone())  # keep last ref_size only

        # maybe retrain (no cache clears; enable grads only here)
        if self.autoretrain:
            call_mean = float(mean) if np.isfinite(mean) else None
            with torch.enable_grad():
                self._maybe_autoretrain(call_mean)

        return records
