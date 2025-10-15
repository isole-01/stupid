import gc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Literal

import numpy as np
import torch
import torch.nn.functional as F
import librosa
from embedding_models import MERT330M
from mad_processor import _downmix_resample_to_mono

# ====== HARD-CODED PATHS ======
HARD_CODED_REF_DIR = Path("chopin")  # change if you want a different fixed folder
# Embeddings will be saved under a sibling folder named "<ref>_embedding/ref_embs.pt"
EMB_DIR = HARD_CODED_REF_DIR.with_name(HARD_CODED_REF_DIR.name + "_embedding")
EMB_PATH = EMB_DIR / "ref_embs.pt"


def _l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def _pairwise_cosine(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-12, normalize=True) -> torch.Tensor:
    if normalize:
        A = _l2_normalize(A, eps)
        B = _l2_normalize(B, eps)
    return A @ B.T  # [NA, NB]


def _pairwise_sqeuclidean(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    a2 = (A * A).sum(dim=1, keepdim=True)        # [NA,1]
    b2 = (B * B).sum(dim=1, keepdim=True).T      # [1,NB]
    ab = A @ B.T                                  # [NA,NB]
    return torch.clamp(a2 + b2 - 2.0 * ab, min=0.0)


def _rbf_kernel_from_sqdist(D2: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.exp(-D2 / (2.0 * (sigma ** 2)))


def _median_heuristic_sigma(
    ref_embs: torch.Tensor,
    sample_A: Optional[torch.Tensor] = None,
    max_ref_samples: int = 4096,
    max_A_samples: int = 1024,
    min_sigma: float = 1e-6,
) -> float:
    """
    Compute bandwidth via median pairwise distance between (sample_A or ref) and ref,
    using random subsampling for tractability.
    """
    device = ref_embs.device
    R = ref_embs
    if R.shape[0] > max_ref_samples:
        idx = torch.randperm(R.shape[0], device=device)[:max_ref_samples]
        R = R[idx]

    if sample_A is None:
        A = R
    else:
        A = sample_A
        if A.shape[0] > max_A_samples:
            idx = torch.randperm(A.shape[0], device=A.device)[:max_A_samples]
            A = A[idx]
        if A.device != device:
            A = A.to(device)

    with torch.no_grad():
        D2 = _pairwise_sqeuclidean(A, R)  # [NA, NR]
        # Convert to distances (sqrt) before median
        D = torch.sqrt(torch.clamp(D2, min=0.0))
        med = torch.median(D).item()
        return max(med, min_sigma)


class DistanceProcessor:
    """
    General embedding-based rewarder against a fixed reference dataset on disk.

    Modes (choose via `method`):
      - 'nn'     : Top-K cosine similarity to reference (higher = better)
      - 'kde'    : Log-density via RBF KDE on reference (higher = better)
      - 'mmd'    : Per-sample MMD contribution with RBF kernel (higher = better)
      - 'energy' : Per-sample Energy Distance contribution (higher = better)

    Reference embeddings are loaded from EMB_PATH (hard-coded). If missing, raises FileNotFoundError
    with instructions to precompute them (mirroring your MADProcessor behavior).

    Each call:
      - Embeds input records via MERT
      - Groups by prompt key
      - Computes per-sample rewards per group
      - Attaches reward fields into records and returns them
    """

    def __init__(
        self,
        method: Literal["nn", "kde", "mmd", "energy"] = "nn",
        batch_size: int = 8,
        model_name: str = "mert_330m",
        layer: int = 24,
        aggregation: str = "max",
        device: Optional[torch.device] = None,
        eps: float = 1e-12,

        # --- NN options ---
        nn_topk: int = 450,              # K=1 is pure nearest-neighbor; >1 takes mean over top-K
        nn_use_cosine: bool = True,    # True=cosine sim; False = negative L2 distance

        # --- KDE options ---
        kde_sigma: Optional[float] = None,  # None -> auto via median heuristic
        kde_use_ref_only_for_sigma: bool = True,

        # --- MMD options ---
        mmd_sigma: Optional[float] = None,  # None -> auto via median heuristic
        mmd_kernel_on_cosine: bool = False, # if True, use k(x,y)=exp((cos-1)/tau) style? (kept False for std RBF on L2)
        mmd_center_group: bool = False,     # optional: mean-center group embeddings before kernel

        # --- Energy options ---
        energy_use_l2: bool = True,         # True: Euclidean; False: cosine distance variant

        # --- Common embedding transforms ---
        whiten_by_ref: bool = False,        # z-score embeddings by reference stats
    ):
        self.method = method
        self.batch_size = batch_size
        self.model_name = model_name
        self.layer = layer
        self.aggregation = aggregation
        self.eps = float(eps)

        self.nn_topk = int(nn_topk)
        self.nn_use_cosine = bool(nn_use_cosine)

        self.kde_sigma = kde_sigma
        self.kde_use_ref_only_for_sigma = bool(kde_use_ref_only_for_sigma)

        self.mmd_sigma = mmd_sigma
        self.mmd_kernel_on_cosine = bool(mmd_kernel_on_cosine)
        self.mmd_center_group = bool(mmd_center_group)

        self.energy_use_l2 = bool(energy_use_l2)

        self.whiten_by_ref = bool(whiten_by_ref)

        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        if model_name != "mert_330m":
            raise ValueError("Only 'mert_330m' is supported in this simple processor.")
        self.model = MERT330M(self.device)

        # ---- load precomputed reference embeddings from the hard-coded path ----
        if not EMB_PATH.exists():
            raise FileNotFoundError(
                f"Reference embeddings not found at '{EMB_PATH}'.\n"
                f"Please precompute them (same way you did for MAD), e.g. by running the "
                f"script that builds MERT embeddings for '{HARD_CODED_REF_DIR}'."
            )
        ref = torch.load(EMB_PATH, map_location="cpu")
        if not isinstance(ref, torch.Tensor):
            ref = torch.as_tensor(ref)
        self.ref_embs = ref.float().to(self.device)  # [NR, D]

        # Precompute ref stats for optional whitening
        self.ref_mean = self.ref_embs.mean(dim=0, keepdim=True)     # [1, D]
        self.ref_std = self.ref_embs.std(dim=0, keepdim=True).clamp_min(1e-6)

        # (Optionally) precompute default sigmas with a ref-only median heuristic
        with torch.no_grad():
            if self.kde_sigma is None:
                self.kde_sigma_default = _median_heuristic_sigma(self.ref_embs)
            else:
                self.kde_sigma_default = float(self.kde_sigma)

            if self.mmd_sigma is None:
                self.mmd_sigma_default = _median_heuristic_sigma(self.ref_embs)
            else:
                self.mmd_sigma_default = float(self.mmd_sigma)

    # ---------- embedding helpers ----------

    def _transform(self, X: torch.Tensor) -> torch.Tensor:
        if self.whiten_by_ref:
            X = (X - self.ref_mean) / self.ref_std
        return X

    def _embed_audios(self, audios: List[np.ndarray]) -> torch.Tensor:
        outs = []
        batch = []
        for x in audios:
            batch.append(x)
            if len(batch) == self.batch_size:
                emb = self.model.get_embedding(batch, self.layer, self.aggregation)  # [B, D] on device
                outs.append(emb.detach())
                batch = []
        if batch:
            emb = self.model.get_embedding(batch, self.layer, self.aggregation)
            outs.append(emb.detach())

        if outs:
            E = torch.cat(outs, dim=0).float().to(self.device)  # [N, D]
            return self._transform(E)
        else:
            return torch.empty(0, dtype=torch.float32, device=self.device)

    def _embed_records(self, records: List[Dict[str, Any]]) -> Tuple[torch.Tensor, List[int]]:
        audios = []
        valid_idx = []
        for i, r in enumerate(records):
            audio = r.get("audio", None)
            sr = r.get("sample_rate", None)

            if audio is None and r.get("path"):
                p = Path(r["path"])
                if p.exists():
                    audio, sr = librosa.load(p.as_posix(), sr=None)  # native SR
                else:
                    continue

            if audio is None or sr is None:
                continue

            x = _downmix_resample_to_mono(audio, sr, self.model.sr)
            audios.append(x)
            valid_idx.append(i)

        embs = self._embed_audios(audios)  # [M, D] on device
        return embs, valid_idx

    # ---------- reward implementations ----------

    def _reward_nn(self, E: torch.Tensor) -> torch.Tensor:
        """
        Top-K cosine (default) to reference (mean over Top-K).
        If nn_use_cosine=False, uses negative L2 distance (still higher=better).
        Returns [G] tensor for a group.
        """
        R = self.ref_embs  # [NR, D]
        if self.nn_use_cosine:
            S = _pairwise_cosine(E, R)  # [G, NR]
            topk = min(self.nn_topk, S.shape[1])
            vals, _ = torch.topk(S, k=topk, dim=1)
            return vals.mean(dim=1)  # higher = better
        else:
            D2 = _pairwise_sqeuclidean(E, R)  # [G, NR]
            D = torch.sqrt(torch.clamp(D2, min=0.0))
            topk = min(self.nn_topk, D.shape[1])
            vals, _ = torch.topk(-D, k=topk, dim=1)  # negate distance -> similarity
            return vals.mean(dim=1)

    def _reward_kde(self, E: torch.Tensor) -> torch.Tensor:
        """
        Log-density under RBF KDE on reference.
        s_i = log (1/NR * sum_j exp(-||e_i - r_j||^2 / (2 sigma^2)))
        """
        R = self.ref_embs
        if self.kde_sigma is None:
            if self.kde_use_ref_only_for_sigma:
                sigma = self.kde_sigma_default
            else:
                # use both E and R for bandwidth heuristic
                # (pass a small sample of E to improve local bandwidth)
                sigma = _median_heuristic_sigma(R, sample_A=E)
        else:
            sigma = float(self.kde_sigma)

        with torch.no_grad():
            D2 = _pairwise_sqeuclidean(E, R)  # [G, NR]
            K = torch.exp(-D2 / (2.0 * (sigma ** 2)))  # [G, NR]
            # log-mean-exp: logsumexp - log(NR)
            log_sum = torch.logsumexp(-D2 / (2.0 * (sigma ** 2)), dim=1)
            s = log_sum - np.log(R.shape[0] + 1e-12)
            return s  # higher = denser = better

    def _reward_mmd(self, E: torch.Tensor) -> torch.Tensor:
        """
        Per-sample MMD contribution with RBF kernel:
        r_i = (1/NR) sum_r k(e_i, r) - (1/(G-1)) sum_{j!=i} k(e_i, e_j)
        """
        R = self.ref_embs
        if E.shape[0] == 1:
            # degenerate: only the first term remains
            G = 1
        else:
            G = E.shape[0]

        if self.mmd_sigma is None:
            sigma = self.mmd_sigma_default
        else:
            sigma = float(self.mmd_sigma)

        if self.mmd_center_group:
            E = E - E.mean(dim=0, keepdim=True)

        # Kernel on L2 by default
        D2_ER = _pairwise_sqeuclidean(E, R)  # [G, NR]
        K_ER = _rbf_kernel_from_sqdist(D2_ER, sigma)  # [G, NR]
        term_ref = K_ER.mean(dim=1)  # [G]

        if G == 1:
            return term_ref

        D2_EE = _pairwise_sqeuclidean(E, E)  # [G, G]
        K_EE = _rbf_kernel_from_sqdist(D2_EE, sigma)
        # exclude self terms
        mask = ~torch.eye(G, dtype=torch.bool, device=E.device)
        term_intra = (K_EE[mask].view(G, G - 1)).mean(dim=1)  # [G]

        return term_ref - term_intra  # higher = closer to ref AND diverse in-group

    def _reward_energy(self, E: torch.Tensor) -> torch.Tensor:
        """
        Per-sample Energy Distance contribution:
        r_i = - (2/NR) sum_r ||e_i - r|| + (1/(G-1)) sum_{j!=i} ||e_i - e_j||
        (higher is better: closer to ref, further from group duplicates)
        """
        R = self.ref_embs
        G = E.shape[0]
        if self.energy_use_l2:
            # L2 distances
            D_ER = torch.sqrt(torch.clamp(_pairwise_sqeuclidean(E, R), min=0.0))  # [G, NR]
            term_ref = -2.0 * D_ER.mean(dim=1)  # [G]
            if G == 1:
                return term_ref
            D_EE = torch.sqrt(torch.clamp(_pairwise_sqeuclidean(E, E), min=0.0))  # [G, G]
        else:
            # cosine distance = 1 - cosine similarity
            C_ER = _pairwise_cosine(E, R)
            D_ER = 1.0 - C_ER
            term_ref = -2.0 * D_ER.mean(dim=1)
            if G == 1:
                return term_ref
            C_EE = _pairwise_cosine(E, E)
            D_EE = 1.0 - C_EE

        # exclude self terms for intra-group
        mask = ~torch.eye(G, dtype=torch.bool, device=E.device)
        term_intra = (D_EE[mask].view(G, G - 1)).mean(dim=1)  # [G]
        return term_ref + term_intra

    # ---------- public API ----------

    @torch.no_grad()
    def __call__(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Populates, per record:
          - r['reward_method']
          - r['reward_raw']
          - r['reward_group_z']
          - r['reward_pos_norm']
          - r['group_mean'], r['group_std']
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
                return ("other", str(p))

        for r in records:
            r.setdefault("normalized_rewards", {})

        # 1) embed all valid records (on device)
        eval_embs, valid_idx = self._embed_records(records)

        # 2) group indices by prompt key, but only for valid ones
        groups: Dict[Any, List[int]] = {}
        valid_ptr = 0
        for i, r in enumerate(records):
            if valid_ptr < len(valid_idx) and valid_idx[valid_ptr] == i:
                key = _prompt_key(r)
                groups.setdefault(key, []).append(i)
                valid_ptr += 1
            else:
                # invalid/missing audio -> zero rewards
                r["reward_method"] = self.method
                r["reward_raw"] = 0.0
                r["reward_group_z"] = 0.0
                r["reward_pos_norm"] = 0.0
                r["group_mean"] = float("nan")
                r["group_std"] = float("nan")

        # 3) compute rewards per group
        for gkey, rec_indices in groups.items():
            G = len(rec_indices)
            if G == 0:
                continue

            # map group records to their embeddings (in order)
            # valid_idx and eval_embs are aligned; rec_indices are a subset in-order
            # build mapping from valid_idx position
            # To avoid O(N^2), we track a running pointer:
            group_embs = []
            vi_lookup = {vi: pos for pos, vi in enumerate(valid_idx)}
            for ridx in rec_indices:
                group_embs.append(eval_embs[vi_lookup[ridx]])
            E = torch.stack(group_embs, dim=0)  # [G, D]

            if self.method == "nn":
                s = self._reward_nn(E)          # [G]
            elif self.method == "kde":
                s = self._reward_kde(E)         # [G]
            elif self.method == "mmd":
                s = self._reward_mmd(E)         # [G]
            elif self.method == "energy":
                s = self._reward_energy(E)      # [G]
            else:
                raise ValueError(f"Unknown method '{self.method}'")

            s_cpu = s.detach().float().cpu()
            mean = float(s_cpu.mean().item()) if G > 0 else float("nan")
            std = float(s_cpu.std(unbiased=False).item()) if G > 0 else float("nan")


            # map all rewards to [0,1] per group
            s_min = float(s_cpu.min().item())
            s_max = float(s_cpu.max().item())
            rng = s_max - s_min
            norm01 = ((s_cpu - s_min) / rng).clamp(0.0, 1.0).numpy().tolist() if rng > 1e-12 else [0.5] * G


            # positive-part normalized weights (sum to 1 over group if any positive)
            # s_pos = torch.clamp(s_cpu, min=0.0)
            # total_pos = float(s_pos.sum().item())
            # pos_norm = (s_pos / total_pos).numpy().tolist() if total_pos > 0 else [0.0] * G

            # z-score within group (safe std)
            z = ((s_cpu - (mean if np.isfinite(mean) else 0.0)) /
                 (std if (np.isfinite(std) and std > 1e-12) else 1.0)).numpy().tolist()

            for idx_local, rec_idx in enumerate(rec_indices):
                records[rec_idx]["reward_method"] = self.method
                records[rec_idx]["reward_raw"] = float(s_cpu[idx_local].item())
                records[rec_idx]["reward_group_z"] = float(z[idx_local])
                records[rec_idx]["group_mean"] = mean
                records[rec_idx]["group_std"] = std
                # Also mirror into normalized_rewards for convenience
                # records[rec_idx]["normalized_rewards"][self.method.upper()] = float(pos_norm[idx_local])
                records[rec_idx]["reward_norm01"] = float(norm01[idx_local])
                records[rec_idx]["normalized_rewards"][self.method.upper()] = float(norm01[idx_local])

        # 4) clean up GPU mem
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        return records
