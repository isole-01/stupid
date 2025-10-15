# tiny_audio_embedding_classifier_regularized.py
# Small NN to classify reference (0) vs generated (1) from 1024-D embeddings.
# Adds regularization + early stopping + stratified split + plots.

import os
import math
import random
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

# -----------------------
# Hardcoded paths & params
# -----------------------
REF_PATH = "./chopin_embedding/ref_embs.pt"            # label 0
GEN_PATH = "./generated_audio_embedding/ref_embs.pt"   # label 1  # <- fix if yours is .pt.pt

SAVE_DIR = "./discriminator_checkpoints"
MODEL_PATH = os.path.join(SAVE_DIR, "mlp_ref_vs_gen.pt")
SCALER_PATH = os.path.join(SAVE_DIR, "scaler_stats.pt")
PLOT_LOSS_PATH = os.path.join(SAVE_DIR, "learning_curve_loss.png")
PLOT_ACC_PATH  = os.path.join(SAVE_DIR, "learning_curve_accuracy.png")
PLOT_CM_PATH   = os.path.join(SAVE_DIR, "confusion_matrix_val.png")

# Training hyperparams (regularized)
BATCH_SIZE = 128
EPOCHS = 100               # early stopping will halt sooner
LR = 1e-3
WEIGHT_DECAY = 5e-3        # stronger L2
TRAIN_SPLIT = 0.8
HIDDEN_DIM = 64            # smaller model
INPUT_DROPOUT = 0.10
DROPOUT = 0.50             # more dropout in hidden
GAUSS_NOISE_STD = 0.05     # feature noise
LABEL_SMOOTH = 0.05
PATIENCE = 10              # epochs without val-loss improvement
SEED = 42

# Toggle to try a simpler linear baseline (often best generalization)
USE_LINEAR_BASELINE = False

CLASS_NAMES = ["reference (0)", "generated (1)"]

# -----------------------
# Utilities
# -----------------------
def set_seed(seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_embeddings(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    obj = torch.load(path, map_location="cpu")

    tensor = None
    if isinstance(obj, torch.Tensor):
        tensor = obj
    elif isinstance(obj, dict):
        for k in ["embeddings", "feats", "features", "reps", "repr", "z"]:
            if k in obj and isinstance(obj[k], torch.Tensor) and obj[k].dim() == 2:
                tensor = obj[k]; break
        if tensor is None:
            for v in obj.values():
                if isinstance(v, torch.Tensor) and v.dim() == 2:
                    tensor = v; break
    elif isinstance(obj, (list, tuple)):
        t = torch.tensor(obj)
        if t.dim() == 2: tensor = t

    if tensor is None:
        raise ValueError(f"Could not find a 2D tensor in file: {path}")

    tensor = tensor.float().contiguous()
    if tensor.dim() != 2:
        raise ValueError(f"Loaded tensor from {path} is not 2D: shape={tuple(tensor.shape)}")

    N, D = tensor.shape
    if N == 1024 and D != 1024:
        tensor = tensor.t()
        N, D = tensor.shape
    if D != 1024:
        print(f"[Warning] Expected embedding dim 1024; got D={D} from {path}. Proceeding anyway.")
    return tensor

def zscore_fit(x):
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    return mean, std

def zscore_apply(x, mean, std):
    return (x - mean) / std

def stratified_split_indices(y, train_ratio=0.8):
    """Return stratified train/val indices."""
    y = y.cpu()
    classes = torch.unique(y)
    train_idx_list, val_idx_list = [], []
    for c in classes:
        idx = torch.nonzero(y == c, as_tuple=False).squeeze(1)
        perm = idx[torch.randperm(idx.numel())]
        n_train = int(math.floor(train_ratio * perm.numel()))
        train_idx_list.append(perm[:n_train])
        val_idx_list.append(perm[n_train:])
    train_idx = torch.cat(train_idx_list)
    val_idx = torch.cat(val_idx_list)
    train_idx = train_idx[torch.randperm(train_idx.numel())]
    val_idx   = val_idx[torch.randperm(val_idx.numel())]
    return train_idx, val_idx

def accuracy(logits, y):
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()

# ---------- Plot helpers ----------
def plot_curve(xs, series_list, labels, title, ylabel, out_path):
    fig = plt.figure()
    for ys, lab in zip(series_list, labels):
        plt.plot(xs, ys, label=lab)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)

def plot_confusion_matrix(cm, class_names, title, out_path):
    if isinstance(cm, torch.Tensor):
        cm_np = cm.cpu().numpy()
    else:
        cm_np = cm
    fig = plt.figure()
    plt.imshow(cm_np, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    ticks = range(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)
    for i in range(cm_np.shape[0]):
        for j in range(cm_np.shape[1]):
            plt.text(j, i, int(cm_np[i, j]), ha="center", va="center")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)

# ---------- Models ----------
class GaussianNoise(nn.Module):
    def __init__(self, std=0.0):
        super().__init__()
        self.std = std
    def forward(self, x):
        if self.training and self.std > 0:
            return x + torch.randn_like(x) * self.std
        return x

class SimpleMLP(nn.Module):
    def __init__(self, in_dim=1024, hidden=64, in_drop=0.1, hidden_drop=0.5, noise_std=0.05, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            GaussianNoise(noise_std),
            nn.Dropout(in_drop),
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(hidden_drop),
            nn.Linear(hidden, num_classes),
        )
    def forward(self, x):
        return self.net(x)

class LinearBaseline(nn.Module):
    def __init__(self, in_dim=1024, in_drop=0.1, noise_std=0.05, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            GaussianNoise(noise_std),
            nn.Dropout(in_drop),
            nn.Linear(in_dim, num_classes),
        )
    def forward(self, x):
        return self.net(x)

# -----------------------
# Main
# -----------------------
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 1) Load embeddings
    ref = load_embeddings(REF_PATH)  # label 0
    gen = load_embeddings(GEN_PATH)  # label 1

    # Get the number of samples in each set
    n_ref = ref.shape[0]
    n_gen = gen.shape[0]

    if n_ref > n_gen:
        # Reference set is larger, subsample 'ref'
        print(f"Subsampling ref: {n_ref} -> {n_gen} samples.")
        # Create random indices for subsampling
        indices = torch.randperm(n_ref)[:n_gen]
        ref = ref[indices]
    elif n_gen > n_ref:
        # Generated set is larger, subsample 'gen'
        print(f"Subsampling gen: {n_gen} -> {n_ref} samples.")
        # Create random indices for subsampling
        indices = torch.randperm(n_gen)[:n_ref]
        gen = gen[indices]
    else:
        # Sizes are already equal
        print(f"Sizes are equal: {n_ref} samples.")

    # 2) Labels
    y_ref = torch.zeros(ref.size(0), dtype=torch.long)
    y_gen = torch.ones(gen.size(0), dtype=torch.long)

    # 3) Concatenate
    X = torch.cat([ref, gen], dim=0)
    y = torch.cat([y_ref, y_gen], dim=0)

    # 4) Stratified split
    train_idx, val_idx = stratified_split_indices(y, TRAIN_SPLIT)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # 5) Z-score (fit on train)
    mean, std = zscore_fit(X_train)
    X_train = zscore_apply(X_train, mean, std)
    X_val   = zscore_apply(X_val,   mean, std)

    # 6) Dataloaders
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    val_loader   = DataLoader(TensorDataset(X_val,   y_val),   batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    # 7) Model & loss
    in_dim = X.shape[1]
    if USE_LINEAR_BASELINE:
        model = LinearBaseline(in_dim=in_dim, in_drop=INPUT_DROPOUT, noise_std=GAUSS_NOISE_STD).to(device)
    else:
        model = SimpleMLP(in_dim=in_dim, hidden=HIDDEN_DIM, in_drop=INPUT_DROPOUT,
                          hidden_drop=DROPOUT, noise_std=GAUSS_NOISE_STD).to(device)

    # Label smoothing if available
    try:
        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    except TypeError:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    tr_losses, tr_accs, val_losses, val_accs = [], [], [], []

    # 8) Train loop with early stopping
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        total_batches = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()

            # gradient clipping for stability
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            total_loss += loss.item()
            total_acc += accuracy(logits.detach(), yb)
            total_batches += 1

        train_loss = total_loss / max(1, total_batches)
        train_acc = total_acc / max(1, total_batches)

        # Validate
        model.eval()
        val_loss_accum = 0.0
        val_acc_accum = 0.0
        val_batches = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss_accum += loss.item()
                val_acc_accum += accuracy(logits, yb)
                val_batches += 1

        val_loss = val_loss_accum / max(1, val_batches)
        val_acc = val_acc_accum / max(1, val_batches)

        tr_losses.append(train_loss); tr_accs.append(train_acc)
        val_losses.append(val_loss);  val_accs.append(val_acc)

        print(f"Epoch {epoch:03d}/{EPOCHS} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        # Early stopping on val loss
        if val_loss + 1e-6 < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            best_state = {
                "model_state_dict": model.state_dict(),
                "in_dim": in_dim,
                "hidden_dim": HIDDEN_DIM,
                "dropout": DROPOUT,
                "input_dropout": INPUT_DROPOUT,
                "noise_std": GAUSS_NOISE_STD,
                "use_linear": USE_LINEAR_BASELINE,
                "mean": mean,
                "std": std,
                "seed": SEED,
            }
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch} (no val-loss improvement for {PATIENCE} epochs).")
                break

    # 9) Save best
    os.makedirs(SAVE_DIR, exist_ok=True)
    if best_state is not None:
        torch.save(best_state, MODEL_PATH)
        torch.save({"mean": best_state["mean"], "std": best_state["std"]}, SCALER_PATH)
        print(f"\nSaved best model to: {MODEL_PATH}")
        print(f"Saved scaler stats to: {SCALER_PATH}")
    else:
        print("No best state saved (unexpected).")

    # 10) Plots
    epochs = list(range(1, len(tr_losses) + 1))
    plot_curve(epochs, [tr_losses, val_losses], ["train", "val"], "Learning Curve (Loss)", "Loss", PLOT_LOSS_PATH)
    plot_curve(epochs, [tr_accs,  val_accs],  ["train", "val"], "Learning Curve (Accuracy)", "Accuracy", PLOT_ACC_PATH)
    print(f"Saved loss curve to: {PLOT_LOSS_PATH}")
    print(f"Saved accuracy curve to: {PLOT_ACC_PATH}")

    # 11) Confusion matrix on validation using best checkpoint
    with torch.no_grad():
        state = torch.load(MODEL_PATH, map_location="cpu")
        if state.get("use_linear", False):
            model = LinearBaseline(in_dim=state["in_dim"],
                                   in_drop=state.get("input_dropout", 0.0),
                                   noise_std=state.get("noise_std", 0.0)).to(device)
        else:
            model = SimpleMLP(in_dim=state["in_dim"],
                              hidden=state.get("hidden_dim", HIDDEN_DIM),
                              in_drop=state.get("input_dropout", INPUT_DROPOUT),
                              hidden_drop=state.get("dropout", DROPOUT),
                              noise_std=state.get("noise_std", GAUSS_NOISE_STD)).to(device)
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        mean, std = state["mean"].to(device), state["std"].to(device)

        Xv = zscore_apply(X_val.to(device), mean, std)
        logits = model(Xv)
        preds = logits.argmax(dim=1).cpu()
        yv = y_val

        cm = torch.zeros(2, 2, dtype=torch.int64)
        for p, t in zip(preds, yv):
            cm[t, p] += 1

        print("\nConfusion matrix (rows=true, cols=pred):")
        print(cm)
        plot_confusion_matrix(cm, CLASS_NAMES, "Confusion Matrix (Validation)", PLOT_CM_PATH)
        print(f"Saved confusion matrix plot to: {PLOT_CM_PATH}")

if __name__ == "__main__":
    main()
