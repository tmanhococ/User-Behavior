"""
=============================================================================
Predict V2 — Load trained BiLSTM weights and evaluate on V2/x_test, y_test
=============================================================================
Workflow:
  1. Rebuild token_to_idx vocab from Host_data/X_train.csv (same as training)
  2. Load LSTM weights from Host_data/predict/bilstm_e64_h128_l2_d03_best.pt
  3. Read V2/x_test.xlsx (headerless, 20 feature cols, no userid)
  4. Read V2/y_test.xlsx (headerless, 6 label cols)
  5. Encode + pad sequences using the same vocab
  6. Predict with loaded model
  7. Print: Exact Match Accuracy, Avg F1, mean(F1) * (1 - var(F1))
=============================================================================
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# ─────────────────────── Config ─────────────────────────────────────────────

RANDOM_SEED: int = 42
TRAIN_CSV: Path = Path("Host_data/X_train.csv")
WEIGHTS_PATH: Path = Path("Host_data/predict/bilstm_e64_h128_l2_d03_best.pt")
V2_X_TEST: Path = Path("V2/x_test.xlsx")
V2_Y_TEST: Path = Path("V2/y_test.xlsx")
FEATURE_COLS: List[str] = [f"feature_{i}" for i in range(1, 21)]

PAD_IDX: int = 0
UNK_IDX: int = 1
MAX_LEN: int = 20
BATCH_SIZE: int = 512

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ─────────────────────── Model Definition ───────────────────────────────────
# (Phải khai báo lại kiến trúc giống hệt baseline_pipeline.py để load weights)

class MultiTaskLSTM(nn.Module):
    """
    Kiến trúc y hệt baseline_pipeline.py:
      Embedding → BiLSTM (2 layers) → 6 Dense heads
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes_per_task: List[int] = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim * 2, n_cls) for n_cls in num_classes_per_task
        ])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        emb = self.embedding(x)
        _, (h_n, _) = self.lstm(emb)
        h_forward = h_n[-2]
        h_backward = h_n[-1]
        hidden = torch.cat([h_forward, h_backward], dim=1)
        hidden = self.dropout(hidden)
        return [head(hidden) for head in self.heads]


# ─────────────────────── Helper Functions ───────────────────────────────────

def build_vocab_from_train(train_csv: Path) -> Dict[int, int]:
    """
    Xây dựng lại token_to_idx CHÍNH XÁC như lúc training.
    Đọc X_train.csv → lấy tất cả unique token → sort → assign idx.
    idx 0 = PAD, idx 1 = UNK, idx 2+ = sorted actual tokens.
    """
    print("[VOCAB] Rebuilding token_to_idx from training data ...")
    df = pd.read_csv(train_csv)
    arr = df[FEATURE_COLS].values
    # Lấy tất cả giá trị không NaN
    all_tokens = arr[~np.isnan(arr)].astype(int)
    unique_tokens = sorted(set(all_tokens.tolist()))
    token_to_idx = {tok: idx + 2 for idx, tok in enumerate(unique_tokens)}
    print(f"         Vocab size: {len(token_to_idx) + 2} "
          f"(incl PAD={PAD_IDX}, UNK={UNK_IDX})")
    return token_to_idx


def extract_and_encode_sequences(
    df: pd.DataFrame,
    token_to_idx: Dict[int, int],
    max_len: int = MAX_LEN,
) -> np.ndarray:
    """
    Đọc sequences từ DataFrame (headerless, 20 cột) → encode + pad.
    Token lạ (không trong vocab train) → UNK_IDX.
    """
    n_cols = df.shape[1]
    arr = df.values
    encoded = np.full((len(arr), max_len), PAD_IDX, dtype=np.int64)
    for i, row in enumerate(arr):
        for j in range(min(n_cols, max_len)):
            val = row[j]
            if pd.isna(val):
                break  # NaN = hết chuỗi
            token = int(val)
            encoded[i, j] = token_to_idx.get(token, UNK_IDX)
    return encoded


class SimpleDataset(Dataset):
    """Dataset wrapper cho prediction (không cần labels)."""
    def __init__(self, X: np.ndarray) -> None:
        self.X = torch.from_numpy(X).long()

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.X[idx]


def load_model(weights_path: Path) -> tuple:
    """
    Load checkpoint và khởi tạo model với đúng cấu hình.
    Returns: (model, label_offsets)
    """
    print(f"[MODEL] Loading weights from {weights_path} ...")
    ckpt = torch.load(weights_path, weights_only=False, map_location="cpu")

    model = MultiTaskLSTM(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_layers=ckpt["num_layers"],
        dropout=0.3,
        num_classes_per_task=ckpt["num_classes_per_task"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"         Loaded config: vocab={ckpt['vocab_size']}, "
          f"embed={ckpt['embed_dim']}, hidden={ckpt['hidden_dim']}, "
          f"layers={ckpt['num_layers']}")
    print(f"         Classes per task: {ckpt['num_classes_per_task']}")
    print(f"         Best val_loss: {ckpt['best_val_loss']:.6f}")

    return model, ckpt["label_offsets"]


def predict(
    model: nn.Module,
    X: np.ndarray,
    label_offsets: Dict[int, int],
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """
    Chạy inference trên X đã encode.
    Trả về predictions (N, 6) với dtype uint16, đã shift về giá trị gốc.
    """
    model.eval()
    ds = SimpleDataset(X)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)

    all_preds: List[np.ndarray] = []
    with torch.no_grad():
        for batch in dl:
            logits = model(batch)
            # argmax cho mỗi head → predicted 0-based class
            preds = [logit.argmax(dim=1).cpu().numpy() for logit in logits]
            preds = np.stack(preds, axis=1)  # (B, 6)
            all_preds.append(preds)

    preds = np.concatenate(all_preds, axis=0)  # (N, 6)

    # Shift ngược về giá trị gốc
    for c in range(preds.shape[1]):
        preds[:, c] += label_offsets[c]

    return preds.astype(np.uint16)


# ─────────────────────── Evaluation ─────────────────────────────────────────

def evaluate_and_print(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """
    In ra 3 chỉ số:
      1. Exact Match Accuracy (tỷ lệ mẫu đúng 6/6)
      2. Avg F1 Score (trung bình weighted F1 của 6 cột)
      3. mean(F1) * (1 - var(F1)) — penalized score
    """
    y_true = y_true.astype(np.uint16)
    y_pred = y_pred.astype(np.uint16)

    n_cols = y_true.shape[1]

    # ── Per-column metrics ──
    f1_scores: List[float] = []
    acc_scores: List[float] = []
    for c in range(n_cols):
        f1 = f1_score(y_true[:, c], y_pred[:, c], average="weighted", zero_division=0)
        acc = accuracy_score(y_true[:, c], y_pred[:, c])
        f1_scores.append(f1)
        acc_scores.append(acc)

    f1_arr = np.array(f1_scores)

    # ── Aggregate metrics ──
    exact_match = float(np.mean(np.all(y_true == y_pred, axis=1)))
    avg_f1 = float(np.mean(f1_arr))
    var_f1 = float(np.var(f1_arr))
    penalized_score = avg_f1 * (1.0 - var_f1)

    # ── Print results ──
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS — BiLSTM on V2/x_test")
    print("=" * 60)

    print("\n  Per-column breakdown:")
    print("  ┌─────────────┬──────────────┬──────────────┐")
    print("  │  Column     │   F1-Score   │   Accuracy   │")
    print("  ├─────────────┼──────────────┼──────────────┤")
    for c in range(n_cols):
        print(f"  │  attr_{c+1:<5} │   {f1_scores[c]:.6f}   │   {acc_scores[c]:.6f}   │")
    print("  └─────────────┴──────────────┴──────────────┘")

    print(f"\n  Exact Match Accuracy     : {exact_match:.6f}")
    print(f"  Avg F1 Score (mean)      : {avg_f1:.6f}")
    print(f"  Var(F1)                  : {var_f1:.6f}")
    print(f"  mean(F1) * (1 - var(F1)) : {penalized_score:.6f}")
    print("=" * 60)


# ─────────────────────── Main ───────────────────────────────────────────────

def main() -> None:
    # 1. Build vocab from train (phải dùng cùng train data lúc training)
    token_to_idx = build_vocab_from_train(TRAIN_CSV)

    # 2. Load trained LSTM model
    model, label_offsets = load_model(WEIGHTS_PATH)

    # 3. Đọc V2 test data (headerless xlsx)
    print(f"\n[DATA] Reading {V2_X_TEST} ...")
    x_test_df = pd.read_excel(V2_X_TEST, header=None)
    print(f"       x_test shape: {x_test_df.shape}")

    print(f"[DATA] Reading {V2_Y_TEST} ...")
    y_test_df = pd.read_excel(V2_Y_TEST, header=None)
    print(f"       y_test shape: {y_test_df.shape}")

    # 4. Encode sequences
    X_encoded = extract_and_encode_sequences(x_test_df, token_to_idx)
    y_true = y_test_df.values.astype(np.uint16)

    print(f"[DATA] Encoded X shape: {X_encoded.shape}")
    print(f"       y_true shape: {y_true.shape}")

    # 5. Predict
    print("\n[PREDICT] Running inference ...")
    y_pred = predict(model, X_encoded, label_offsets)
    print(f"          y_pred shape: {y_pred.shape}")

    # 6. Evaluate
    evaluate_and_print(y_true, y_pred)


if __name__ == "__main__":
    main()
