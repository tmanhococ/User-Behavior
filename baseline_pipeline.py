"""
=============================================================================
Baseline Pipeline — Multi-Output Classification
=============================================================================
Two approaches:
  1. XGBoost   + TF-IDF / statistical features  (tabular)
  2. LSTM      + Embedding                        (sequence, PyTorch)

Data-leakage rules:
  • TF-IDF / token-to-idx are fit ONLY on train.
  • Val & test are transform-only.

Author : Baseline Generator
Date   : 2026-02-21
=============================================================================
"""

from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.multioutput import MultiOutputClassifier
from xgboost import XGBClassifier

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

# ─────────────────────────── Global Config ──────────────────────────────────

RANDOM_SEED: int = 42
DATA_DIR: Path = Path("Host_data")
PREDICT_DIR: Path = DATA_DIR / "predict"
WEIGHTS_DIR: Path = DATA_DIR / "predict"  # Lưu model weights cùng thư mục predict
FEATURE_COLS: List[str] = [f"feature_{i}" for i in range(1, 21)]
LABEL_COLS: List[str] = [f"attr_{i}" for i in range(1, 7)]

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ════════════════════════════════════════════════════════════════════════════
# 1. DATA I/O
# ════════════════════════════════════════════════════════════════════════════


@dataclass
class RawData:
    """Container holding all raw dataframes."""
    X_train: pd.DataFrame
    Y_train: pd.DataFrame
    X_val: pd.DataFrame
    Y_val: pd.DataFrame
    X_test: pd.DataFrame


def load_data(data_dir: Path = DATA_DIR) -> RawData:
    """
    Đọc tất cả CSV từ thư mục data.
    Returns RawData với Y đã ép kiểu uint16.
    """
    print("[INFO] Loading data ...")
    X_train = pd.read_csv(data_dir / "X_train.csv")
    Y_train = pd.read_csv(data_dir / "Y_train.csv")
    X_val   = pd.read_csv(data_dir / "X_val.csv")
    Y_val   = pd.read_csv(data_dir / "Y_val.csv")
    X_test  = pd.read_csv(data_dir / "X_test.csv")

    # Ép kiểu label về uint16
    for col in LABEL_COLS:
        Y_train[col] = Y_train[col].astype(np.uint16)
        Y_val[col]   = Y_val[col].astype(np.uint16)

    print(f"       Train : {X_train.shape[0]:,} samples")
    print(f"       Val   : {X_val.shape[0]:,} samples")
    print(f"       Test  : {X_test.shape[0]:,} samples")
    return RawData(X_train, Y_train, X_val, Y_val, X_test)


def extract_sequences(df: pd.DataFrame) -> List[List[int]]:
    """
    Trích chuỗi hành động từ các cột feature_1..feature_20.
    Bỏ NaN → trả về list các list int (variable-length).
    """
    seqs: List[List[int]] = []
    arr = df[FEATURE_COLS].values  # (N, 20)
    for row in arr:
        seq = [int(v) for v in row if not np.isnan(v)]
        seqs.append(seq)
    return seqs


# ════════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING — XGBoost (Tabular)
# ════════════════════════════════════════════════════════════════════════════


class XGBoostFeatureExtractor:
    """
    Trích xuất đặc trưng tĩnh từ chuỗi hành động cho XGBoost.

    Đặc trưng:
      • Statistical: length, n_unique, max, min, mean, std, first, last
      • TF-IDF:      top-100 unigram features (fit CHỈ trên train)
    """

    def __init__(self, max_tfidf_features: int = 100) -> None:
        self.max_tfidf_features = max_tfidf_features
        self.tfidf: Optional[TfidfVectorizer] = None

    # ── Statistical features ──────────────────────────────────────────────

    @staticmethod
    def _stat_features(seqs: List[List[int]]) -> np.ndarray:
        """Tính 8 đặc trưng thống kê cho mỗi chuỗi."""
        feats = []
        for seq in seqs:
            arr = np.array(seq, dtype=np.float32)
            feats.append([
                len(arr),                    # seq_length
                len(set(seq)),               # n_unique_actions
                arr.max(),                   # max_action_id
                arr.min(),                   # min_action_id
                arr.mean(),                  # mean_action_id
                arr.std(),                   # std_action_id
                arr[0],                      # first_action
                arr[-1],                     # last_action
            ])
        return np.array(feats, dtype=np.float32)

    # ── TF-IDF features ──────────────────────────────────────────────────

    @staticmethod
    def _seqs_to_strings(seqs: List[List[int]]) -> List[str]:
        """Chuyển chuỗi int → chuỗi string phân tách khoảng trắng (cho TF-IDF)."""
        return [" ".join(str(t) for t in seq) for seq in seqs]

    def fit_transform_train(self, seqs: List[List[int]]) -> np.ndarray:
        """
        Fit TF-IDF trên train, sau đó transform.
        ⚠ CHỈ gọi hàm này cho tập TRAIN.
        """
        print("[FE-XGB] Fitting TF-IDF on TRAIN only ...")
        strings = self._seqs_to_strings(seqs)
        self.tfidf = TfidfVectorizer(
            max_features=self.max_tfidf_features,
            analyzer="word",
            token_pattern=r"\b\d+\b",
        )
        tfidf_mat = self.tfidf.fit_transform(strings).toarray()  # fit + transform

        stat_mat = self._stat_features(seqs)
        combined = np.hstack([stat_mat, tfidf_mat])
        print(f"         → Feature matrix: {combined.shape}")
        return combined.astype(np.float32)

    def transform(self, seqs: List[List[int]]) -> np.ndarray:
        """
        Transform CHỈ (không fit) cho val/test.
        """
        assert self.tfidf is not None, "Must call fit_transform_train() first!"
        strings = self._seqs_to_strings(seqs)
        tfidf_mat = self.tfidf.transform(strings).toarray()  # transform only

        stat_mat = self._stat_features(seqs)
        combined = np.hstack([stat_mat, tfidf_mat])
        return combined.astype(np.float32)


# ════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING — LSTM (Sequence)
# ════════════════════════════════════════════════════════════════════════════


class LSTMFeatureExtractor:
    """
    Chuẩn bị dữ liệu chuỗi cho LSTM:
      • Build vocab (token → idx) CHỈ từ train
      • Pad / Truncate đến max_len
      • Token lạ (unseen) → <UNK> (idx=1), padding → 0
    """

    PAD_IDX: int = 0
    UNK_IDX: int = 1

    def __init__(self, max_len: int = 20) -> None:
        self.max_len = max_len
        self.token_to_idx: Dict[int, int] = {}
        self.vocab_size: int = 0

    def fit(self, seqs: List[List[int]]) -> "LSTMFeatureExtractor":
        """Build vocab từ tập train."""
        print("[FE-LSTM] Building vocab from TRAIN only ...")
        unique_tokens = set()
        for seq in seqs:
            unique_tokens.update(seq)

        # idx 0 = PAD, idx 1 = UNK, idx 2+ = actual tokens
        self.token_to_idx = {tok: idx + 2 for idx, tok in enumerate(sorted(unique_tokens))}
        self.vocab_size = len(self.token_to_idx) + 2  # +2 cho PAD & UNK
        print(f"         → Vocab size (incl PAD, UNK): {self.vocab_size}")
        return self

    def transform(self, seqs: List[List[int]]) -> np.ndarray:
        """
        Encode + Pad/Truncate sequences.
        Token không có trong vocab train → UNK_IDX.
        """
        encoded = np.full((len(seqs), self.max_len), self.PAD_IDX, dtype=np.int64)
        for i, seq in enumerate(seqs):
            # Truncate nếu dài hơn max_len
            truncated = seq[: self.max_len]
            for j, token in enumerate(truncated):
                encoded[i, j] = self.token_to_idx.get(token, self.UNK_IDX)
        return encoded


# ════════════════════════════════════════════════════════════════════════════
# 4. MODEL 1 — XGBoost (MultiOutputClassifier)
# ════════════════════════════════════════════════════════════════════════════


class XGBoostModel:
    """
    Wrapper cho XGBClassifier + MultiOutputClassifier.
    Mỗi cột label được xử lý như một bài toán phân loại độc lập.

    Lưu ý: XGBClassifier yêu cầu label bắt đầu từ 0 liên tục.
    → Ta shift labels: original_label - min_label_per_col khi fit,
      rồi shift ngược khi predict.
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.1,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.model: Optional[MultiOutputClassifier] = None
        self.label_offsets: Dict[int, int] = {}  # col_idx → min_value
        self.n_classes_per_col: Dict[int, int] = {}

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "XGBoostModel":
        """
        Fit trên train set.
        Y shape: (N, 6), dtype uint16.
        """
        print("\n[XGB] Training XGBoost MultiOutput ...")
        n_cols = Y.shape[1]

        # Shift labels → 0-based cho từng cột
        Y_shifted = np.zeros_like(Y, dtype=np.int32)
        for c in range(n_cols):
            self.label_offsets[c] = int(Y[:, c].min())
            Y_shifted[:, c] = Y[:, c].astype(np.int32) - self.label_offsets[c]
            self.n_classes_per_col[c] = int(Y_shifted[:, c].max()) + 1

        base_clf = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            objective="multi:softmax",
            tree_method="hist",
            random_state=RANDOM_SEED,
            verbosity=0,
            n_jobs=-1,
        )
        self.model = MultiOutputClassifier(base_clf, n_jobs=1)

        start = time.time()
        self.model.fit(X, Y_shifted)
        elapsed = time.time() - start
        print(f"       Training done in {elapsed:.1f}s")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict & shift labels ngược về giá trị gốc. Output dtype=uint16."""
        assert self.model is not None, "Model chưa được train!"
        preds = self.model.predict(X)  # (N, 6) int
        for c in range(preds.shape[1]):
            preds[:, c] = preds[:, c] + self.label_offsets[c]
        return preds.astype(np.uint16)


# ════════════════════════════════════════════════════════════════════════════
# 5. MODEL 2 — LSTM Multi-Task (PyTorch)
# ════════════════════════════════════════════════════════════════════════════


class MultiTaskLSTM(nn.Module):
    """
    Kiến trúc Multi-Task Learning:

       Input (seq of int)
           │
       ┌───▼───┐
       │Embedding│  (vocab_size, embed_dim, padding_idx=0)
       └───┬───┘
           │
       ┌───▼───┐
       │ BiLSTM │  (2 layers, dropout=0.3, bidirectional)
       └───┬───┘
           │  ← Lấy hidden state cuối (concat forward + backward)
           │
       ┌───▼───────────────────────────────┐
       │      Shared representation        │
       └──┬────┬────┬────┬────┬────┬───────┘
          │    │    │    │    │    │
         H1   H2   H3   H4   H5   H6   ← 6 Dense heads
         │    │    │    │    │    │
       softmax (tại inference)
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
        if num_classes_per_task is None:
            raise ValueError("Phải cung cấp num_classes_per_task (list 6 phần tử).")

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=0,
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)

        # 6 nhánh phân loại độc lập
        # hidden_dim * 2 vì bidirectional
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim * 2, n_cls) for n_cls in num_classes_per_task
        ])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Args:
            x: (batch, seq_len) — integer-encoded, padded sequences

        Returns:
            List of 6 tensors, each (batch, num_classes_i) — raw logits
        """
        emb = self.embedding(x)              # (B, L, embed_dim)
        lstm_out, (h_n, _) = self.lstm(emb)  # h_n: (num_layers*2, B, hidden)

        # Lấy hidden state từ layer cuối: forward + backward
        # h_n shape: (num_layers * num_directions, batch, hidden_dim)
        h_forward  = h_n[-2]  # forward  của layer cuối
        h_backward = h_n[-1]  # backward của layer cuối
        hidden = torch.cat([h_forward, h_backward], dim=1)  # (B, hidden*2)
        hidden = self.dropout(hidden)

        # Đưa qua 6 heads → 6 logit tensors
        logits = [head(hidden) for head in self.heads]
        return logits


class SequenceDataset(Dataset):
    """PyTorch Dataset cho chuỗi đã encode + pad."""

    def __init__(
        self,
        X: np.ndarray,
        Y: Optional[np.ndarray] = None,
        label_offsets: Optional[Dict[int, int]] = None,
    ) -> None:
        self.X = torch.from_numpy(X).long()
        self.has_labels = Y is not None
        if self.has_labels:
            # Shift labels → 0-based cho CrossEntropyLoss
            Y_shifted = Y.copy().astype(np.int64)
            if label_offsets:
                for c in range(Y.shape[1]):
                    Y_shifted[:, c] -= label_offsets[c]
            self.Y = torch.from_numpy(Y_shifted).long()

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        if self.has_labels:
            return self.X[idx], self.Y[idx]
        return self.X[idx]


class LSTMTrainer:
    """
    Huấn luyện và prediction cho MultiTaskLSTM.

    Loss: Tổng CrossEntropyLoss của 6 nhánh (mỗi nhánh là một bài toán
    phân loại multi-class độc lập). Tổng loss = sum(CE_i for i in 1..6).
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes_per_task: List[int],
        label_offsets: Dict[int, int],
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        lr: float = 1e-3,
        batch_size: int = 512,
        epochs: int = 20,
        patience: int = 5,
        weights_path: Optional[Path] = None,
    ) -> None:
        self.label_offsets = label_offsets
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.weights_path = weights_path

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[LSTM] Device: {self.device}")

        self.model = MultiTaskLSTM(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            num_classes_per_task=num_classes_per_task,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        # CrossEntropyLoss cho mỗi head (đã nhận logits, không cần softmax)
        self.criteria = [nn.CrossEntropyLoss() for _ in range(6)]

    def _compute_loss(
        self, logits: List[torch.Tensor], targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Tính tổng CrossEntropyLoss cho 6 nhánh.

        logits  : list of 6 tensors, each (B, num_classes_i)
        targets : (B, 6)  — 0-based class indices
        """
        total_loss = torch.tensor(0.0, device=self.device)
        for i, (logit, criterion) in enumerate(zip(logits, self.criteria)):
            total_loss += criterion(logit, targets[:, i])
        return total_loss

    def fit(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
    ) -> "LSTMTrainer":
        """Train với early stopping dựa trên val loss."""
        print(f"\n[LSTM] Training for max {self.epochs} epochs "
              f"(patience={self.patience}) ...")

        train_ds = SequenceDataset(X_train, Y_train, self.label_offsets)
        val_ds   = SequenceDataset(X_val, Y_val, self.label_offsets)
        train_dl = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)
        val_dl   = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        best_val_loss = float("inf")
        no_improve = 0
        best_state = None

        for epoch in range(1, self.epochs + 1):
            # ── Train ──
            self.model.train()
            train_loss_sum = 0.0
            for X_batch, Y_batch in train_dl:
                X_batch = X_batch.to(self.device)
                Y_batch = Y_batch.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = self._compute_loss(logits, Y_batch)
                loss.backward()
                self.optimizer.step()
                train_loss_sum += loss.item() * X_batch.size(0)

            train_loss = train_loss_sum / len(train_ds)

            # ── Validate ──
            self.model.eval()
            val_loss_sum = 0.0
            with torch.no_grad():
                for X_batch, Y_batch in val_dl:
                    X_batch = X_batch.to(self.device)
                    Y_batch = Y_batch.to(self.device)
                    logits = self.model(X_batch)
                    loss = self._compute_loss(logits, Y_batch)
                    val_loss_sum += loss.item() * X_batch.size(0)

            val_loss = val_loss_sum / len(val_ds)

            print(f"  Epoch {epoch:02d}/{self.epochs} — "
                  f"train_loss: {train_loss:.4f}  val_loss: {val_loss:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve = 0
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    print(f"  Early stopping at epoch {epoch}.")
                    break

        # Restore best weights
        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)
        print(f"  Best val_loss: {best_val_loss:.4f}")

        # ── Lưu weights ra file ──
        if self.weights_path is not None:
            self.weights_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "model_state_dict": self.model.state_dict(),
                "label_offsets": self.label_offsets,
                "vocab_size": self.model.embedding.num_embeddings,
                "embed_dim": self.model.embedding.embedding_dim,
                "hidden_dim": self.model.lstm.hidden_size,
                "num_layers": self.model.lstm.num_layers,
                "num_classes_per_task": [h.out_features for h in self.model.heads],
                "best_val_loss": best_val_loss,
            }, self.weights_path)
            print(f"  [SAVE] Weights saved → {self.weights_path}")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class indices, shift ngược về giá trị gốc.
        Output dtype = uint16.
        """
        self.model.eval()
        ds = SequenceDataset(X, Y=None)
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=False)

        all_preds: List[np.ndarray] = []
        with torch.no_grad():
            for batch in dl:
                X_batch = batch if isinstance(batch, torch.Tensor) else batch[0]
                X_batch = X_batch.to(self.device)
                logits = self.model(X_batch)
                # argmax trên mỗi head → predicted class (0-based)
                preds = [logit.argmax(dim=1).cpu().numpy() for logit in logits]
                preds = np.stack(preds, axis=1)  # (B, 6)
                all_preds.append(preds)

        preds = np.concatenate(all_preds, axis=0)  # (N, 6)

        # Shift ngược
        for c in range(preds.shape[1]):
            preds[:, c] += self.label_offsets[c]

        return preds.astype(np.uint16)


# ════════════════════════════════════════════════════════════════════════════
# 6. EVALUATION
# ════════════════════════════════════════════════════════════════════════════


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: List[str] = LABEL_COLS,
) -> Dict[str, float]:
    """
    Đánh giá tổng hợp trên 6 cột nhãn (đã ép kiểu uint16).

    Metrics:
      1. Macro F1-Score        : trung bình F1 của từng cột
      2. Avg Categorical Acc   : trung bình accuracy của từng cột
      3. Exact Match Ratio     : tỷ lệ mẫu đúng hoàn toàn 6/6
    """
    # Đảm bảo uint16
    y_true = y_true.astype(np.uint16)
    y_pred = y_pred.astype(np.uint16)

    assert y_true.shape == y_pred.shape, (
        f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
    )

    n_cols = y_true.shape[1]
    f1_scores = []
    acc_scores = []

    print("\n  ┌─────────────┬──────────────┬──────────────┐")
    print("  │  Column     │   F1-Score   │   Accuracy   │")
    print("  ├─────────────┼──────────────┼──────────────┤")

    for c in range(n_cols):
        f1 = f1_score(y_true[:, c], y_pred[:, c], average="weighted", zero_division=0)
        acc = accuracy_score(y_true[:, c], y_pred[:, c])
        f1_scores.append(f1)
        acc_scores.append(acc)
        name = label_names[c] if c < len(label_names) else f"col_{c}"
        print(f"  │  {name:<9} │   {f1:.6f}   │   {acc:.6f}   │")

    macro_f1 = float(np.mean(f1_scores))
    avg_acc  = float(np.mean(acc_scores))

    # Exact Match: tất cả 6 cột khớp hoàn toàn
    exact_match = float(np.mean(np.all(y_true == y_pred, axis=1)))

    print("  ├─────────────┼──────────────┼──────────────┤")
    print(f"  │  MACRO AVG  │   {macro_f1:.6f}   │   {avg_acc:.6f}   │")
    print("  └─────────────┴──────────────┴──────────────┘")
    print(f"  Exact Match Ratio (Subset Accuracy): {exact_match:.6f}")

    return {
        "macro_f1": macro_f1,
        "avg_categorical_accuracy": avg_acc,
        "exact_match_ratio": exact_match,
    }


# ════════════════════════════════════════════════════════════════════════════
# 7. SUBMISSION GENERATION
# ════════════════════════════════════════════════════════════════════════════


def generate_submission(
    userids: pd.Series,
    y_pred: np.ndarray,
    output_path: Path,
) -> None:
    """
    Tạo file submission theo format Kaggle:
      ID = {userid}_attr_{1..6}
      Label = predicted value (uint16)

    Mỗi userid tạo 6 dòng (trải phẳng attr_1 → attr_6).
    Thứ tự user giữ nguyên theo X_test.
    """
    y_pred = y_pred.astype(np.uint16)
    rows: List[Dict[str, object]] = []
    for i, uid in enumerate(userids):
        for attr_idx in range(1, 7):
            rows.append({
                "ID": f"{uid}_attr_{attr_idx}",
                "Label": int(y_pred[i, attr_idx - 1]),
            })

    sub_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(output_path, index=False)
    print(f"[SUBMIT] Saved {len(sub_df):,} rows → {output_path}")


# ════════════════════════════════════════════════════════════════════════════
# 8. MAIN ORCHESTRATOR
# ════════════════════════════════════════════════════════════════════════════


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Baseline ML Pipeline")
    parser.add_argument("--lstm-only", action="store_true",
                        help="Skip XGBoost, run only LSTM pipeline")
    args = parser.parse_args()

    # ── 1. Load data ──
    data = load_data()

    seqs_train = extract_sequences(data.X_train)
    seqs_val   = extract_sequences(data.X_val)
    seqs_test  = extract_sequences(data.X_test)

    Y_train = data.Y_train[LABEL_COLS].values.astype(np.uint16)
    Y_val   = data.Y_val[LABEL_COLS].values.astype(np.uint16)
    test_userids = data.X_test["userid"]

    # ══════════════════════════════════════════════════════════════════════
    # PIPELINE A — XGBoost
    # ══════════════════════════════════════════════════════════════════════
    if not args.lstm_only:
        print("\n" + "=" * 70)
        print("  PIPELINE A — XGBoost + TF-IDF")
        print("=" * 70)

        xgb_fe = XGBoostFeatureExtractor(max_tfidf_features=100)
        X_train_xgb = xgb_fe.fit_transform_train(seqs_train)   # fit + transform
        X_val_xgb   = xgb_fe.transform(seqs_val)                # transform only
        X_test_xgb  = xgb_fe.transform(seqs_test)               # transform only

        xgb_model = XGBoostModel(n_estimators=300, max_depth=6, learning_rate=0.1)
        xgb_model.fit(X_train_xgb, Y_train)

        # Đánh giá trên Validation
        y_pred_xgb_val = xgb_model.predict(X_val_xgb)
        print("\n[EVAL] XGBoost — Validation Set:")
        evaluate(Y_val, y_pred_xgb_val)

        # Predict test & tạo submission
        y_pred_xgb_test = xgb_model.predict(X_test_xgb)
        generate_submission(
            test_userids, y_pred_xgb_test,
            PREDICT_DIR / "xgb_d6_n300_lr01_tfidf100_submission.csv",
        )

    # ══════════════════════════════════════════════════════════════════════
    # PIPELINE B — LSTM (PyTorch)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("  PIPELINE B — BiLSTM Multi-Task (PyTorch)")
    print("=" * 70)

    lstm_fe = LSTMFeatureExtractor(max_len=20)
    lstm_fe.fit(seqs_train)                               # build vocab from train only
    X_train_lstm = lstm_fe.transform(seqs_train)
    X_val_lstm   = lstm_fe.transform(seqs_val)            # unseen tokens → UNK
    X_test_lstm  = lstm_fe.transform(seqs_test)

    # Tính num_classes và offsets cho mỗi cột label
    num_classes_per_task: List[int] = []
    label_offsets: Dict[int, int] = {}
    for c in range(6):
        min_val = int(Y_train[:, c].min())
        max_val = int(Y_train[:, c].max())
        label_offsets[c] = min_val
        num_classes_per_task.append(max_val - min_val + 1)
    print(f"[LSTM] Num classes per task: {num_classes_per_task}")
    print(f"       Label offsets: {label_offsets}")

    trainer = LSTMTrainer(
        vocab_size=lstm_fe.vocab_size,
        num_classes_per_task=num_classes_per_task,
        label_offsets=label_offsets,
        embed_dim=64,
        hidden_dim=128,
        num_layers=2,
        dropout=0.3,
        lr=1e-3,
        batch_size=512,
        epochs=20,
        patience=5,
        weights_path=WEIGHTS_DIR / "bilstm_e64_h128_l2_d03_best.pt",
    )
    trainer.fit(X_train_lstm, Y_train, X_val_lstm, Y_val)

    # Đánh giá trên Validation
    y_pred_lstm_val = trainer.predict(X_val_lstm)
    print("\n[EVAL] LSTM — Validation Set:")
    evaluate(Y_val, y_pred_lstm_val)

    # Predict test & tạo submission
    y_pred_lstm_test = trainer.predict(X_test_lstm)
    generate_submission(
        test_userids, y_pred_lstm_test,
        PREDICT_DIR / "bilstm_e64_h128_l2_d03_submission.csv",
    )

    print("\n" + "=" * 70)
    print("  ALL DONE ✓")
    print("=" * 70)


if __name__ == "__main__":
    main()
