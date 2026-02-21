"""
=============================================================================
🚨 CHIẾN DỊCH EDA KHẨN CẤP — ĐỢT 2: ADVANCED AUDIT 🚨
=============================================================================
3 phép kiểm toán nâng cao:

  5. Token Inclusion Leakage    — Token bất kỳ → nhãn 100%?
  6. Label Collinearity          — 6 cột Output có thực sự độc lập?
  8. Row Order / Index Leakage   — Dữ liệu bị sort theo nhãn?

Tiếp nối eda_red_flag_audit.py (Bước 1-4).
=============================================================================
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Force UTF-8 output trên Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore

# ─────────────────────── ANSI Color Codes ───────────────────────────────────

class C:
    RED     = "\033[91m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    CYAN    = "\033[96m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RESET   = "\033[0m"

def red(t: str) -> str:
    return f"{C.BOLD}{C.RED}🚨 [RED FLAG] {t}{C.RESET}"

def warn(t: str) -> str:
    return f"{C.YELLOW}⚠️  [WARNING] {t}{C.RESET}"

def ok(t: str) -> str:
    return f"{C.GREEN}✅ [OK] {t}{C.RESET}"

def header(step: int, title: str) -> str:
    return (f"\n{C.BOLD}{C.CYAN}"
            f"{'═' * 70}\n"
            f"  VẤN ĐỀ {step}: {title}\n"
            f"{'═' * 70}{C.RESET}")


# ─────────────────────── Config ─────────────────────────────────────────────

DATA_DIR: Path = Path("Host_data")
FEATURE_COLS: List[str] = [f"feature_{i}" for i in range(1, 21)]
LABEL_COLS:   List[str] = [f"attr_{i}" for i in range(1, 7)]
MIN_TOKEN_FREQ: int = 50  # Chỉ xét token xuất hiện >= 50 lần


# ─────────────────────── Data Loading ───────────────────────────────────────

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    print(f"{C.BOLD}[DATA] Loading datasets ...{C.RESET}")
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    Y_train = pd.read_csv(DATA_DIR / "Y_train.csv")
    print(f"       X_train: {X_train.shape}, Y_train: {Y_train.shape}")
    return X_train, Y_train


def extract_sequences(df: pd.DataFrame) -> List[List[int]]:
    arr = df[FEATURE_COLS].values
    return [
        [int(v) for v in row if not np.isnan(v)]
        for row in arr
    ]


# =============================================================================
# VẤN ĐỀ 5: TOKEN INCLUSION LEAKAGE
# =============================================================================
# Ý tưởng:
#   Với mỗi token t, tìm tập samples S(t) = {i : t ∈ seq_i}.
#   Với mỗi cột label k, kiểm tra Y_train[S(t), k] có đồng nhất 1 giá trị?
#
# Tối ưu: thay vì loop token × sample, ta xây inverted index 1 lần
#          rồi dùng numpy vectorized ops cho mỗi token.
# =============================================================================

def step5_token_inclusion_leakage(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    min_freq: int = MIN_TOKEN_FREQ,
) -> int:
    """
    Quét: Sự XUẤT HIỆN (không quan tâm vị trí) của token t trong chuỗi
    có bảo kê 100% cho một nhãn cố định ở cột k nào không?

    Returns: Số lượng red flags.
    """
    print(header(5, "QUÉT LỖ HỔNG 'TỪ ĐIỂN ÁNH XẠ' (Token Inclusion Leakage)"))
    red_flags = 0

    seqs = extract_sequences(X_train)
    n_samples = len(seqs)
    Y = Y_train[LABEL_COLS].values.astype(np.int32)

    # ── Bước 1: Xây inverted index ──
    # token_to_rows[t] = set of row indices chứa token t
    print(f"\n  Xây inverted index (token → danh sách rows) ...")
    token_to_rows: Dict[int, List[int]] = {}
    for i, seq in enumerate(seqs):
        for tok in set(seq):  # set() để mỗi token chỉ đếm 1 lần/row
            if tok not in token_to_rows:
                token_to_rows[tok] = []
            token_to_rows[tok].append(i)

    # Lọc token có tần suất >= min_freq
    frequent_tokens = {
        tok: np.array(rows)
        for tok, rows in token_to_rows.items()
        if len(rows) >= min_freq
    }
    print(f"  Tổng unique tokens: {len(token_to_rows):,}")
    print(f"  Tokens có freq >= {min_freq}: {len(frequent_tokens):,}")

    # ── Bước 2: Kiểm tra từng token × từng cột ──
    print(f"\n  Quét P(Y_k = c | token ∈ seq) cho {len(frequent_tokens)} tokens × 6 cols ...")

    leaks_per_col: Dict[str, List[Tuple[int, int, int, float]]] = {
        col: [] for col in LABEL_COLS
    }

    for tok, row_idx in frequent_tokens.items():
        labels_subset = Y[row_idx]  # (n_tok, 6)
        n_tok = len(row_idx)

        for k, col in enumerate(LABEL_COLS):
            col_vals = labels_subset[:, k]
            unique_vals = np.unique(col_vals)

            if len(unique_vals) == 1:
                # Token này → 1 nhãn duy nhất cho cột k
                leaks_per_col[col].append(
                    (tok, int(unique_vals[0]), n_tok, 1.0)
                )
            else:
                # Kiểm tra nhãn chiếm tỷ lệ cao nhất
                counts = np.bincount(col_vals)
                max_count = counts.max()
                max_prob = max_count / n_tok
                if max_prob >= 0.99 and n_tok >= 100:
                    dominant_label = int(counts.argmax())
                    leaks_per_col[col].append(
                        (tok, dominant_label, n_tok, max_prob)
                    )

    # ── Bước 3: In kết quả ──
    for col in LABEL_COLS:
        leaks = leaks_per_col[col]
        perfect = [l for l in leaks if l[3] >= 0.999]
        near    = [l for l in leaks if 0.99 <= l[3] < 0.999]

        if perfect:
            # Tính tổng samples bị ảnh hưởng (tránh đếm trùng)
            affected_rows = set()
            for tok, _, _, _ in perfect:
                affected_rows.update(frequent_tokens[tok].tolist())
            pct_affected = len(affected_rows) / n_samples

            print(f"\n    {red(f'{col}: {len(perfect)} token(s) leak 100%, '
                  f'ảnh hưởng {len(affected_rows):,} rows ({pct_affected:.1%})')}")

            # In top 5 token nguy hiểm nhất (theo số lượng sample)
            for tok, lbl, n, p in sorted(perfect, key=lambda x: -x[2])[:5]:
                print(f"       token {tok:>6} → nhãn {lbl:>3} "
                      f"(P={p:.4f}, n={n:,})")
            if len(perfect) > 5:
                print(f"       ... và {len(perfect)-5} token(s) nữa.")
            red_flags += 1
        elif near:
            print(f"\n    {warn(f'{col}: {len(near)} token(s) có P ∈ [0.99, 1.0) — gần leak.')}")
        else:
            print(f"\n    {ok(f'{col}: Không token nào bảo kê nhãn 100%.')}")

    # ── Tổng kết bước 5 ──
    total_leak_tokens = sum(len([l for l in v if l[3] >= 0.999])
                            for v in leaks_per_col.values())
    print(f"\n  {'─' * 50}")
    print(f"  Tổng: {total_leak_tokens} cặp (token, cột) bị leak 100%")

    return red_flags


# =============================================================================
# VẤN ĐỀ 6: LABEL COLLINEARITY (Cramer's V)
# =============================================================================
# Cramer's V đo mức liên kết (association) giữa 2 biến categorical.
#
#   V = sqrt(χ² / (n × min(r-1, c-1)))
#
# Trong đó:
#   χ² = chi-squared statistic từ contingency table
#   n   = tổng số quan sát
#   r,c = số hàng, cột của contingency table
#
# V ∈ [0, 1]: 0 = hoàn toàn độc lập, 1 = phụ thuộc hoàn toàn.
# =============================================================================

def cramers_v(col_a: np.ndarray, col_b: np.ndarray) -> float:
    """
    Tính Cramér's V giữa 2 biến categorical.
    Sử dụng bias correction của Bergsma & Wicher (2013).
    """
    ct = pd.crosstab(col_a, col_b)
    n = ct.values.sum()
    r, k = ct.shape

    if r <= 1 or k <= 1:
        return 0.0

    chi2 = chi2_contingency(ct, correction=False)[0]

    # Bias-corrected Cramér's V
    phi2 = chi2 / n
    phi2_corr = max(0, phi2 - (r - 1) * (k - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    denom = min(r_corr - 1, k_corr - 1)

    if denom <= 0:
        return 0.0

    return float(np.sqrt(phi2_corr / denom))


def step6_label_collinearity(
    Y_train: pd.DataFrame,
    threshold: float = 0.95,
) -> int:
    """
    Lập ma trận Cramér's V 6×6 cho 6 cột output.
    Cảnh báo nếu V > threshold (nghĩa là biết cột A → suy ra cột B).

    Returns: Số lượng red flags.
    """
    print(header(6, "KIỂM TRA 'SỰ GIẢ DỐI 6 THUỘC TÍNH ĐỘC LẬP' (Label Collinearity)"))
    red_flags = 0

    n_cols = len(LABEL_COLS)
    V_matrix = np.zeros((n_cols, n_cols))

    print(f"\n  Tính ma trận Cramér's V ({n_cols}×{n_cols}) ...")

    for i in range(n_cols):
        V_matrix[i, i] = 1.0  # Tự tương quan = 1
        for j in range(i + 1, n_cols):
            v = cramers_v(
                Y_train[LABEL_COLS[i]].values,
                Y_train[LABEL_COLS[j]].values,
            )
            V_matrix[i, j] = v
            V_matrix[j, i] = v

    # ── In ma trận ──
    print(f"\n  Ma trận Cramér's V:")
    print(f"  {'':>8}", end="")
    for col in LABEL_COLS:
        print(f" {col:>8}", end="")
    print()

    for i, col_i in enumerate(LABEL_COLS):
        print(f"  {col_i:>8}", end="")
        for j in range(n_cols):
            v = V_matrix[i, j]
            # Tô màu giá trị cao
            if i == j:
                val_str = f"{'1.000':>8}"
                print(f" {C.DIM}{val_str}{C.RESET}", end="")
            elif v > threshold:
                print(f" {C.BOLD}{C.RED}{v:>8.4f}{C.RESET}", end="")
            elif v > 0.70:
                print(f" {C.YELLOW}{v:>8.4f}{C.RESET}", end="")
            else:
                print(f" {v:>8.4f}", end="")
        print()

    # ── Kiểm tra cặp có V > threshold ──
    print(f"\n  Kiểm tra cặp có V > {threshold}:")
    high_pairs = []
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            if V_matrix[i, j] > threshold:
                high_pairs.append(
                    (LABEL_COLS[i], LABEL_COLS[j], V_matrix[i, j])
                )

    if high_pairs:
        for col_a, col_b, v in sorted(high_pairs, key=lambda x: -x[2]):
            print(f"    {red(f'{col_a} ↔ {col_b}: V = {v:.4f}')}")
            print(f"       → Bài toán Multi-output thực chất là ẢO ẢNH.")
            print(f"         Các nhãn đang phụ thuộc phân cấp vào nhau.")
        red_flags += len(high_pairs)
    else:
        print(f"    {ok(f'Không cặp nào có V > {threshold}.')}")

    # ── In thêm cặp V cao nhất (nếu chưa red flag) ──
    if not high_pairs:
        all_pairs = []
        for i in range(n_cols):
            for j in range(i + 1, n_cols):
                all_pairs.append((LABEL_COLS[i], LABEL_COLS[j], V_matrix[i, j]))
        all_pairs.sort(key=lambda x: -x[2])
        print(f"\n  Top-5 cặp có V cao nhất:")
        for col_a, col_b, v in all_pairs[:5]:
            print(f"    {col_a} ↔ {col_b}: V = {v:.4f}")

    return red_flags


# =============================================================================
# VẤN ĐỀ 8: ROW ORDER / INDEX LEAKAGE
# =============================================================================
# Ý tưởng:
#   Nếu dữ liệu bị sort theo nhãn trước khi export → vị trí dòng (index)
#   sẽ có khả năng dự đoán nhãn. Huấn luyện Decision Tree chỉ dùng 1 feature
#   = row index. Nếu accuracy > random baseline → data bị sort.
# =============================================================================

def step8_row_order_leakage(
    Y_train: pd.DataFrame,
    max_depth: int = 4,
) -> int:
    """
    Dùng row index (0..N-1) làm feature duy nhất → Decision Tree → predict Y.
    Cảnh báo nếu accuracy > random baseline + margin.

    Returns: Số lượng red flags.
    """
    print(header(8, "QUÉT RÒ RỈ THỨ TỰ DÒNG (Row Order / Index Leakage)"))
    red_flags = 0

    n = len(Y_train)
    X_idx = np.arange(n).reshape(-1, 1)  # Feature duy nhất = row index

    print(f"\n  Huấn luyện Decision Tree (max_depth={max_depth}) "
          f"chỉ dùng feature = row_index ...")
    print(f"  {'─' * 50}")

    for col in LABEL_COLS:
        y = Y_train[col].values
        n_classes = len(np.unique(y))

        # Random baseline: accuracy = max(class_freq)
        _, counts = np.unique(y, return_counts=True)
        random_baseline = counts.max() / n  # Majority class accuracy

        # Train decision tree
        dt = DecisionTreeClassifier(
            max_depth=max_depth,
            random_state=42,
        )
        dt.fit(X_idx, y)
        y_pred = dt.predict(X_idx)
        dt_acc = accuracy_score(y, y_pred)

        # Tính lift so với random
        lift = dt_acc - random_baseline

        # Autocorrelation: kiểm tra nhãn có tụ cụm theo vị trí không
        # Tính tỷ lệ: y[i] == y[i+1] (adjacent agreement)
        adjacent_agree = np.mean(y[:-1] == y[1:])
        random_agree = sum((c / n) ** 2 for c in counts)  # Expected nếu random

        # Cảnh báo
        if dt_acc > 0.50 and lift > 0.10:
            print(f"    {red(f'{col}: DT acc={dt_acc:.4f} vs random={random_baseline:.4f} '
                  f'(lift=+{lift:.4f})')}")
            print(f"       Adjacent agreement: {adjacent_agree:.4f} "
                  f"(random expected: {random_agree:.4f})")
            print(f"       → Dữ liệu bị SORT theo {col}! Nhãn tụ cụm theo vị trí dòng.")
            red_flags += 1
        elif lift > 0.05:
            print(f"    {warn(f'{col}: DT acc={dt_acc:.4f} vs random={random_baseline:.4f} '
                  f'(lift=+{lift:.4f}) — Có dấu hiệu sort nhẹ.')}")
        else:
            status = f"{col}: DT acc={dt_acc:.4f} vs random={random_baseline:.4f} (lift=+{lift:.4f})"
            print(f"    {ok(status)}")

    # ── Kiểm tra bổ sung: Adjacent agreement cho cả 6 output cùng lúc ──
    print(f"\n  {'─' * 50}")
    print(f"  Kiểm tra bổ sung: Cả 6 output cùng giống hệt dòng kế tiếp?")
    Y_all = Y_train[LABEL_COLS].values
    exact_adjacent = np.mean(np.all(Y_all[:-1] == Y_all[1:], axis=1))
    print(f"    P(row[i] ≡ row[i+1], cả 6 cột) = {exact_adjacent:.6f}")

    # Expected nếu random: tích xác suất independent
    expected = 1.0
    for col in LABEL_COLS:
        _, counts = np.unique(Y_train[col].values, return_counts=True)
        expected *= sum((c / n) ** 2 for c in counts)
    print(f"    Expected (random independent)    = {expected:.6f}")

    ratio = exact_adjacent / expected if expected > 0 else float("inf")
    if ratio > 5.0:
        print(f"    {red(f'Ratio = {ratio:.1f}x — Dữ liệu bị sort/cluster theo output!')}")
        red_flags += 1
    elif ratio > 2.0:
        print(f"    {warn(f'Ratio = {ratio:.1f}x — Có dấu hiệu tụ cụm.')}")
    else:
        print(f"    {ok(f'Ratio = {ratio:.1f}x — Thứ tự dòng ngẫu nhiên.')}")

    return red_flags


# =============================================================================
# TỔNG KẾT
# =============================================================================

def print_summary(flags: Dict[str, int]) -> None:
    total = sum(flags.values())

    print(f"\n\n{C.BOLD}{C.CYAN}{'═' * 70}")
    print(f"  📋 TỔNG KẾT ADVANCED AUDIT REPORT (ĐỢT 2)")
    print(f"{'═' * 70}{C.RESET}\n")

    for step_name, count in flags.items():
        icon = "🚨" if count > 0 else "✅"
        color = C.RED if count > 0 else C.GREEN
        print(f"  {icon} {C.BOLD}{color}{step_name}: "
              f"{count} red flag(s){C.RESET}")

    print(f"\n  {'─' * 50}")
    if total == 0:
        print(f"  {C.BOLD}{C.GREEN}KẾT LUẬN: Dữ liệu SẠCH ở 3 phép kiểm tra nâng cao.{C.RESET}")
    else:
        print(f"  {C.BOLD}{C.RED}KẾT LUẬN: Phát hiện {total} RED FLAG(s)!{C.RESET}")
        print(f"  ⚠️  CẦN SỬA DỮ LIỆU TRƯỚC KHI CÔNG BỐ ĐỀ THI. ⚠️")
        print()
        if flags.get("Vấn đề 5: Token Inclusion Leakage", 0) > 0:
            print(f"    5. Xóa / mã hóa lại các token đang đóng vai 'từ điển ánh xạ'")
        if flags.get("Vấn đề 6: Label Collinearity", 0) > 0:
            print(f"    6. Gộp các cột phụ thuộc hoặc loại bỏ cột dư thừa")
        if flags.get("Vấn đề 8: Row Order Leakage", 0) > 0:
            print(f"    8. Shuffle ngẫu nhiên toàn bộ dữ liệu trước khi xuất file")

    print(f"\n{'═' * 70}\n")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    X_train, Y_train = load_data()

    flags: Dict[str, int] = {}

    flags["Vấn đề 5: Token Inclusion Leakage"] = step5_token_inclusion_leakage(
        X_train, Y_train,
    )
    flags["Vấn đề 6: Label Collinearity"] = step6_label_collinearity(
        Y_train,
    )
    flags["Vấn đề 8: Row Order Leakage"] = step8_row_order_leakage(
        Y_train,
    )

    print_summary(flags)


if __name__ == "__main__":
    main()
