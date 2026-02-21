"""
=============================================================================
🚨 CHIẾN DỊCH EDA KHẨN CẤP — RED FLAG REPORT 🚨
=============================================================================
Chẩn đoán Data Leakage / Trivial Rules trong dữ liệu Multi-output
Classification. Kiểm tra 4 bước:

  1. Extreme Imbalance Audit       — Nhãn nào chiếm >95%?
  2. Magic Token Leakage           — Token cuối tiết lộ nhãn 100%?
  3. Sequence Length Heuristics     — Độ dài chuỗi = đáp án?
  4. Cross-Set Overlap Check        — Train/Val trùng bao nhiêu %?

Author : Data Auditor
Date   : 2026-02-21
=============================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ─────────────────────── ANSI Color Codes ───────────────────────────────────

class Color:
    """ANSI escape codes cho output có màu trên terminal."""
    RED     = "\033[91m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    CYAN    = "\033[96m"
    BOLD    = "\033[1m"
    RESET   = "\033[0m"

def red(text: str) -> str:
    return f"{Color.BOLD}{Color.RED}🚨 [RED FLAG] {text}{Color.RESET}"

def warn(text: str) -> str:
    return f"{Color.YELLOW}⚠️  [WARNING] {text}{Color.RESET}"

def ok(text: str) -> str:
    return f"{Color.GREEN}✅ [OK] {text}{Color.RESET}"

def header(step: int, title: str) -> str:
    return (f"\n{Color.BOLD}{Color.CYAN}"
            f"{'═' * 70}\n"
            f"  BƯỚC {step}: {title}\n"
            f"{'═' * 70}{Color.RESET}")


# ─────────────────────── Config ─────────────────────────────────────────────

DATA_DIR: Path = Path("Host_data")
FEATURE_COLS: List[str] = [f"feature_{i}" for i in range(1, 21)]
LABEL_COLS:   List[str] = [f"attr_{i}" for i in range(1, 7)]


# ─────────────────────── Data Loading ───────────────────────────────────────

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Đọc X_train, Y_train, X_val, Y_val từ CSV."""
    print(f"{Color.BOLD}[DATA] Loading datasets ...{Color.RESET}")
    X_train = pd.read_csv(DATA_DIR / "X_train.csv")
    Y_train = pd.read_csv(DATA_DIR / "Y_train.csv")
    X_val   = pd.read_csv(DATA_DIR / "X_val.csv")
    Y_val   = pd.read_csv(DATA_DIR / "Y_val.csv")
    print(f"       X_train: {X_train.shape}, Y_train: {Y_train.shape}")
    print(f"       X_val  : {X_val.shape},   Y_val  : {Y_val.shape}")
    return X_train, Y_train, X_val, Y_val


def extract_sequences(df: pd.DataFrame) -> List[List[int]]:
    """Trích chuỗi action IDs, bỏ NaN."""
    arr = df[FEATURE_COLS].values
    seqs: List[List[int]] = []
    for row in arr:
        seq = [int(v) for v in row if not np.isnan(v)]
        seqs.append(seq)
    return seqs


# =============================================================================
# BƯỚC 1: CHẨN ĐOÁN MẤT CÂN BẰNG CỰC ĐOAN
# =============================================================================

def step1_extreme_imbalance_audit(
    Y_train: pd.DataFrame,
    Y_val: pd.DataFrame,
    threshold: float = 0.95,
) -> int:
    """
    Kiểm tra từng cột label: có lớp nào chiếm > threshold (95%) không?

    Returns:
        Số lượng red flags phát hiện.
    """
    print(header(1, "CHẨN ĐOÁN MẤT CÂN BẰNG CỰC ĐOAN (Extreme Imbalance)"))
    red_flags = 0

    for split_name, Y_df in [("TRAIN", Y_train), ("VAL", Y_val)]:
        print(f"\n  📊 Tập {Color.BOLD}{split_name}{Color.RESET}:")

        for col in LABEL_COLS:
            freqs = Y_df[col].value_counts(normalize=True)
            top_class = freqs.index[0]
            top_freq  = freqs.iloc[0]

            if top_freq > threshold:
                print(f"    {red(f'{col}: lớp {top_class} chiếm {top_freq:.2%} dữ liệu!')}")
                print(f"       → Gợi ý: Down-sample lớp {top_class} để ép phân phối "
                      f"về tối đa 70%-30%.")
                red_flags += 1
            else:
                # In top 3 lớp phổ biến nhất
                top3 = freqs.head(3)
                top3_str = ", ".join(
                    f"lớp {cls}={freq:.1%}" for cls, freq in top3.items()
                )
                print(f"    {ok(f'{col}: top-3 = [{top3_str}] — Phân phối hợp lý.')}")

    return red_flags


# =============================================================================
# BƯỚC 2: QUÉT RÒ RỈ KÝ HIỆU ĐẶC QUYỀN (Magic Token Leakage)
# =============================================================================

def step2_magic_token_leakage(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
    top_n_tokens: int = 20,
) -> int:
    """
    Trích last token của mỗi chuỗi input.
    Lập cross-tabulation với từng cột output.
    Cảnh báo nếu 1 token → 1 nhãn với xác suất 100%.

    Returns:
        Số lượng red flags phát hiện.
    """
    print(header(2, "QUÉT RÒ RỈ KÝ HIỆU ĐẶC QUYỀN (Magic Token Leakage)"))
    red_flags = 0

    # Trích last token: cột cuối cùng không phải NaN
    seqs = extract_sequences(X_train)
    last_tokens = pd.Series([seq[-1] for seq in seqs], name="last_token")
    print(f"\n  Số unique last tokens: {last_tokens.nunique()}")
    print(f"  Top-10 last tokens phổ biến nhất:")
    for tok, cnt in last_tokens.value_counts().head(10).items():
        print(f"    token {tok:>6}: {cnt:>6} lần ({cnt/len(last_tokens):.1%})")

    # Cross-tabulation với từng cột output
    print(f"\n  Kiểm tra cross-tab Last Token ↔ 6 Output columns:")

    for col in LABEL_COLS:
        # Tạo cross-tab: rows = last_token, cols = label values
        ct = pd.crosstab(last_tokens, Y_train[col], normalize="index")

        # Tìm token nào có 1 nhãn chiếm 100%
        perfect_leaks = []
        for token_val in ct.index:
            row = ct.loc[token_val]
            max_prob = row.max()
            if max_prob >= 0.999:  # ~100%
                dominant_label = row.idxmax()
                token_count = (last_tokens == token_val).sum()
                if token_count >= 10:  # Chỉ cảnh báo nếu đủ sample
                    perfect_leaks.append((token_val, dominant_label, max_prob, token_count))

        if perfect_leaks:
            print(f"\n    {red(f'{col}: Phát hiện {len(perfect_leaks)} Magic Token(s)!')}")
            for tok, lbl, prob, cnt in perfect_leaks[:5]:  # In tối đa 5
                print(f"       token {tok} → nhãn {lbl} "
                      f"với P={prob:.4f} (n={cnt} samples)")
            print(f"       → Gợi ý: CẮT BỎ (truncate) last token khỏi toàn bộ Input!")
            red_flags += 1
        else:
            # Kiểm tra token có conditional prob > 90%
            high_prob_count = 0
            for token_val in ct.index:
                if ct.loc[token_val].max() > 0.90:
                    high_prob_count += 1
            if high_prob_count > 0:
                print(f"    {warn(f'{col}: {high_prob_count} token(s) có P > 90% cho 1 nhãn.')}")
            else:
                print(f"    {ok(f'{col}: Không phát hiện magic token (max P < 90%).')}")

    # Kiểm tra thêm: first token
    print(f"\n  {'─' * 50}")
    print(f"  Kiểm tra bổ sung: FIRST TOKEN ↔ Output:")
    first_tokens = pd.Series([seq[0] for seq in seqs], name="first_token")

    for col in LABEL_COLS:
        ct = pd.crosstab(first_tokens, Y_train[col], normalize="index")
        leak_count = 0
        for token_val in ct.index:
            if ct.loc[token_val].max() >= 0.999:
                token_n = (first_tokens == token_val).sum()
                if token_n >= 10:
                    leak_count += 1

        if leak_count > 0:
            print(f"    {red(f'{col}: {leak_count} first-token(s) tiết lộ nhãn 100%!')}")
            red_flags += 1
        else:
            print(f"    {ok(f'{col}: First token không leak.')}")

    return red_flags


# =============================================================================
# BƯỚC 3: PHÂN TÍCH KÍCH THƯỚC CHUỖI
# =============================================================================

def step3_sequence_length_heuristics(
    X_train: pd.DataFrame,
    Y_train: pd.DataFrame,
) -> int:
    """
    Tính chiều dài chuỗi → groupby length → kiểm tra output distribution.
    Cảnh báo nếu mọi sample cùng length có cùng exact output.

    Returns:
        Số lượng red flags phát hiện.
    """
    print(header(3, "PHÂN TÍCH KÍCH THƯỚC CHUỖI (Sequence Length Heuristics)"))
    red_flags = 0

    # Tính seq length
    seqs = extract_sequences(X_train)
    lengths = pd.Series([len(seq) for seq in seqs], name="seq_length")

    print(f"\n  Phân bố chiều dài chuỗi:")
    print(f"    min={lengths.min()}, max={lengths.max()}, "
          f"mean={lengths.mean():.1f}, median={lengths.median():.0f}")
    print(f"    Phân bố:")
    for length, cnt in lengths.value_counts().sort_index().items():
        bar = "█" * min(50, int(cnt / len(lengths) * 200))
        print(f"      len={length:>2}: {cnt:>6} ({cnt/len(lengths):>5.1%}) {bar}")

    # Groupby length → kiểm tra output
    df_combined = pd.DataFrame({"seq_length": lengths})
    for col in LABEL_COLS:
        df_combined[col] = Y_train[col].values

    print(f"\n  Kiểm tra: 'Cùng seq_length → cùng output?'")

    for col in LABEL_COLS:
        # Với mỗi length group, kiểm tra có bao nhiêu unique labels
        grouped = df_combined.groupby("seq_length")[col]
        deterministic_lengths = []
        for length, group in grouped:
            if group.nunique() == 1 and len(group) >= 5:
                deterministic_lengths.append(
                    (length, group.iloc[0], len(group))
                )

        if deterministic_lengths:
            total_samples_affected = sum(n for _, _, n in deterministic_lengths)
            pct = total_samples_affected / len(lengths)
            if pct > 0.10:  # Hơn 10% bị ảnh hưởng
                print(f"    {red(f'{col}: {len(deterministic_lengths)} length(s) → '
                      f'1 nhãn cố định, ảnh hưởng {total_samples_affected} mẫu ({pct:.1%})!')}")
                for lg, lbl, n in deterministic_lengths[:5]:
                    print(f"       seq_length={lg} → luôn nhãn {lbl} "
                          f"({n} samples)")
                red_flags += 1
            else:
                print(f"    {warn(f'{col}: {len(deterministic_lengths)} length(s) '
                      f'deterministic nhưng chỉ {pct:.1%} dữ liệu.')}")
        else:
            print(f"    {ok(f'{col}: Không có length nào quyết định 100% nhãn.')}")

    # Kiểm tra thêm: cùng length → cùng TOÀN BỘ 6 output?
    print(f"\n  Kiểm tra mạnh: 'Cùng seq_length → cùng cả 6/6 output?'")
    df_combined["output_key"] = df_combined[LABEL_COLS].astype(str).agg("_".join, axis=1)
    for length, group in df_combined.groupby("seq_length"):
        if group["output_key"].nunique() == 1 and len(group) >= 5:
            sample_output = group[LABEL_COLS].iloc[0].tolist()
            print(f"    {red(f'seq_length={length}: TẤT CẢ {len(group)} samples '
                  f'có CÙNG output = {sample_output}')}")
            red_flags += 1

    if red_flags == 0:
        print(f"    {ok('Không có length nào quyết định toàn bộ 6 output.')}")

    return red_flags


# =============================================================================
# BƯỚC 4: ĐỐI CHIẾU GIAO THOA DỮ LIỆU (Cross-Set Overlap)
# =============================================================================

def step4_cross_set_overlap(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    Y_train: pd.DataFrame,
    Y_val: pd.DataFrame,
    overlap_threshold: float = 0.40,
) -> int:
    """
    Biến chuỗi Input thành string "tok1_tok2_tok3_...".
    Tính giao giữa train và val.
    Cảnh báo nếu trùng > threshold (40%).

    Returns:
        Số lượng red flags phát hiện.
    """
    print(header(4, "ĐỐI CHIẾU GIAO THOA DỮ LIỆU (Cross-Set Overlap)"))
    red_flags = 0

    # Biến sequences thành string keys
    def seqs_to_strings(df: pd.DataFrame) -> pd.Series:
        arr = df[FEATURE_COLS].values
        keys = []
        for row in arr:
            tokens = [str(int(v)) for v in row if not np.isnan(v)]
            keys.append("_".join(tokens))
        return pd.Series(keys)

    print(f"\n  Đang biến đổi sequences thành string keys ...")
    train_keys = seqs_to_strings(X_train)
    val_keys   = seqs_to_strings(X_val)

    train_set = set(train_keys)
    val_set   = set(val_keys)

    # ── Kiểm tra trùng INPUT ──
    overlap = train_set & val_set
    n_overlap = len(overlap)
    pct_of_val = n_overlap / len(val_set) if len(val_set) > 0 else 0
    pct_of_train = n_overlap / len(train_set) if len(train_set) > 0 else 0

    print(f"\n  Unique sequences: Train={len(train_set):,}, Val={len(val_set):,}")
    print(f"  Giao (Overlap)  : {n_overlap:,} unique sequences")
    print(f"  Tỷ lệ overlap   : {pct_of_val:.1%} of Val unique, "
          f"{pct_of_train:.1%} of Train unique")

    # Đếm số ROWS trùng (1 sequence có thể xuất hiện nhiều lần)
    val_rows_overlapping = val_keys.isin(overlap).sum()
    train_rows_overlapping = train_keys.isin(overlap).sum()
    pct_val_rows = val_rows_overlapping / len(val_keys)

    print(f"\n  Rows bị trùng   : Train={train_rows_overlapping:,}/{len(train_keys):,}, "
          f"Val={val_rows_overlapping:,}/{len(val_keys):,}")
    print(f"  Tỷ lệ rows trùng (Val): {pct_val_rows:.1%}")

    if pct_val_rows > overlap_threshold:
        print(f"\n  {red(f'Val có {pct_val_rows:.1%} rows trùng Input với Train!')}")
        print(f"       → Mô hình đạt điểm cao do HỌC THUỘC LÒNG (Memorization).")
        print(f"       → PHẢI XÓA các chuỗi trùng lặp khỏi Val/Test!")
        red_flags += 1
    elif pct_val_rows > 0.10:
        print(f"\n  {warn(f'Val có {pct_val_rows:.1%} rows trùng — mức cảnh giác.')}")
    else:
        print(f"\n  {ok(f'Overlap thấp ({pct_val_rows:.1%}) — chấp nhận được.')}")

    # ── Kiểm tra trùng cả INPUT + OUTPUT (exact row duplicate) ──
    print(f"\n  {'─' * 50}")
    print(f"  Kiểm tra nâng cao: Trùng cả INPUT lẫn OUTPUT?")

    train_full = pd.DataFrame({
        "input_key": train_keys,
    })
    for col in LABEL_COLS:
        train_full[col] = Y_train[col].values
    train_full["full_key"] = (
        train_full["input_key"] + "|" +
        train_full[LABEL_COLS].astype(str).agg("_".join, axis=1)
    )

    val_full = pd.DataFrame({
        "input_key": val_keys,
    })
    for col in LABEL_COLS:
        val_full[col] = Y_val[col].values
    val_full["full_key"] = (
        val_full["input_key"] + "|" +
        val_full[LABEL_COLS].astype(str).agg("_".join, axis=1)
    )

    full_overlap = set(train_full["full_key"]) & set(val_full["full_key"])
    val_full_overlap_rows = val_full["full_key"].isin(full_overlap).sum()
    pct_full = val_full_overlap_rows / len(val_full)

    print(f"  Trùng EXACT (Input+Output): "
          f"{val_full_overlap_rows:,}/{len(val_full):,} val rows ({pct_full:.1%})")

    if pct_full > overlap_threshold:
        print(f"  {red(f'{pct_full:.1%} val rows trùng HOÀN TOÀN (Input+Output) với Train!')}")
        print(f"       → Data Leakage CHẮC CHẮN. Mô hình chỉ cần memorize.")
        red_flags += 1
    elif pct_full > 0.10:
        print(f"  {warn(f'{pct_full:.1%} val rows trùng exact — cần xem xét.')}")
    else:
        print(f"  {ok(f'Trùng exact thấp ({pct_full:.1%}) — OK.')}")

    # ── Kiểm tra: cùng Input nhưng KHÁC Output? ──
    print(f"\n  {'─' * 50}")
    print(f"  Kiểm tra: Cùng Input nhưng KHÁC Output giữa Train/Val?")

    input_only_overlap = val_full[val_full["input_key"].isin(overlap)]
    if len(input_only_overlap) > 0:
        conflicting = 0
        for _, val_row in input_only_overlap.head(1000).iterrows():
            train_match = train_full[train_full["input_key"] == val_row["input_key"]]
            if len(train_match) > 0:
                train_outputs = train_match[LABEL_COLS].drop_duplicates()
                val_output = val_row[LABEL_COLS].values
                match_found = False
                for _, tr_out in train_outputs.iterrows():
                    if (tr_out.values == val_output).all():
                        match_found = True
                        break
                if not match_found:
                    conflicting += 1
        if conflicting > 0:
            print(f"  {warn(f'{conflicting} trường hợp: Cùng Input, KHÁC Output!')}")
            print(f"       → Data không nhất quán (noisy labels).")
        else:
            print(f"  {ok('Cùng Input → cùng Output. Dữ liệu nhất quán.')}")
    else:
        print(f"  {ok('Không có overlap Input để kiểm tra.')}")

    return red_flags


# =============================================================================
# TỔNG KẾT BÁO CÁO
# =============================================================================

def print_summary(flags: Dict[str, int]) -> None:
    """In bảng tổng kết Red Flag Report."""
    total = sum(flags.values())

    print(f"\n\n{Color.BOLD}{Color.CYAN}{'═' * 70}")
    print(f"  📋 TỔNG KẾT RED FLAG REPORT")
    print(f"{'═' * 70}{Color.RESET}\n")

    for step_name, count in flags.items():
        icon = "🚨" if count > 0 else "✅"
        color = Color.RED if count > 0 else Color.GREEN
        print(f"  {icon} {Color.BOLD}{color}{step_name}: "
              f"{count} red flag(s){Color.RESET}")

    print(f"\n  {'─' * 50}")
    if total == 0:
        print(f"  {Color.BOLD}{Color.GREEN}KẾT LUẬN: Dữ liệu SẠCH. "
              f"Không phát hiện data leakage.{Color.RESET}")
        print(f"  Mô hình đạt 99.9% có thể do bài toán thực sự dễ "
              f"(hoặc overfitting trên pattern hợp lệ).")
    else:
        print(f"  {Color.BOLD}{Color.RED}KẾT LUẬN: Phát hiện {total} RED FLAG(s)!{Color.RESET}")
        print(f"  ⚠️  CẦN SỬA DỮ LIỆU TRƯỚC KHI CÔNG BỐ ĐỀ THI. ⚠️")
        print(f"\n  Các hành động khuyến nghị:")
        if flags.get("Bước 1: Extreme Imbalance", 0) > 0:
            print(f"    1. Down-sample các lớp chiếm >95% về mức 70-30%")
        if flags.get("Bước 2: Magic Token Leakage", 0) > 0:
            print(f"    2. Cắt bỏ last token (và/hoặc first token) khỏi Input")
        if flags.get("Bước 3: Sequence Length", 0) > 0:
            print(f"    3. Xáo trộn / padding ngẫu nhiên để seq_length ≠ đáp án")
        if flags.get("Bước 4: Cross-Set Overlap", 0) > 0:
            print(f"    4. Loại bỏ chuỗi trùng lặp giữa Train/Val/Test")

    print(f"\n{'═' * 70}\n")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    X_train, Y_train, X_val, Y_val = load_data()

    flags: Dict[str, int] = {}

    flags["Bước 1: Extreme Imbalance"] = step1_extreme_imbalance_audit(
        Y_train, Y_val
    )
    flags["Bước 2: Magic Token Leakage"] = step2_magic_token_leakage(
        X_train, Y_train
    )
    flags["Bước 3: Sequence Length"] = step3_sequence_length_heuristics(
        X_train, Y_train
    )
    flags["Bước 4: Cross-Set Overlap"] = step4_cross_set_overlap(
        X_train, X_val, Y_train, Y_val
    )

    print_summary(flags)


if __name__ == "__main__":
    main()
