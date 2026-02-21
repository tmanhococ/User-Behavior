"""
Script to generate the EDA notebook (eda.ipynb) for the HAMIC competition.
Run this script once: python create_eda_notebook.py
Then open eda.ipynb in Jupyter/VS Code.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.10.0"
    }
}

cells = []

# ============================================================
# TITLE
# ============================================================
cells.append(nbf.v4.new_markdown_cell("""# 🔍 EDA & Preprocessing — HAMIC Competition

> **Nguyên tắc:** Tuyệt đối KHÔNG sử dụng tập Test. EDA thực hiện **lần lượt riêng biệt** trên Train và Val.

---
"""))

# ============================================================
# PART 0: IMPORTS
# ============================================================
cells.append(nbf.v4.new_markdown_cell("## Part 0: Imports & Configuration"))

cells.append(nbf.v4.new_code_cell("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings

warnings.filterwarnings('ignore')

# --- Plot settings ---
plt.rcParams.update({
    'figure.figsize': (12, 5),
    'figure.dpi': 120,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'font.size': 10,
})
sns.set_style("whitegrid")

# --- Paths ---
DATA_DIR = "."  # Thay đổi nếu cần
print("✅ Imports thành công!")
"""))

# ============================================================
# PART 1: DATA LOADING
# ============================================================
cells.append(nbf.v4.new_markdown_cell("""---
## Part 1: Data Loading & Cleaning

- Load chỉ 4 file: `x_train`, `y_train`, `x_val`, `y_val`
- Xử lý NaN → 0 (padding token), cast sang `int`
"""))

cells.append(nbf.v4.new_code_cell("""# ========================================
# 1.1 Load dữ liệu từ file .xlsx
# ========================================
print("⏳ Đang load dữ liệu...")

x_train = pd.read_excel(f"{DATA_DIR}/x_train.xlsx", header=None)
y_train = pd.read_excel(f"{DATA_DIR}/y_train.xlsx", header=None)
x_val   = pd.read_excel(f"{DATA_DIR}/x_val.xlsx", header=None)
y_val   = pd.read_excel(f"{DATA_DIR}/y_val.xlsx", header=None)

print("✅ Load xong!")
print(f"  x_train shape: {x_train.shape}")
print(f"  y_train shape: {y_train.shape}")
print(f"  x_val   shape: {x_val.shape}")
print(f"  y_val   shape: {y_val.shape}")
"""))

cells.append(nbf.v4.new_code_cell("""# ========================================
# 1.2 Kiểm tra dữ liệu thô
# ========================================
print("=" * 60)
print("📊 X_TRAIN — 5 dòng đầu tiên:")
print("=" * 60)
display(x_train.head())

print("\\n" + "=" * 60)
print("📊 Y_TRAIN — 5 dòng đầu tiên:")
print("=" * 60)
display(y_train.head())

print("\\n" + "=" * 60)
print("📊 X_VAL — 5 dòng đầu tiên:")
print("=" * 60)
display(x_val.head())

print("\\n" + "=" * 60)
print("📊 Y_VAL — 5 dòng đầu tiên:")
print("=" * 60)
display(y_val.head())
"""))

cells.append(nbf.v4.new_code_cell("""# ========================================
# 1.3 Kiểm tra NaN & thông tin cơ bản
# ========================================
print("🔎 Kiểm tra NaN:")
print(f"  x_train NaN count: {x_train.isna().sum().sum()}")
print(f"  y_train NaN count: {y_train.isna().sum().sum()}")
print(f"  x_val   NaN count: {x_val.isna().sum().sum()}")
print(f"  y_val   NaN count: {y_val.isna().sum().sum()}")

print("\\n📐 Kiểm tra dtypes:")
print(f"  x_train dtypes unique: {x_train.dtypes.unique()}")
print(f"  y_train dtypes unique: {y_train.dtypes.unique()}")
"""))

cells.append(nbf.v4.new_code_cell("""# ========================================
# 1.4 Xử lý NaN → 0 (Padding Token) & cast int
# ========================================
x_train_clean = x_train.fillna(0).astype(int)
x_val_clean   = x_val.fillna(0).astype(int)

# Y không nên có NaN, nhưng kiểm tra cho chắc
y_train_clean = y_train.fillna(0).astype(int)
y_val_clean   = y_val.fillna(0).astype(int)

# Đặt tên cột cho Y
label_cols = [f"Label_{i+1}" for i in range(y_train_clean.shape[1])]
y_train_clean.columns = label_cols
y_val_clean.columns   = label_cols

print("✅ Xử lý NaN và cast int hoàn tất!")
print(f"  x_train_clean shape: {x_train_clean.shape}, dtype: {x_train_clean.iloc[0,0].__class__.__name__}")
print(f"  x_val_clean   shape: {x_val_clean.shape}")
print(f"  y_train_clean columns: {list(y_train_clean.columns)}")
print(f"  y_val_clean   columns: {list(y_val_clean.columns)}")
"""))

# ============================================================
# PART 2: EDA
# ============================================================
cells.append(nbf.v4.new_markdown_cell("""---
## Part 2: Exploratory Data Analysis (EDA)

> Tất cả phân tích thực hiện **riêng biệt** cho Train và Val. Không gộp, không dùng Test.
"""))

# ----- 2.1 Sequence Length -----
cells.append(nbf.v4.new_markdown_cell("""### 2.1 Phân tích Chiều dài Chuỗi (Sequence Length Analysis)

Tính độ dài thực tế = số lượng token **khác 0** trên mỗi dòng.
Mục đích: Chọn `MAX_LEN` hợp lý cho Padding/Truncating.
"""))

cells.append(nbf.v4.new_code_cell("""def compute_sequence_lengths(X_df):
    \"\"\"Tính độ dài thực tế (số token != 0) cho mỗi dòng.\"\"\"
    X_np = X_df.values
    lengths = (X_np != 0).sum(axis=1)
    return lengths


def print_length_stats(lengths, dataset_name):
    \"\"\"In các chỉ số thống kê về chiều dài chuỗi.\"\"\"
    print(f"📏 Thống kê chiều dài chuỗi — {dataset_name}:")
    print(f"   Min:             {np.min(lengths)}")
    print(f"   Max:             {np.max(lengths)}")
    print(f"   Mean:            {np.mean(lengths):.2f}")
    print(f"   Median:          {np.median(lengths):.2f}")
    print(f"   Std:             {np.std(lengths):.2f}")
    print(f"   95th Percentile: {np.percentile(lengths, 95):.0f}")
    print(f"   99th Percentile: {np.percentile(lengths, 99):.0f}")
    print()


# --- Tính cho Train ---
train_lengths = compute_sequence_lengths(x_train_clean)
print_length_stats(train_lengths, "TRAIN")

# --- Tính cho Val ---
val_lengths = compute_sequence_lengths(x_val_clean)
print_length_stats(val_lengths, "VAL")
"""))

cells.append(nbf.v4.new_code_cell("""# --- Vẽ Histogram phân phối chiều dài chuỗi ---
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

axes[0].hist(train_lengths, bins=50, color='#2196F3', edgecolor='white', alpha=0.85)
axes[0].axvline(np.percentile(train_lengths, 95), color='red', linestyle='--', linewidth=2,
                label=f"P95 = {np.percentile(train_lengths, 95):.0f}")
axes[0].axvline(np.mean(train_lengths), color='orange', linestyle='--', linewidth=2,
                label=f"Mean = {np.mean(train_lengths):.0f}")
axes[0].set_title("📊 Phân phối Chiều dài Chuỗi — TRAIN")
axes[0].set_xlabel("Sequence Length")
axes[0].set_ylabel("Count")
axes[0].legend()

axes[1].hist(val_lengths, bins=50, color='#4CAF50', edgecolor='white', alpha=0.85)
axes[1].axvline(np.percentile(val_lengths, 95), color='red', linestyle='--', linewidth=2,
                label=f"P95 = {np.percentile(val_lengths, 95):.0f}")
axes[1].axvline(np.mean(val_lengths), color='orange', linestyle='--', linewidth=2,
                label=f"Mean = {np.mean(val_lengths):.0f}")
axes[1].set_title("📊 Phân phối Chiều dài Chuỗi — VAL")
axes[1].set_xlabel("Sequence Length")
axes[1].set_ylabel("Count")
axes[1].legend()

plt.tight_layout()
plt.savefig("eda_01_sequence_length.png", bbox_inches='tight')
plt.show()
print("💾 Saved: eda_01_sequence_length.png")
"""))

# ----- 2.2 Vocabulary -----
cells.append(nbf.v4.new_markdown_cell("""### 2.2 Phân tích Từ vựng (Vocabulary Analysis)

Flatten toàn bộ ma trận Input để phân tích Token ID.
Mục đích: Xác định `Vocab Size` và `Max Token ID` cho Embedding Layer.
"""))

cells.append(nbf.v4.new_code_cell("""def analyze_vocabulary(X_df, dataset_name):
    \"\"\"Phân tích từ vựng (token IDs) trong dữ liệu Input.\"\"\"
    # Flatten và loại bỏ padding (0)
    all_tokens = X_df.values.flatten()
    non_zero_tokens = all_tokens[all_tokens != 0]
    
    vocab = set(non_zero_tokens)
    vocab_size = len(vocab)
    max_token_id = int(np.max(non_zero_tokens)) if len(non_zero_tokens) > 0 else 0
    min_token_id = int(np.min(non_zero_tokens)) if len(non_zero_tokens) > 0 else 0
    total_tokens = len(non_zero_tokens)
    
    print(f"📖 Vocabulary Analysis — {dataset_name}:")
    print(f"   Total tokens (non-zero): {total_tokens:,}")
    print(f"   Vocab Size (unique IDs):  {vocab_size:,}")
    print(f"   Min Token ID:             {min_token_id}")
    print(f"   Max Token ID:             {max_token_id}")
    print(f"   → Embedding input_dim cần >= {max_token_id + 1}")
    print()
    
    # Đếm tần suất
    counter = Counter(non_zero_tokens)
    return counter


# --- Train ---
train_token_counter = analyze_vocabulary(x_train_clean, "TRAIN")

# --- Val ---
val_token_counter = analyze_vocabulary(x_val_clean, "VAL")
"""))

cells.append(nbf.v4.new_code_cell("""# --- Vẽ Top 20 Token xuất hiện nhiều nhất ---
fig, axes = plt.subplots(1, 2, figsize=(18, 6))

for ax, counter, name, color in [
    (axes[0], train_token_counter, "TRAIN", '#FF7043'),
    (axes[1], val_token_counter, "VAL", '#AB47BC'),
]:
    top20 = counter.most_common(20)
    tokens, counts = zip(*top20)
    tokens_str = [str(t) for t in tokens]
    
    bars = ax.barh(tokens_str[::-1], counts[::-1], color=color, edgecolor='white')
    ax.set_title(f"🏆 Top 20 Token phổ biến nhất — {name}")
    ax.set_xlabel("Frequency")
    ax.set_ylabel("Token ID")
    
    # Annotate giá trị
    for bar, count in zip(bars, counts[::-1]):
        ax.text(bar.get_width() + max(counts)*0.01, bar.get_y() + bar.get_height()/2,
                f'{count:,}', va='center', fontsize=8)

plt.tight_layout()
plt.savefig("eda_02_top20_tokens.png", bbox_inches='tight')
plt.show()
print("💾 Saved: eda_02_top20_tokens.png")
"""))

# ----- 2.3 Label Distribution -----
cells.append(nbf.v4.new_markdown_cell("""### 2.3 Phân tích Output (Label Distribution)

Vẽ Countplot cho 6 cột Output, kiểm tra **Class Imbalance**.
Đếm số class duy nhất mỗi cột.
"""))

cells.append(nbf.v4.new_code_cell("""def print_label_info(y_df, dataset_name):
    \"\"\"In thông tin về phân phối label.\"\"\"
    print(f"🏷️  Label Info — {dataset_name}:")
    for col in y_df.columns:
        n_unique = y_df[col].nunique()
        min_val = y_df[col].min()
        max_val = y_df[col].max()
        print(f"   {col}: {n_unique} classes unique, range [{min_val}, {max_val}]")
    print()


print_label_info(y_train_clean, "TRAIN")
print_label_info(y_val_clean, "VAL")
"""))

cells.append(nbf.v4.new_code_cell("""# --- Countplot cho TRAIN ---
fig, axes = plt.subplots(2, 3, figsize=(20, 10))
fig.suptitle("📊 Label Distribution — TRAIN", fontsize=16, fontweight='bold')

for idx, col in enumerate(label_cols):
    ax = axes[idx // 3, idx % 3]
    value_counts = y_train_clean[col].value_counts().sort_index()
    ax.bar(value_counts.index, value_counts.values, color='#42A5F5', edgecolor='white', width=1.0)
    ax.set_title(f"{col} ({y_train_clean[col].nunique()} classes)")
    ax.set_xlabel("Class ID")
    ax.set_ylabel("Count")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("eda_03_label_dist_train.png", bbox_inches='tight')
plt.show()
print("💾 Saved: eda_03_label_dist_train.png")
"""))

cells.append(nbf.v4.new_code_cell("""# --- Countplot cho VAL ---
fig, axes = plt.subplots(2, 3, figsize=(20, 10))
fig.suptitle("📊 Label Distribution — VAL", fontsize=16, fontweight='bold')

for idx, col in enumerate(label_cols):
    ax = axes[idx // 3, idx % 3]
    value_counts = y_val_clean[col].value_counts().sort_index()
    ax.bar(value_counts.index, value_counts.values, color='#66BB6A', edgecolor='white', width=1.0)
    ax.set_title(f"{col} ({y_val_clean[col].nunique()} classes)")
    ax.set_xlabel("Class ID")
    ax.set_ylabel("Count")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("eda_04_label_dist_val.png", bbox_inches='tight')
plt.show()
print("💾 Saved: eda_04_label_dist_val.png")
"""))

# ----- 2.4 Correlation -----
cells.append(nbf.v4.new_markdown_cell("""### 2.4 Phân tích Tương quan (Correlation Analysis)

Heatmap tương quan **Spearman** giữa 6 cột Label.
Mục đích: Xem các hành vi có phụ thuộc nhau không → quyết định dùng **Multi-task Learning** hay không.
"""))

cells.append(nbf.v4.new_code_cell("""# --- Spearman Correlation Heatmap ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for ax, y_df, name in [
    (axes[0], y_train_clean, "TRAIN"),
    (axes[1], y_val_clean, "VAL"),
]:
    corr = y_df.corr(method='spearman')
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    sns.heatmap(corr, mask=mask, annot=True, fmt=".3f", cmap='RdYlBu_r',
                vmin=-1, vmax=1, center=0,
                square=True, linewidths=0.5, ax=ax,
                cbar_kws={"shrink": 0.8})
    ax.set_title(f"🔥 Spearman Correlation — {name}")

plt.tight_layout()
plt.savefig("eda_05_correlation.png", bbox_inches='tight')
plt.show()
print("💾 Saved: eda_05_correlation.png")
"""))

# ============================================================
# PART 2.5: SUMMARY
# ============================================================
cells.append(nbf.v4.new_markdown_cell("""### 2.5 Tổng kết EDA"""))

cells.append(nbf.v4.new_code_cell("""# ========================================
# Tổng kết các thông số quan trọng
# ========================================
train_p95 = int(np.percentile(train_lengths, 95))
train_vocab = set(x_train_clean.values.flatten())
train_vocab.discard(0)

print("=" * 60)
print("📋 TỔNG KẾT EDA")
print("=" * 60)
print(f"  Số mẫu Train:     {x_train_clean.shape[0]}")
print(f"  Số mẫu Val:       {x_val_clean.shape[0]}")
print(f"  Max seq length (cols): {x_train_clean.shape[1]}")
print(f"  Train P95 length:  {train_p95}")
print(f"  Vocab Size (Train): {len(train_vocab)}")
print(f"  Max Token ID (Train): {max(train_vocab)}")
print(f"  Số Labels:         {y_train_clean.shape[1]}")
print(f"  Label range:       [{y_train_clean.min().min()}, {y_train_clean.max().max()}]")
print("=" * 60)
print(f"\\n🎯 Đề xuất MAX_LEN = {train_p95} (P95 của Train)")
print(f"🎯 Đề xuất Embedding input_dim = {max(train_vocab) + 1}")
print(f"🎯 Đề xuất Label shift: 1..99 → 0..98 (cho CrossEntropyLoss)")
"""))

# ============================================================
# PART 3: PREPROCESSING
# ============================================================
cells.append(nbf.v4.new_markdown_cell("""---
## Part 3: Preprocessing Strategy

Hàm `preprocess_data` thực hiện:
1. **Padding/Truncating** — Đưa chuỗi về cùng độ dài `MAX_LEN` (P95 của Train)
2. **Label Encoding** — Shift labels từ `1..99` → `0..98`
"""))

cells.append(nbf.v4.new_code_cell("""def preprocess_sequences(X_df, max_len):
    \"\"\"
    Pad hoặc Truncate chuỗi Input về cùng độ dài max_len.
    
    - Truncation: Cắt bỏ các bước thời gian cuối nếu dài hơn max_len.
    - Padding: Thêm 0 (post-padding) nếu ngắn hơn max_len.
    
    Args:
        X_df: DataFrame chứa Input sequences.
        max_len: Độ dài cố định mong muốn.
    
    Returns:
        np.ndarray shape (n_samples, max_len), dtype int.
    \"\"\"
    X_np = X_df.values.astype(int)
    n_samples = X_np.shape[0]
    
    # Khởi tạo ma trận kết quả với padding = 0
    X_padded = np.zeros((n_samples, max_len), dtype=int)
    
    # Copy dữ liệu (truncate nếu cần)
    actual_len = min(X_np.shape[1], max_len)
    X_padded[:, :actual_len] = X_np[:, :actual_len]
    
    return X_padded


def preprocess_labels(Y_df):
    \"\"\"
    Shift labels từ 1..99 → 0..98.
    Phù hợp với CrossEntropyLoss / SparseCategoricalCrossentropy.
    
    Args:
        Y_df: DataFrame chứa labels.
    
    Returns:
        np.ndarray shape (n_samples, n_labels), dtype int.
    \"\"\"
    return (Y_df.values - 1).astype(int)


def preprocess_data(X_df, Y_df, max_len):
    \"\"\"
    Pipeline tiền xử lý hoàn chỉnh.
    
    Args:
        X_df: DataFrame Input sequences.
        Y_df: DataFrame Labels.
        max_len: Độ dài chuỗi cố định.
    
    Returns:
        X_processed: np.ndarray (n_samples, max_len)
        Y_processed: np.ndarray (n_samples, n_labels)
    \"\"\"
    X_processed = preprocess_sequences(X_df, max_len)
    Y_processed = preprocess_labels(Y_df)
    return X_processed, Y_processed


print("✅ Định nghĩa hàm preprocess thành công!")
"""))

cells.append(nbf.v4.new_code_cell("""# ========================================
# Áp dụng Preprocessing
# ========================================

# MAX_LEN lấy từ P95 của Train
MAX_LEN = int(np.percentile(train_lengths, 95))
print(f"📐 MAX_LEN = {MAX_LEN} (P95 của Train)")

# Tiền xử lý Train
X_train_processed, Y_train_processed = preprocess_data(x_train_clean, y_train_clean, MAX_LEN)
print(f"\\n✅ TRAIN processed:")
print(f"   X shape: {X_train_processed.shape}, dtype: {X_train_processed.dtype}")
print(f"   Y shape: {Y_train_processed.shape}, dtype: {Y_train_processed.dtype}")
print(f"   Y range: [{Y_train_processed.min()}, {Y_train_processed.max()}]")

# Tiền xử lý Val
X_val_processed, Y_val_processed = preprocess_data(x_val_clean, y_val_clean, MAX_LEN)
print(f"\\n✅ VAL processed:")
print(f"   X shape: {X_val_processed.shape}, dtype: {X_val_processed.dtype}")
print(f"   Y shape: {Y_val_processed.shape}, dtype: {Y_val_processed.dtype}")
print(f"   Y range: [{Y_val_processed.min()}, {Y_val_processed.max()}]")
"""))

cells.append(nbf.v4.new_code_cell("""# ========================================
# Kiểm tra nhanh kết quả preprocessing
# ========================================
print("🔍 Kiểm tra mẫu đầu tiên sau preprocessing:")
print(f"\\n  X_train[0] (first 20 tokens): {X_train_processed[0, :20]}")
print(f"  X_train[0] (last  20 tokens): {X_train_processed[0, -20:]}")
print(f"  Y_train[0]: {Y_train_processed[0]}")

# Kiểm tra Padding đúng chưa
original_len = train_lengths[0]
print(f"\\n  Original length of sample 0: {original_len}")
if original_len < MAX_LEN:
    # Kiểm tra phần padding phải là 0
    padded_region = X_train_processed[0, original_len:]
    assert np.all(padded_region == 0), "❌ Padding sai!"
    print(f"  ✅ Padding region (from {original_len} to {MAX_LEN}) = all zeros ✓")
else:
    print(f"  ✅ Sequence was truncated from {original_len} to {MAX_LEN}")

print("\\n🎉 Preprocessing hoàn tất! Dữ liệu sẵn sàng cho mô hình ML/DL.")
"""))

# ============================================================
# FINAL SUMMARY
# ============================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 📋 Kết luận & Gợi ý Kiến trúc

| Thông số | Giá trị |
|----------|---------|
| **MAX_LEN** | P95 của Train (xem ở trên) |
| **Vocab Size** | Kiểm tra ở phần 2.2 |
| **Embedding dim** | Max Token ID + 1 |
| **Số Output heads** | 6 (Multi-output) |
| **Mỗi head** | Multiclass Classification (0..98) |
| **Loss** | SparseCategoricalCrossentropy / CrossEntropyLoss |

### Gợi ý kiến trúc mô hình:
1. **Embedding Layer** → biểu diễn Token ID thành dense vector
2. **Sequence Model** (LSTM / GRU / Transformer) → học pattern chuỗi
3. **6 Dense heads** → mỗi head dự đoán 1 loại hành vi (99 classes)
4. Nếu correlation giữa labels cao → dùng **Multi-task Learning** chia sẻ backbone
"""))

nb.cells = cells

# Save notebook
import os
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eda.ipynb")
with open(output_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"✅ Notebook đã được tạo: {output_path}")
