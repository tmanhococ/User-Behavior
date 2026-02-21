# HAMIC — Multi-output Behavioral Attribute Prediction

Baseline pipeline cho bài toán dự đoán 6 thuộc tính hành vi độc lập của người dùng (Multi-output Classification) dựa trên chuỗi lịch sử hành động có độ dài biến thiên.

---

## ⚠️ Lưu ý về Dữ liệu (Data Notice)

Toàn bộ dữ liệu thô **không được commit** vào repository (đã thêm vào `.gitignore`):

```
/V1        ← Dữ liệu phiên bản 1 (xlsx)
/V2        ← Dữ liệu phiên bản 2 (xlsx)
/Host_data ← Dữ liệu cuộc thi chính thức (CSV + submission files)
```

Để chạy pipeline, bạn cần tự đặt dữ liệu vào đúng thư mục theo hướng dẫn bên dưới.

---

## 📁 Cấu trúc Thư mục

```
HAMIC_sample/
│
├── 📄 baseline_pipeline.py        ← Script ML pipeline chính (XGBoost + BiLSTM)
├── 📄 predict_v2.py               ← Script inference cho dữ liệu V2 (xlsx)
├── 📄 eda_red_flag_audit.py       ← EDA Audit Đợt 1: 4 bước kiểm tra data leakage
├── 📄 eda_advanced_audit.py       ← EDA Audit Đợt 2: 3 bước kiểm tra nâng cao
├── 📄 prepare_kaggle_data.py      ← Script chuẩn bị dữ liệu cho Kaggle
├── 📄 create_eda_notebook.py      ← Script tạo notebook EDA tự động
├── 📄 generate_mock_submissions.py ← Tạo submission giả để kiểm tra format
│
├── 📓 eda.ipynb                   ← Notebook EDA đã chạy (kết quả + biểu đồ)
├── 🖼️  eda_01_sequence_length.png  ← Biểu đồ phân bố độ dài chuỗi
├── 🖼️  eda_02_top20_tokens.png     ← Top 20 token phổ biến nhất
├── 🖼️  eda_03_label_dist_train.png ← Phân bố nhãn tập Train
├── 🖼️  eda_04_label_dist_val.png   ← Phân bố nhãn tập Val
├── 🖼️  eda_05_correlation.png      ← Ma trận tương quan (Cramér's V) 6 cột
│
├── 📁 validate/                   ← Công cụ đánh giá chính thức từ BTC
│   ├── validate.py                ← Script tính điểm (Exact Match, F1, ...)
│   ├── requirements.txt           ← Dependencies cho validate
│   ├── pre.xlsx / true.xlsx       ← File mẫu dự đoán / nhãn thật
│   └── README                    ← Hướng dẫn sử dụng validate
│
├── 📁 Host_data/           ← [GITIGNORED] Dữ liệu cuộc thi chính thức
│   ├── X_train.csv / Y_train.csv
│   ├── X_val.csv / Y_val.csv
│   ├── X_test.csv
│   ├── sample_submission.csv      ← Format submission Kaggle
│   ├── solution.csv               ← Đáp án (dùng để chấm điểm)
│   ├── predict/                   ← Output của pipeline
│   │   ├── xgb_d6_n300_lr01_tfidf100_submission.csv
│   │   ├── bilstm_e64_h128_l2_d03_submission.csv
│   │   └── bilstm_e64_h128_l2_d03_best.pt  ← Model weights
│   └── mock_submissions/
│
├── 📁 V1/              ← [GITIGNORED] Dữ liệu phiên bản 1 (xlsx, có header)
├── 📁 V2/              ← [GITIGNORED] Dữ liệu phiên bản 2 (xlsx, không header)
│   ├── x_train.xlsx / y_train.xlsx
│   ├── x_val.xlsx / y_val.xlsx
│   └── x_test.xlsx / y_test.xlsx
│
├── 📄 .gitignore
└── 📄 README.md
```

---

## 🧩 Bài toán

| | |
|--|--|
| **Task** | Multi-output Classification (6 cột độc lập) |
| **Input (X)** | Chuỗi Action ID có độ dài biến thiên (5–20 tokens), vocabulary ~195 tokens |
| **Output (Y)** | 6 cột: `attr_1..6` — cardinality: 12, 31, 99, 12, 31, 99 |
| **Metrics** | Exact Match Accuracy, Avg Categorical Accuracy, Macro F1 |
| **Mô hình** | XGBoost (tabular) + BiLSTM (sequence) |

---

## 📜 Mô tả Script

### `baseline_pipeline.py` — Pipeline chính

Script end-to-end chạy cả 2 mô hình:

**Luồng dữ liệu:**
```
CSV → extract_sequences() → Feature Engineering → Model → Evaluation → Submission CSV
```

**Pipeline A — XGBoost:**
- Feature: Statistical (length, min/max/mean/std, first/last action) + TF-IDF top-100 unigrams → ma trận (N, 108)
- Model: `MultiOutputClassifier(XGBClassifier)` — 6 head độc lập
- TF-IDF chỉ `fit` trên train, `transform` cho val/test ✅

**Pipeline B — BiLSTM (PyTorch):**
```
Embedding(197, 64) → BiLSTM(128×2, 2 layers, dropout=0.3) → 6 Dense Heads
```
- Vocab chỉ build từ train, token lạ → `UNK` ✅
- Loss: tổng 6 `CrossEntropyLoss` độc lập
- Early stopping (patience=5), lưu best weights

**Sử dụng:**
```bash
# Chạy cả 2 pipeline
python baseline_pipeline.py

# Chỉ chạy LSTM (bỏ qua XGBoost ~18 phút)
python baseline_pipeline.py --lstm-only
```

**Output:** Submission CSV và model weights lưu vào `Host_data/predict/`

---

### `predict_v2.py` — Inference trên V2 Test Set

Load trained LSTM weights và evaluate trên `V2/x_test.xlsx` / `V2/y_test.xlsx`.

```bash
python predict_v2.py
```

**Output mẫu:**
```
  Exact Match Accuracy     : 0.995833
  Avg F1 Score (mean)      : 0.999298
  mean(F1) * (1 - var(F1)) : 0.999297
```

> **Note:** Script tự rebuild `token_to_idx` từ `Host_data/X_train.csv` để đảm bảo nhất quán với quá trình training.

---

### `eda_red_flag_audit.py` — EDA Audit Đợt 1

Chẩn đoán 4 dấu hiệu Data Leakage phổ biến:

| Bước | Kiểm tra | Tiêu chí cảnh báo |
|------|----------|-------------------|
| 1 | Cân bằng nhãn | Lớp nào chiếm > 95%? |
| 2 | Magic Token Leakage | Last/First token → nhãn 100%? |
| 3 | Sequence Length Heuristics | Cùng độ dài → cùng output? |
| 4 | Cross-Set Overlap | Train/Val trùng > 40%? |

```bash
$env:PYTHONIOENCODING="utf-8"; python eda_red_flag_audit.py
```

**Kết quả trên dataset này:**  
🚨 **Bước 2**: 117 last token → attr_6 leak 100%, 22+4+4 first token leak attr_1/2/5

---

### `eda_advanced_audit.py` — EDA Audit Đợt 2

3 kiểm tra nâng cao:

| Bước | Kiểm tra | Tiêu chí cảnh báo |
|------|----------|-------------------|
| 5 | Token Inclusion Leakage | Token bất kỳ vị trí → nhãn 100%? |
| 6 | Label Collinearity | Cramér's V > 0.95 giữa 2 cột output? |
| 8 | Row Order Leakage | Decision Tree trên row_index > 50% acc? |

```bash
$env:PYTHONIOENCODING="utf-8"; python eda_advanced_audit.py
```

**Kết quả:** ✅ Tất cả sạch — Max Cramér's V = 0.30 (attr_1↔attr_4), không row sort, không token bất kỳ vị trí leak.

---

### `validate/validate.py` — Công cụ chấm điểm chính thức

Tính điểm dự đoán theo format chính thức của BTC:

```bash
pip install -r validate/requirements.txt

python validate/validate.py \
    --prediction_file validate/pre.xlsx \
    --label_file validate/true.xlsx
```

---

### `prepare_kaggle_data.py` — Chuẩn bị dữ liệu Kaggle

Xử lý nhiều file Excel đầu vào → sinh Train/Val/Test CSV theo format Kaggle, bao gồm:
- Sinh User ID tuần tự
- Stratified split theo user
- Format submission với `{userid}_attr_{i}`

```bash
python prepare_kaggle_data.py
```

---

## ⚡ Hướng dẫn Cài đặt & Chạy

### 1. Cài dependencies

```bash
pip install pandas numpy scikit-learn xgboost torch scipy openpyxl
```

### 2. Chuẩn bị dữ liệu

Đặt dữ liệu vào đúng thư mục (không có trong repo):

```
Host_data/
  X_train.csv, Y_train.csv
  X_val.csv, Y_val.csv
  X_test.csv
  sample_submission.csv

V2/
  x_train.xlsx, y_train.xlsx
  x_val.xlsx, y_val.xlsx
  x_test.xlsx, y_test.xlsx
```

### 3. Chạy EDA Audit (khuyến nghị trước)

```bash
# Đợt 1: Kiểm tra data leakage cơ bản
$env:PYTHONIOENCODING="utf-8"; python eda_red_flag_audit.py

# Đợt 2: Kiểm tra nâng cao
$env:PYTHONIOENCODING="utf-8"; python eda_advanced_audit.py
```

### 4. Train & Predict

```bash
# Train cả XGBoost + LSTM (~20-30 phút)
python baseline_pipeline.py

# Chỉ train LSTM (bỏ qua XGBoost)
python baseline_pipeline.py --lstm-only

# Inference + Evaluate trên V2 test
python predict_v2.py
```

### 5. Kiểm tra Submission

```bash
python validate/validate.py \
    --prediction_file <path_to_your_prediction.xlsx> \
    --label_file <path_to_true_labels.xlsx>
```

---

## 📊 Kết quả Baseline

| Model | Exact Match | Avg F1 | mean(F1)×(1-var(F1)) |
|-------|------------|--------|----------------------|
| **BiLSTM** (on V2 test) | **0.9958** | **0.9993** | **0.9993** |
| XGBoost (tabular) | — | — | — |

### Cấu hình BiLSTM tốt nhất:

| Hyperparameter | Giá trị |
|----------------|---------|
| Embedding dim | 64 |
| LSTM hidden | 128 (×2 bidirectional = 256) |
| LSTM layers | 2 |
| Dropout | 0.3 |
| Optimizer | Adam, lr=1e-3 |
| Batch size | 512 |
| Epochs | 20 (best val_loss = 0.0157) |

---

## 🔍 Phát hiện quan trọng từ EDA Audit

> **Nguyên nhân acc 99.9%:** Last token của chuỗi Input **tiết lộ 100%** nhãn `attr_6` (117 tokens), và First token tiết lộ 100% nhãn `attr_1/2/5`. Đây là lỗi logic khi trích xuất dữ liệu từ database — action cuối cùng vô tình chính là action mà Output đang cố dự đoán.
>
> **Fix:** Cắt bỏ first token và last token khỏi toàn bộ Input sequences.
