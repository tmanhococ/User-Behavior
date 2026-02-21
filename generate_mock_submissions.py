"""
generate_mock_submissions.py
============================
Tạo 3-5 file mock submission (mock_1_submission.csv … mock_N_submission.csv)
với cột ID từ sample_submission.csv và cột Label random int [1, 99].
"""

import os
import numpy as np
import pandas as pd

SAMPLE_SUB_PATH = "./Host_data/sample_submission.csv"
OUTPUT_DIR = "./Host_data/mock_submissions"
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# Số file mock: random 3-5
n_files = rng.integers(3, 6)  # [3, 5] inclusive

# Đọc sample_submission để lấy cột ID
sample = pd.read_csv(SAMPLE_SUB_PATH)
ids = sample["ID"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

for i in range(1, n_files + 1):
    mock = pd.DataFrame({
        "ID": ids,
        "Label": rng.integers(1, 100, size=len(ids))  # [1, 99]
    })
    fpath = os.path.join(OUTPUT_DIR, f"mock_{i}_submission.csv")
    mock.to_csv(fpath, index=False)
    print(f"✅  {fpath} — {len(mock):,} dòng")

print(f"\n🎉  Đã tạo {n_files} file mock submission.")
