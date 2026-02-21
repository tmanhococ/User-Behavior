"""
prepare_kaggle_data.py
======================
Chuyển đổi dữ liệu thô từ ./V2/ (định dạng .xlsx) sang định dạng Kaggle-ready
trong ./Host_data/ (định dạng .csv).

Quy trình:
  1. Đọc 6 file .xlsx (x_train, y_train, x_val, y_val, x_test, y_test).
  2. Sinh userid ngẫu nhiên dạng axxxx (a=chữ cái, x=chữ cái|số),
     tuyệt đối không trùng lặp chéo giữa Train / Val / Test.
  3. Xuất X_train.csv, Y_train.csv, X_val.csv, Y_val.csv, X_test.csv.
  4. Melt Y_test thành solution.csv (ID, Label, Usage) với 30% Public / 70% Private
     phân chia theo cấp độ userid (user-level stratification).
  5. Tạo sample_submission.csv (ID, Label=0).

Author : Data-Engineer / Competition Host
"""

import os
import string
import sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
INPUT_DIR = "./V2"
OUTPUT_DIR = "./Host_data"
RANDOM_SEED = 42
PUBLIC_RATIO = 0.30  # 30 % Public, 70 % Private

# Tên file gốc (lowercase theo thực tế trên đĩa)
FILE_NAMES = {
    "x_train": "x_train.xlsx",
    "y_train": "y_train.xlsx",
    "x_val":   "x_val.xlsx",
    "y_val":   "y_val.xlsx",
    "x_test":  "x_test.xlsx",
    "y_test":  "y_test.xlsx",
}

# Tên cột output cho Y (6 thuộc tính)
ATTR_COLUMNS = [f"attr_{i}" for i in range(1, 7)]


# Ký tự hợp lệ cho userid
_FIRST_CHARS = list(string.ascii_lowercase)           # a-z  (26)
_REST_CHARS  = list(string.ascii_lowercase + string.digits)  # a-z 0-9 (36)


def _generate_unique_userids(n: int, rng: np.random.Generator,
                              existing: set[str] | None = None) -> list[str]:
    """
    Sinh `n` userid ngẫu nhiên dạng axxxx:
      - Ký tự đầu (a): chữ cái viết thường a-z
      - 4 ký tự tiếp (x): chữ cái viết thường hoặc chữ số 0-9
    Đảm bảo không trùng lặp nội tại lẫn với `existing`.
    Tổng không gian: 26 × 36⁴ ≈ 43.7 triệu — dư sức cho ~125 k users.
    """
    if existing is None:
        existing = set()

    ids: list[str] = []
    seen = set(existing)  # bản sao để kiểm tra trùng nhanh

    while len(ids) < n:
        batch_size = (n - len(ids)) * 2  # sinh dư để bù trùng
        firsts = rng.choice(_FIRST_CHARS, size=batch_size)
        rests  = rng.choice(_REST_CHARS, size=(batch_size, 4))
        for i in range(batch_size):
            uid = firsts[i] + "".join(rests[i])
            if uid not in seen:
                seen.add(uid)
                ids.append(uid)
                if len(ids) == n:
                    break

    return ids


def _read_xlsx(filepath: str) -> pd.DataFrame:
    """Đọc file .xlsx, gán header nếu file không có header rõ ràng."""
    df = pd.read_excel(filepath, header=None)  # luôn đọc không header
    return df


def main() -> None:
    # ------------------------------------------------------------------
    # 0. Kiểm tra thư mục & file tồn tại
    # ------------------------------------------------------------------
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    missing = []
    for key, fname in FILE_NAMES.items():
        fpath = os.path.join(INPUT_DIR, fname)
        if not os.path.isfile(fpath):
            missing.append(fpath)
    if missing:
        raise FileNotFoundError(
            f"Thiếu {len(missing)} file đầu vào:\n  " + "\n  ".join(missing)
        )

    # ------------------------------------------------------------------
    # 1. Đọc dữ liệu
    # ------------------------------------------------------------------
    try:
        print("=" * 60)
        print("📂  Đọc dữ liệu từ", INPUT_DIR)
        print("=" * 60)

        x_train = _read_xlsx(os.path.join(INPUT_DIR, FILE_NAMES["x_train"]))
        y_train = _read_xlsx(os.path.join(INPUT_DIR, FILE_NAMES["y_train"]))
        x_val   = _read_xlsx(os.path.join(INPUT_DIR, FILE_NAMES["x_val"]))
        y_val   = _read_xlsx(os.path.join(INPUT_DIR, FILE_NAMES["y_val"]))
        x_test  = _read_xlsx(os.path.join(INPUT_DIR, FILE_NAMES["x_test"]))
        y_test  = _read_xlsx(os.path.join(INPUT_DIR, FILE_NAMES["y_test"]))

    except Exception as e:
        print(f"❌  Lỗi khi đọc file: {e}")
        sys.exit(1)

    # Đặt tên cột cho X (feature_1 .. feature_N)
    n_features = x_train.shape[1]
    feature_cols = [f"feature_{i}" for i in range(1, n_features + 1)]

    for df in [x_train, x_val, x_test]:
        df.columns = feature_cols

    # Đặt tên cột cho Y (attr_1 .. attr_6)
    for df in [y_train, y_val, y_test]:
        df.columns = ATTR_COLUMNS

    # ------------------------------------------------------------------
    # 2. Sinh userid ngẫu nhiên dạng axxxx, không trùng lặp giữa các tập
    # ------------------------------------------------------------------
    n_train = len(x_train)
    n_val   = len(x_val)
    n_test  = len(x_test)

    rng = np.random.default_rng(RANDOM_SEED)
    print(f"🔑  Đang sinh {n_train + n_val + n_test:,} userid ngẫu nhiên (format: axxxx) ...")

    # Sinh lần lượt, truyền existing để đảm bảo không trùng chéo
    all_used: set[str] = set()

    train_ids = _generate_unique_userids(n_train, rng, existing=all_used)
    all_used.update(train_ids)

    val_ids = _generate_unique_userids(n_val, rng, existing=all_used)
    all_used.update(val_ids)

    test_ids = _generate_unique_userids(n_test, rng, existing=all_used)
    all_used.update(test_ids)

    # --- VALIDATION ngay sau khi sinh ---
    total_expected = n_train + n_val + n_test
    assert len(all_used) == total_expected, (
        f"❌ Tổng userid unique ({len(all_used)}) ≠ expected ({total_expected})"
    )
    print(f"  ✅ Đã sinh {len(all_used):,} userid unique — không trùng lặp.")

    # Chèn userid vào vị trí đầu tiên (cột 0)
    x_train.insert(0, "userid", train_ids)
    y_train.insert(0, "userid", train_ids)
    x_val.insert(0, "userid", val_ids)
    y_val.insert(0, "userid", val_ids)
    x_test.insert(0, "userid", test_ids)
    y_test.insert(0, "userid", test_ids)

    # ------------------------------------------------------------------
    # 3. Xuất Train & Val (csv, không index)
    # ------------------------------------------------------------------
    x_train.to_csv(os.path.join(OUTPUT_DIR, "X_train.csv"), index=False)
    y_train.to_csv(os.path.join(OUTPUT_DIR, "Y_train.csv"), index=False)
    x_val.to_csv(os.path.join(OUTPUT_DIR, "X_val.csv"),     index=False)
    y_val.to_csv(os.path.join(OUTPUT_DIR, "Y_val.csv"),     index=False)

    print(f"✅  X_train.csv  — {n_train:,} dòng  (vd: {train_ids[0]}, {train_ids[1]}, …)")
    print(f"✅  Y_train.csv  — {n_train:,} dòng")
    print(f"✅  X_val.csv    — {n_val:,} dòng   (vd: {val_ids[0]}, {val_ids[1]}, …)")
    print(f"✅  Y_val.csv    — {n_val:,} dòng")

    # ------------------------------------------------------------------
    # 4. Xuất X_test.csv
    # ------------------------------------------------------------------
    x_test.to_csv(os.path.join(OUTPUT_DIR, "X_test.csv"), index=False)
    print(f"✅  X_test.csv   — {n_test:,} dòng  (vd: {test_ids[0]}, {test_ids[1]}, …)")

    # ------------------------------------------------------------------
    # 5. Melt Y_test → solution.csv  (ID, Label, Usage)
    #    GIỮ ĐÚNG THỨ TỰ GỐC: dòng 0 → 6 attr, dòng 1 → 6 attr, …
    # ------------------------------------------------------------------
    # Thêm cột _row_order để giữ thứ tự dòng gốc sau khi melt
    y_test["_row_order"] = range(len(y_test))

    melted = y_test.melt(id_vars=["userid", "_row_order"],
                         value_vars=ATTR_COLUMNS,
                         var_name="attr", value_name="Label")

    # Sắp xếp theo thứ tự dòng gốc, rồi theo attr (attr_1 → attr_6)
    melted = melted.sort_values(["_row_order", "attr"]).reset_index(drop=True)
    melted.drop(columns="_row_order", inplace=True)

    # Dọn cột tạm trong y_test
    y_test.drop(columns="_row_order", inplace=True)

    # Tạo cột ID theo format: {userid}_attr_{i}
    melted["ID"] = melted["userid"].astype(str) + "_" + melted["attr"]

    # ------------------------------------------------------------------
    # 5a. Chia Public / Private theo userid (user-level stratification)
    # ------------------------------------------------------------------
    rng_split = np.random.default_rng(RANDOM_SEED + 1)  # seed khác để tách biệt
    unique_users = y_test["userid"].unique().copy()
    rng_split.shuffle(unique_users)

    split_idx = int(len(unique_users) * PUBLIC_RATIO)
    public_users  = set(unique_users[:split_idx])
    private_users = set(unique_users[split_idx:])

    melted["Usage"] = melted["userid"].apply(
        lambda uid: "Public" if uid in public_users else "Private"
    )

    solution = melted[["ID", "Label", "Usage"]]
    solution.to_csv(os.path.join(OUTPUT_DIR, "solution.csv"), index=False)
    print(f"✅  solution.csv — {len(solution):,} dòng (melted từ {n_test:,} users × {len(ATTR_COLUMNS)} attrs)")

    # ------------------------------------------------------------------
    # 5b. sample_submission.csv (ID, Label=0)
    # ------------------------------------------------------------------
    sample_sub = solution[["ID"]].copy()
    sample_sub["Label"] = 0
    sample_sub.to_csv(os.path.join(OUTPUT_DIR, "sample_submission.csv"), index=False)
    print(f"✅  sample_submission.csv — {len(sample_sub):,} dòng (Label = 0)")

    # ------------------------------------------------------------------
    # 6. Console summary & assertions
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("📊  TÓM TẮT")
    print("=" * 60)
    total = n_train + n_val + n_test
    print(f"  Train : {n_train:>8,} dòng  | userid samples: {train_ids[:3]}")
    print(f"  Val   : {n_val:>8,} dòng  | userid samples: {val_ids[:3]}")
    print(f"  Test  : {n_test:>8,} dòng  | userid samples: {test_ids[:3]}")
    print(f"  Tổng  : {total:>8,} dòng  | {total:,} userid unique")
    print()
    print(f"  Public  users : {len(public_users):>7,}  ({len(public_users)/len(unique_users)*100:.1f}%)")
    print(f"  Private users : {len(private_users):>7,}  ({len(private_users)/len(unique_users)*100:.1f}%)")
    print()

    # --- ASSERT: Không có userid trùng lặp chéo giữa các tập ---
    train_set = set(train_ids)
    val_set   = set(val_ids)
    test_set  = set(test_ids)

    assert train_set.isdisjoint(val_set),   "❌ userid Train ∩ Val ≠ ∅"
    assert train_set.isdisjoint(test_set),  "❌ userid Train ∩ Test ≠ ∅"
    assert val_set.isdisjoint(test_set),    "❌ userid Val ∩ Test ≠ ∅"
    print("  ✅ ASSERT: userid không trùng lặp chéo giữa Train / Val / Test")

    # --- ASSERT: Mỗi userid đúng format axxxx ---
    import re
    _PATTERN = re.compile(r'^[a-z][a-z0-9]{4}$')
    for uid in all_used:
        assert _PATTERN.match(uid), f"❌ userid '{uid}' không đúng format axxxx"
    print("  ✅ ASSERT: Tất cả userid đúng format axxxx")

    # --- ASSERT: Public ∩ Private = ∅ ---
    intersection = public_users & private_users
    assert len(intersection) == 0, (
        f"❌ Có {len(intersection)} userid thuộc cả Public lẫn Private!"
    )
    print("  ✅ ASSERT: Public ∩ Private = ∅  (không rò rỉ)")

    # --- ASSERT: X và Y cùng userid ---
    assert list(x_train["userid"]) == list(y_train["userid"]), "❌ userid X_train ≠ Y_train"
    assert list(x_val["userid"])   == list(y_val["userid"]),   "❌ userid X_val ≠ Y_val"
    assert list(x_test["userid"])  == list(y_test["userid"]),  "❌ userid X_test ≠ Y_test"
    print("  ✅ ASSERT: userid khớp giữa X và Y (Train, Val, Test)")

    print("\n🎉  Hoàn tất! Tất cả file đã được lưu vào:", os.path.abspath(OUTPUT_DIR))
    print("=" * 60)


if __name__ == "__main__":
    main()
