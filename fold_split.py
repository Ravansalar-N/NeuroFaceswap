import os
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold

# 1. مسیر پوشه اصلی دیتاست
root_dir = "../UT_data"  # مسیر خود را اینجا قرار دهید

# 2. خواندن لیست سوژه‌ها و برچسب‌ها
all_subjects = sorted([
    d for d in os.listdir(root_dir) 
    if os.path.isdir(os.path.join(root_dir, d)) and (d.startswith("PD") or d.startswith("HC"))
])

labels = np.array([1 if s.startswith("PD") else 0 for s in all_subjects])
subjects = np.array(all_subjects)

# 3. ساخت فولدها با StratifiedKFold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

folds_data = {}
for fold_idx, (train_idx, val_idx) in enumerate(skf.split(subjects, labels)):
    folds_data[f"fold_{fold_idx + 1}"] = {
        "train": subjects[train_idx].tolist(),
        "val": subjects[val_idx].tolist()
    }

# ==========================================
# ۴. ذخیره‌سازی در فایل JSON
# ==========================================
output_json_path = "subject_splits.json"
with open(output_json_path, "w", encoding="utf-8") as f:
    json.dump(folds_data, f, ensure_ascii=False, indent=4)

print(f"تقسیم‌بندی فولدها با موفقیت در فایل {output_json_path} ذخیره شد!")


# ==========================================
# ۵. نحوه خواندن (Load) فایل در ادامه پروژه
# ==========================================
with open(output_json_path, "r", encoding="utf-8") as f:
    loaded_folds = json.load(f)

# مثال استفاده از فولد اول
print("\n--- نمونه بارگذاری شده از Fold 1 ---")
print("Train subjects:", loaded_folds["fold_1"]["train"][:3], "...") # نمایش ۳تای اول
print("Val subjects:", loaded_folds["fold_1"]["val"])
