import os
import shutil

# تعریف درایو و مسیرهای پایه
source_base = r"D:\uni_class\project\decision_transformer\gym\data"
destination_base = r"D:\uni_class\project\decision_transformer\gym\models"

# فقط الگوریتم‌هایی که داری در نظر می‌گیریم
algorithms = ['PSO', 'CMAES', 'DE', 'ES']

# لیست پوشه‌های موجود در مسیر مقصد
for folder_name in os.listdir(destination_base):
    dest_folder = os.path.join(destination_base, folder_name)

    if not os.path.isdir(dest_folder):
        continue

    # بررسی الگوریتم و شماره‌ها از روی اسم پوشه
    for algo in algorithms:
        if folder_name.startswith(f"models_problem_{algo}_") and folder_name.endswith("_50"):
            parts = folder_name.split('_')
            try:
                problem = parts[3]
                instance = parts[4]
            except IndexError:
                print(f"❌ Skip: can't parse folder name {folder_name}")
                continue

            # مسیر فایل train_stats.pkl در مبدا
            source_path = os.path.join(source_base, f"{algo}_{problem}_2", "train_stats.pkl")
            destination_path = os.path.join(dest_folder, "train_stats.pkl")

            if os.path.exists(source_path):
                shutil.copyfile(source_path, destination_path)
                print(f"✅ Copied to {destination_path}")
            else:
                print(f"⚠ Missing: {source_path}")

