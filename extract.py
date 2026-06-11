import os
import shutil

# 映射：源文件夹 → 目标文件夹
folders = {
    "data/wavs/Clotho/train/development": "data/wavs/Clotho/train",
    "data/wavs/Clotho/test/evaluation": "data/wavs/Clotho/test",
    "data/wavs/Clotho/val/validation": "data/wavs/Clotho/val"
}

for src_dir, dst_dir in folders.items():
    if not os.path.exists(src_dir):
        print(f"[WARN] {src_dir} 不存在，跳过。")
        continue

    os.makedirs(dst_dir, exist_ok=True)
    
    # 遍历源文件夹里的所有文件和文件夹
    for item in os.listdir(src_dir):
        s = os.path.join(src_dir, item)
        d = os.path.join(dst_dir, item)
        if os.path.exists(d):
            print(f"[WARN] {d} 已存在，跳过。")
            continue
        shutil.move(s, d)
    
    print(f"[INFO] 已将 {src_dir} 的内容移动到 {dst_dir}")
