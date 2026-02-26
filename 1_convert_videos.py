"""
影片轉檔腳本
將 .avi 影片轉換為 .mp4 格式
"""
import os
import subprocess
import glob

# --- 參數設定 ---
# 輸入的 .avi 影片資料夾
input_dir = "/Users/linkaichen/Downloads/深度學習期末/ABODA-master"

# 轉檔後輸出的 .mp4 影片資料夾
output_dir = "/Users/linkaichen/Downloads/深度學習期末/converted_videos"

# 確保輸出資料夾存在
os.makedirs(output_dir, exist_ok=True)

# --- 執行轉檔 ---
# 使用 glob 尋找所有 .avi 檔案
video_files = glob.glob(os.path.join(input_dir, "*.avi"))

if not video_files:
    print(f"❌ 在 {input_dir} 中找不到任何 .avi 檔案")
    exit(1)

print(f"找到 {len(video_files)} 個 .avi 檔案")

for file_path in video_files:
    file_name = os.path.basename(file_path)
    # 設定輸出路徑，並將副檔名改為 .mp4
    out_path = os.path.join(output_dir, file_name.replace(".avi", ".mp4"))

    # 建立 ffmpeg 命令
    # -y: 如果檔案已存在，直接覆蓋
    # -i: 輸入檔案
    # -c:v libx264: 指定使用 H.264 編碼器，這是目前最通用且高效的視訊編碼
    # -preset fast: 在編碼速度和品質之間取得平衡
    # -crf 18: 設定品質因子 (Constant Rate Factor)，數字越低品質越高，18 是視覺上無損的等級
    cmd = [
        "ffmpeg",
        "-y",
        "-i", file_path,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        out_path
    ]

    print(f"正在轉換: {file_name}")
    # 執行命令，並抑制不必要的 ffmpeg 輸出
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print("✅ 所有影片已成功轉換為 MP4 格式！")
print(f"輸出目錄: {output_dir}")
