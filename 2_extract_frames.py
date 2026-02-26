"""
影格提取腳本
從影片中提取影格並儲存為 JPG 圖片
"""
import cv2
import os

# --- 參數設定 ---
video_dir = '/Users/linkaichen/Downloads/深度學習期末/converted_videos'
output_dir = '/Users/linkaichen/Downloads/深度學習期末/ABODA_frames'

# 影像尺寸
IMG_SIZE = (256, 256)

# 確保輸出資料夾存在
os.makedirs(output_dir, exist_ok=True)

# --- 執行影格提取 ---
# 列出所有影片檔案
video_files = [f for f in os.listdir(video_dir) if f.endswith('.mp4')]

if not video_files:
    print(f"❌ 在 {video_dir} 中找不到任何 .mp4 檔案")
    print("請先執行 1_convert_videos.py 進行影片轉檔")
    exit(1)

print(f"找到 {len(video_files)} 個影片檔案")

total_frames = 0

for video_file in video_files:
    video_path = os.path.join(video_dir, video_file)
    save_folder = os.path.join(output_dir, video_file.split(".")[0])
    os.makedirs(save_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # resize 成固定尺寸
        frame = cv2.resize(frame, IMG_SIZE)

        save_path = os.path.join(save_folder, f"frame_{frame_idx:05d}.jpg")
        cv2.imwrite(save_path, frame)

        frame_idx += 1

    cap.release()
    total_frames += frame_idx
    print(f"已處理 {video_file}: 共 {frame_idx} 個影格")

print(f"\n✅ 所有影片幀提取完成！")
print(f"總共提取了 {total_frames} 個影格")
print(f"輸出目錄: {output_dir}")
