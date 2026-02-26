"""
序列資料產生腳本
將影片處理成固定長度的序列並儲存為 .npy 檔案
"""
import os
import numpy as np
import cv2
import glob

# --- 參數設定 ---
# 包含 .mp4 影片的資料夾
converted_video_dir = '/Users/linkaichen/Downloads/深度學習期末/converted_videos'

# 處理後要存放 .npy 序列檔案的資料夾
save_dir = "processed_data"

# 序列長度 (每個序列包含的影格數)
SEQ_LEN = 15

# 影像縮放後的大小
IMG_SIZE = (256, 256)

# 滑動窗口步長
STRIDE = 5

# 確保儲存目錄存在
os.makedirs(save_dir, exist_ok=True)

# --- 函數：處理單一影片並將序列存檔 ---
def process_and_save_sequences(video_path, save_dir, seq_len, img_size, stride=5):
    """
    讀取一個影片，將其切割成多個序列，並將每個序列分別儲存為 .npy 檔案。
    
    Args:
        video_path: 影片檔案路徑
        save_dir: 儲存目錄
        seq_len: 序列長度
        img_size: 影像尺寸 (width, height)
        stride: 滑動窗口步長
    
    Returns:
        產生的序列數量
    """
    # 取得影片檔名 (例如 video1)
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv2.VideoCapture(video_path)

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # 統一影像尺寸
        frame = cv2.resize(frame, img_size)
        frames.append(frame)
    cap.release()

    if not frames:
        print(f"警告：無法讀取影片 {base_name} 或影片為空。")
        return 0

    # 使用滑動窗口 (Sliding Window) 切割序列
    sequence_count = 0
    for i in range(0, len(frames) - seq_len + 1, stride):
        seq = frames[i:i+seq_len]
        seq_array = np.array(seq, dtype=np.uint8)  # 使用 uint8 節省空間

        # 建立儲存檔名，格式為: {影片名}_seq_{序列編號}.npy
        save_path = os.path.join(save_dir, f"{base_name}_seq_{sequence_count:05d}.npy")
        np.save(save_path, seq_array)
        sequence_count += 1

    print(f"已處理 {base_name}: 共產生 {sequence_count} 個序列檔案。")
    return sequence_count

# --- 執行處理 ---
total_sequences = 0
video_files = glob.glob(os.path.join(converted_video_dir, "*.mp4"))

if not video_files:
    print(f"❌ 在 {converted_video_dir} 中找不到任何 .mp4 檔案")
    print("請先執行 1_convert_videos.py 進行影片轉檔")
    exit(1)

print(f"找到 {len(video_files)} 個影片檔案")

for video_file in video_files:
    total_sequences += process_and_save_sequences(
        video_file, save_dir, SEQ_LEN, IMG_SIZE, STRIDE
    )

print(f"\n🎉 所有影片處理完畢！總共產生了 {total_sequences} 個 .npy 序列檔案。")
print(f"輸出目錄: {save_dir}")
