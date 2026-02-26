# 影片異常偵測 - ConvLSTM 分類器

使用 ConvLSTM 進行影片序列分類的深度學習專案。

## 📁 檔案結構

```
.
├── environment.yml          # Conda 環境設定檔
├── requirements.txt         # pip 依賴套件列表
├── 1_convert_videos.py      # 影片轉檔 (AVI → MP4)
├── 2_extract_frames.py      # 提取影格
├── 3_generate_sequences.py  # 產生序列資料
├── 4_model.py               # 模型定義
├── 5_train.py               # 訓練腳本
├── 6_test.py                # 測試腳本
└── README.md                # 說明文件
```

## 🔧 環境設定

### 方法 1: 使用 Conda（推薦）

1. 建立並啟用虛擬環境：
```bash
# 建立環境
conda env create -f environment.yml

# 啟用環境
conda activate video_anomaly_detection
```

2. 驗證安裝：
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import cv2; print(f'OpenCV version: {cv2.__version__}')"
```

### 方法 2: 使用 pip

```bash
# 建立虛擬環境
conda create -n video_anomaly_detection python=3.10
conda activate video_anomaly_detection

# 安裝依賴套件
pip install -r requirements.txt
```

### 安裝 ffmpeg

影片轉檔需要 ffmpeg：
```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt-get install ffmpeg

# Conda (所有平台)
conda install -c conda-forge ffmpeg
```


## 🚀 使用步驟

### 快速開始（一鍵執行所有步驟）

```bash
# 啟用環境並執行所有流程
conda activate video_anomaly_detection
./run_all.sh

# 或者，訓練完成後自動清理序列資料（釋放約 21 GB 空間）
./run_all.sh --cleanup
```

這個腳本會自動依序執行以下所有步驟。

### 手動執行各步驟

如果您想要逐步執行，可以按照以下順序：


### 1. 影片轉檔
將 AVI 格式的影片轉換為 MP4 格式：
```bash
python 1_convert_videos.py
```

### 2. 提取影格
從影片中提取影格並儲存為 JPG 圖片：
```bash
python 2_extract_frames.py
```

### 3. 產生序列資料
將影片處理成固定長度的序列並儲存為 .npy 檔案：
```bash
python 3_generate_sequences.py
```

### 4. 訓練模型
載入資料並訓練 ConvLSTM 分類器：
```bash
python 5_train.py

# 或者，訓練完成後自動刪除序列資料以節省空間
python 5_train.py --cleanup
```

### 5. 測試模型
使用訓練好的模型對新影片進行預測：

#### 批次測試（推薦）
```bash
# 將要測試的影片放入 test_videos 資料夾
# 腳本會自動測試資料夾中的所有 .mp4 影片
python 6_test.py
```

測試腳本會自動：
- 掃描 `test_videos/` 資料夾中的所有 .mp4 影片
- 對每個影片進行異常偵測
- 在終端顯示測試進度和結果摘要
- 將詳細結果保存到 `test_results/` 資料夾（每個影片一個檔案）

測試結果包含：
- 總序列數和可疑/正常序列的比例
- 整體判斷（可疑或正常）及信心程度
- 每個序列的詳細預測結果

**使用方式：**
1. 將測試影片放入 `test_videos/` 資料夾
2. 執行 `python 6_test.py`
3. 查看終端輸出的測試總結
4. 在 `test_results/` 資料夾中查看每個影片的詳細結果

### 6. 模型微調（快速改善）
如果發現模型將正常影片誤判為可疑，可以使用微調功能快速改善：

```bash
# 使用新的正常影片微調模型（只需 5-15 分鐘）
python 7_finetune.py --normal_video test_videos/normal_video.mp4 --epochs 3
```

微調的優勢：
- ⚡ **快速**：只需 5-15 分鐘（vs 完整訓練 30-60 分鐘）
- 🎯 **針對性**：專注改善特定問題
- 🔄 **可重複**：可以持續加入新的正常影片

常用選項：
```bash
# 凍結 ConvLSTM 層，只訓練分類層（更快）
python 7_finetune.py --normal_video test_videos/normal_video.mp4 --freeze_convlstm

# 移除一個訓練集影片以平衡資料
python 7_finetune.py --normal_video test_videos/normal_video.mp4 --remove_video

# 指定基礎模型和輸出模型
python 7_finetune.py --normal_video test_videos/normal_video.mp4 \
    --base_model convlstm_classifier_balanced.pth \
    --output_model my_model.pth \
    --epochs 5
```

詳細使用說明請參考 [微調指南](./finetuning_guide.md)

### 7. 測試模型定義（可選）
測試模型定義是否正確：
```bash
python 4_model.py
```

## ⚙️ 參數設定

各腳本中的參數可以根據需要調整：

### `1_convert_videos.py`
- `input_dir`: 輸入 AVI 影片的資料夾
- `output_dir`: 輸出 MP4 影片的資料夾

### `2_extract_frames.py`
- `video_dir`: 影片資料夾
- `output_dir`: 影格輸出資料夾
- `IMG_SIZE`: 影像尺寸 (預設: 256x256)

### `3_generate_sequences.py`
- `converted_video_dir`: 影片資料夾
- `save_dir`: 序列資料儲存資料夾
- `SEQ_LEN`: 序列長度 (預設: 15)
- `STRIDE`: 滑動窗口步長 (預設: 5)

### `5_train.py`
- `BATCH_SIZE`: 批次大小 (預設: 8)
- `NUM_EPOCHS`: 訓練輪數 (預設: 10)
- `LEARNING_RATE`: 學習率 (預設: 0.0005)
- `TEST_SIZE`: 測試集比例 (預設: 0.2)
- `VAL_SIZE`: 驗證集比例 (預設: 0.1)
- `--cleanup`: 命令行參數，訓練完成後自動刪除 `processed_data/` 資料夾

## 📊 資料標籤

- **正常影片**: video9, video10, video11 → Label 0
- **可疑影片**: video1 到 video8 → Label 1

## 💡 注意事項

1. 確保所有路徑設定正確
2. 需要足夠的磁碟空間儲存影格和序列資料
3. 訓練建議使用 GPU 或 MPS (Apple Silicon) 以加速運算
4. 若出現記憶體不足，可降低 `BATCH_SIZE`
5. 使用 `--cleanup` 參數可在訓練完成後自動刪除序列資料（約 21 GB），節省磁碟空間
6. 若刪除了序列資料，重新訓練前需要先執行 `3_generate_sequences.py`

## 📈 輸出

- 轉換後的影片: `converted_videos/`
- 提取的影格: `ABODA_frames/`
- 序列資料: `processed_data/`
- 訓練好的模型: `convlstm_classifier.pth`
- 測試影片: `test_videos/` （放置要測試的影片）
- 測試結果: `test_results/` （每個影片的詳細測試報告）

