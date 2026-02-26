# 完整監控系統使用說明

## 🎯 系統架構

```
┌─────────────┐
│   影片輸入   │
└──────┬──────┘
       │
       ▼
┌─────────────────────┐
│  YOLO 物件檢測      │ ← 檢測人與物品的互動
│  check_touching()   │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  ConvLSTM 異常分析  │ ← 分析影片序列是否異常
│  序列預測           │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  組合判斷           │ ← 兩者都為 True 才錄影
│  YOLO ∧ ConvLSTM    │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  SmartRecorder      │ ← 智能錄影
│  ├ 緩衝區回溯 5秒   │
│  ├ 延遲停止 3 秒    │
│  └ 縮時攝影         │
└─────────────────────┘
```

## 🚀 快速使用

### 基本命令

```bash
# 處理影片（推薦先測試）
python 9_complete_surveillance.py --source test_videos/sus_video.mp4 --display

# 即時監控（攝影機）
python 9_complete_surveillance.py --source 0 --display

# 後台運行
python 9_complete_surveillance.py --source 0
```

## ⚙️ 參數說明

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `--source` | `0` | 影片來源（0=攝影機，或影片路徑）|
| `--convlstm_model` | `convlstm_classifier_finetuned.pth` | ConvLSTM 模型 |
| `--yolo_model` | `yolo11m.pt` | YOLO 模型 |
| `--threshold` | `0.95` | ConvLSTM 閾值 |
| `--output_dir` | `complete_surveillance_output` | 輸出資料夾 |
| `--display` | False | 顯示即時畫面 |

## 📊 判斷邏輯

### 單獨判斷

**YOLO:**
- ✅ 檢測到人
- ✅ 檢測到物品
- ✅ 兩者有接觸（框框重疊）
- → 互動偵測 = True

**ConvLSTM:**
- ✅ 分析影片序列
- ✅ 可疑機率 > 閾值（0.95）
- → 異常偵測 = True

### 組合判斷（觸發錄影）

```python
觸發錄影 = YOLO互動 AND ConvLSTM異常

範例：
- YOLO=True,  ConvLSTM=True  → 🔴 錄影
- YOLO=True,  ConvLSTM=False → ⚪ 不錄 (可能只是正常接觸)
- YOLO=False, ConvLSTM=True  → ⚪ 不錄 (可能是誤報)
- YOLO=False, ConvLSTM=False → ⚪ 不錄
```

### 為什麼這樣設計？

- **減少誤報**：兩個條件同時滿足更可靠
- **YOLO 過濾**：確保真的有人在互動
- **ConvLSTM 確認**：確保行為確實異常

## 📁 輸出檔案

### 事件錄影
```
complete_surveillance_output/
└── Event_20251229_235030.mp4
    ├ 回溯 5 秒（事件前）
    ├ 完整事件
    └ 延遲 3 秒（事件後）
```

### 縮時攝影
```
complete_surveillance_output/
└── Timelapse_20251229.mp4
    ├ 壓縮版本（640x360）
    ├ 每秒 1 幀
    └ 無可疑事件時的背景
```

## 🎨 即時畫面說明

```
┌────────────────────────────────────────┐
│ YOLO: INTERACTION                      │
│ ConvLSTM: SUSPICIOUS (98.5%)           │
│ Final: ALERT!                    ● REC │
│                                        │
│                                        │
│    [標註後的影片畫面]                   │
│    - 綠框：人                           │
│    - 藍框：物品                         │
│    - 紅線：接觸                         │
│                                        │
│     Frame: 1234      Alerts: 5        │
└────────────────────────────────────────┘
```

## 💡 使用場景

### 1. 防盜監控

```bash
python 9_complete_surveillance.py --source 0 --threshold 0.90
```

**特點：**
- YOLO 檢測「人」接觸「貴重物品」
- ConvLSTM 確認行為異常
- 自動錄下證據

### 2. 店鋪監控

```bash
python 9_complete_surveillance.py --source "rtsp://192.168.1.100/stream"
```

**特點：**
- 檢測顧客與商品互動
- 識別可疑拿取行為
- 保存完整事件

### 3. 測試與調試

```bash
python 9_complete_surveillance.py --source test_videos/sus_video.mp4 --display
```

**特點：**
- 查看兩個模型的判斷
- 調整閾值優化效果
- 驗證系統運作

## 🔧 調整建議

### 如果太多誤報

```bash
# 提高 ConvLSTM 閾值
python 9_complete_surveillance.py --threshold 0.98

# 或修改 yolo_video_process.py 中的 conf_threshold
# 在 9_complete_surveillance.py 第 115 行附近調整
```

### 如果錯過事件

```bash
# 降低閾值
python 9_complete_surveillance.py --threshold 0.85

# 或改用單一條件
# 修改 process_frame() 中的組合邏輯：
is_suspicious = yolo_interaction or convlstm_suspicious  # OR 而不是 AND
```

### 效能優化

```python
# 減少 ConvLSTM 預測頻率
# 在 process_frame() 中：
if self.frame_count % 10 == 0:  # 從 5 改為 10
    convlstm_suspicious, convlstm_prob = self.predict_convlstm()
```

## 📈 統計輸出範例

```
======================================================================
📊 完整監控統計
======================================================================
總影格數: 2816

YOLO 檢測:
  互動次數: 450

ConvLSTM 分析:
  可疑次數: 561
  平均可疑機率: 99.64%

組合判斷:
  警報次數: 440 (互動 + 異常)
======================================================================
```

## 🎓 進階應用

### 1. 調整互動檢測靈敏度

在 `9_complete_surveillance.py` 中修改 `check_touching()`:

```python
def check_touching(self, box1, box2, margin=10):
    """增加容錯範圍"""
    x1_max = max(box1[0], box2[0]) - margin
    y1_max = max(box1[1], box2[1]) - margin
    x2_min = min(box1[2], box2[2]) + margin
    y2_min = min(box1[3], box2[3]) + margin
    return x2_min > x1_max and y2_min > y1_max
```

### 2. 只檢測特定物品

```python
# 修改 detect_interaction() 方法
TARGET_CLASSES = [24, 26, 28]  # backpack, handbag, suitcase

if cls_id in TARGET_CLASSES:
    valuables.append(coords)
```

### 3. 添加事件分類

```python
# 根據不同物品類別記錄不同事件
if is_suspicious:
    event_type = self.model.names[cls_id]  # 物品名稱
    filename = f"Event_{event_type}_{timestamp}.mp4"
```

## ✅ 檢查清單

啟動系統前確認：

- [ ] ConvLSTM 模型存在 (`convlstm_classifier_finetuned.pth`)
- [ ] YOLO 模型存在 (`yolo11m.pt`)
- [ ] 影片來源可用（攝影機或影片檔案）
- [ ] 輸出資料夾有寫入權限
- [ ] 已安裝所需套件 (`torch`, `ultralytics`, `opencv-python`)

## 🐛 問題排除

**問題：YOLO 沒有檢測到物品**
```bash
# 降低信心度閾值
# 在初始化時修改：
self.yolo_detector = YOLOInteractionDetector("yolo11m.pt", conf_threshold=0.1)
```

**問題：從不觸發錄影**
```bash
# 檢查是否兩個條件都為 True
# 臨時改用 OR 測試：
is_suspicious = yolo_interaction or convlstm_suspicious
```

**問題：一直在錄影**
```bash
# 檢查閾值是否太低
python 9_complete_surveillance.py --threshold 0.98
```

---

**開始使用：**
```bash
python 9_complete_surveillance.py --source test_videos/sus_video.mp4 --display
```

享受您的完整智能監控系統！🎉
