"""
RATNet (ResNet + LSTM) 測試腳本
使用訓練好的 convlstm_ucf_crime_ratnet.pth 模型對影片進行預測
整合 YOLO 人物檢測作為第二道檢查
"""
import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
import cv2
import os
import glob
from datetime import datetime
from ultralytics import YOLO

# --- ResNetLSTM 模型定義 ---
class ResNetLSTMClassifier(nn.Module):
    def __init__(self, num_classes=1, hidden_dim=256, num_layers=2):
        super(ResNetLSTMClassifier, self).__init__()
        # 1. 載入天才大腦 (ResNet50)，並使用預訓練權重
        weights = models.ResNet50_Weights.DEFAULT
        resnet = models.resnet50(weights=weights)

        # 2. 去掉最後一層分類器，只拿來當「特徵提取器」
        modules = list(resnet.children())[:-1]
        self.resnet = nn.Sequential(*modules)

        # 凍結 ResNet 的參數
        for param in self.resnet.parameters():
            param.requires_grad = False

        # 3. 動作分析師 (LSTM)
        self.lstm = nn.LSTM(input_size=2048, hidden_size=hidden_dim,
                            num_layers=num_layers, batch_first=True)

        # 4. 最終裁判 (分類器)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # 輸入格式: (batch, seq_len, C, H, W)
        batch_size, seq_len, c, h, w = x.size()

        # 為了餵給 ResNet，要把 batch 和 seq_len 合併
        x = x.view(batch_size * seq_len, c, h, w)

        # 讓 ResNet 看圖
        features = self.resnet(x)
        features = features.view(batch_size, seq_len, -1)

        # 讓 LSTM 分析動作
        self.lstm.flatten_parameters()
        lstm_out, _ = self.lstm(features)

        # 取最後一個時間點的特徵
        last_frame_feat = lstm_out[:, -1, :]

        # 分類
        out = self.fc(last_frame_feat)
        return out


# --- YOLO 人物檢測器 ---
class YOLOPersonDetector:
    """簡化的 YOLO 人物檢測器 - 只檢測是否有人"""
    
    def __init__(self, model_path="yolo11m.pt", conf_threshold=0.3):
        print(f"🔄 載入 YOLO 人物檢測模型: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        print("✅ YOLO 模型載入成功")
    
    def detect_person(self, frame):
        """檢測影格中是否有人物"""
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        
        person_count = 0
        for result in results:
            for box in result.boxes:
                if int(box.cls) == 0:  # person class
                    person_count += 1
        
        has_person = person_count > 0
        return has_person, person_count


# --- 參數設定 ---
TEST_VIDEOS_DIR = "deeplearning_test_data_1080p"
MODEL_PATH = "convlstm_ucf_crime_ratnet.pth"
SEQ_LEN = 15
IMG_SIZE = (224, 224)  # ResNet 使用 224x224
STRIDE = 5
RESULTS_DIR = "test_ratnet_results"


def stream_prediction(model, video_path, seq_len, img_size, stride, device, yolo_detector=None):
    """串流模式預測，整合 YOLO 人物檢測"""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        return [], [], 0
        
    buffer = []
    predictions = []
    probabilities = []
    
    print(f"\n🚀 開始即時預測: {os.path.basename(video_path)}")
    print("="*70)
    
    frame_idx = 0
    processed_count = 0
    
    model.eval()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # 前處理
        frame = cv2.resize(frame, img_size, interpolation=cv2.INTER_NEAREST)
        buffer.append(frame)
        frame_idx += 1
        
        # 當 buffer 滿了，進行預測
        if len(buffer) == seq_len:
            if (processed_count % stride) == 0:
                # 準備資料
                seq_array = np.array(buffer, dtype=np.uint8)
                seq_tensor = torch.from_numpy(seq_array).permute(0, 3, 1, 2).float() / 255.0
                seq_tensor = seq_tensor.unsqueeze(0).to(device)
                
                # ResNetLSTM 預測
                with torch.no_grad():
                    output = model(seq_tensor)
                    prob = torch.sigmoid(output).item()
                    convlstm_pred = 1 if prob > 0.0 else 0
                
                # YOLO 人物檢測（檢測首、中、尾三幀）
                has_person = False
                person_count = 0
                if yolo_detector is not None:
                    frames_to_check = [
                        buffer[0],
                        buffer[len(buffer) // 2],
                        buffer[-1]
                    ]
                    
                    total_person_count = 0
                    for frame in frames_to_check:
                        frame_has_person, count = yolo_detector.detect_person(frame)
                        if frame_has_person:
                            has_person = True
                            total_person_count += count
                    
                    person_count = total_person_count
                
                # 最終判定：以 YOLO 為準
                if yolo_detector is not None:
                    pred = 1 if has_person else 0
                else:
                    pred = convlstm_pred
                
                predictions.append(pred)
                probabilities.append(prob)
                
                # 實時輸出
                seq_num = len(predictions)
                
                if yolo_detector is not None:
                    label = "🚨 可疑" if pred == 1 else "✅ 正常"
                    person_info = f"👤×{person_count}" if has_person else "無人"
                    print(f"序列 #{seq_num:5d} (影格 {frame_idx:6d}) | {label} | YOLO:{person_info} | RATNet:{prob*100:6.2f}%")
                else:
                    label = "🚨 可疑" if pred == 1 else "✅ 正常"
                    print(f"序列 #{seq_num:5d} (影格 {frame_idx:6d}) | {label} | 機率: {prob*100:6.2f}%")
                
                # 每100個序列輸出統計
                if seq_num % 100 == 0:
                    sus_count = sum(predictions)
                    avg_prob = np.mean(probabilities)
                    print(f"\n{'='*70}")
                    print(f"📊 [階段統計] 已處理: {seq_num} 個序列")
                    print(f"   可疑序列: {sus_count} ({sus_count/seq_num*100:.1f}%)")
                    print(f"   平均機率: {avg_prob*100:.2f}%")
                    print(f"{'='*70}\n")
                
            processed_count += 1
            buffer.pop(0)
            
    cap.release()
    
    # 輸出最終統計
    if predictions:
        print("\n" + "="*70)
        sus_count = sum(predictions)
        avg_prob = np.mean(probabilities)
        print(f"📊 即時預測完成！")
        print(f"   總序列數: {len(predictions)}")
        print(f"   可疑序列: {sus_count} ({sus_count/len(predictions)*100:.1f}%)")
        print(f"   平均機率: {avg_prob*100:.2f}%")
        print(f"   判定結果: {'🚨 可疑影片' if sus_count > 0 else '✅ 正常影片'}")
        print("="*70 + "\n")
    
    return predictions, probabilities, total_frames


def save_test_results(video_name, predictions, probabilities, total_frames, output_file):
    """儲存測試結果到檔案並輸出到終端"""
    
    suspicious_count = sum(predictions)
    normal_count = len(predictions) - suspicious_count
    avg_prob = np.mean(probabilities)
    
    # 實時終端輸出摘要
    print("\n" + "="*70)
    print(f"📊 {video_name} - 測試結果")
    print("="*70)
    print(f"影片資訊:")
    print(f"  總影格數: {total_frames}")
    print(f"  總序列數: {len(predictions)}")
    print(f"\n預測統計:")
    print(f"  可疑序列數: {suspicious_count} ({suspicious_count/len(predictions)*100:.1f}%)")
    print(f"  正常序列數: {normal_count} ({normal_count/len(predictions)*100:.1f}%)")
    print(f"  平均可疑機率: {avg_prob*100:.2f}%")
    print("\n" + "-"*70)
    if suspicious_count > 0:
        print("🚨 整體判斷: 可疑影片 (Suspicious)")
        print(f"   檢測到 {suspicious_count} 個可疑序列")
    else:
        print("✅ 整體判斷: 正常影片 (Normal)")
        print(f"   未檢測到任何人物")
    print("-"*70)
    print(f"✅ 結果已保存至: {output_file}")
    print("="*70 + "\n")
    
    # 寫入檔案
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write(f"📊 {video_name} - RATNet測試結果\n")
        f.write("=" * 70 + "\n\n")
        
        f.write(f"影片資訊:\n")
        f.write(f"  總影格數: {total_frames}\n")
        f.write(f"  總序列數: {len(predictions)}\n\n")
        
        f.write(f"預測統計:\n")
        f.write(f"  可疑序列數: {suspicious_count} ({suspicious_count/len(predictions)*100:.1f}%)\n")
        f.write(f"  正常序列數: {normal_count} ({normal_count/len(predictions)*100:.1f}%)\n")
        f.write(f"  平均可疑機率: {avg_prob*100:.2f}%\n\n")
        
        f.write("-" * 70 + "\n")
        if suspicious_count > 0:
            f.write("🚨 整體判斷: 可疑影片 (Suspicious)\n")
            f.write(f"   檢測到 {suspicious_count} 個可疑序列\n")
        else:
            f.write("✅ 整體判斷: 正常影片 (Normal)\n")
            f.write(f"   未檢測到任何人物\n")
        f.write("-" * 70 + "\n\n")
        
        f.write("詳細序列預測結果:\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'序列編號':<10} {'預測類別':<15} {'可疑機率':<15}\n")
        f.write("-" * 70 + "\n")
        
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            label = "可疑 (Suspicious)" if pred == 1 else "正常 (Normal)"
            f.write(f"{i:<10} {label:<15} {prob*100:>6.2f}%\n")
        
        f.write("=" * 70 + "\n")


def main():
    print("=" * 70)
    print("🎯 RATNet (ResNet + LSTM) 影片異常偵測 - 批次測試模式")
    print("=" * 70)
    
    # 檢查測試影片資料夾
    if not os.path.exists(TEST_VIDEOS_DIR):
        print(f"\n❌ 錯誤：找不到測試影片資料夾 {TEST_VIDEOS_DIR}")
        return
    
    # 獲取所有測試影片
    video_files = sorted(glob.glob(os.path.join(TEST_VIDEOS_DIR, "*.mp4")))
    
    if not video_files:
        print(f"\n❌ 錯誤：在 {TEST_VIDEOS_DIR} 中找不到任何 .mp4 影片檔案")
        return
    
    print(f"\n📁 找到 {len(video_files)} 個測試影片")
    for i, video_file in enumerate(video_files, 1):
        print(f"   {i}. {os.path.basename(video_file)}")
    
    # 建立結果輸出資料夾
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # 設定裝置
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"\n📱 使用裝置: {device}")
    
    # 載入 RATNet 模型
    print("\n🔄 正在載入 RATNet 模型...")
    model = ResNetLSTMClassifier().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
    print(f"✅ RATNet 模型載入成功: {MODEL_PATH}")
    model.eval()
    
    # 初始化 YOLO 檢測器
    print("\n🔧 初始化 YOLO 人物檢測器...")
    try:
        yolo_detector = YOLOPersonDetector(model_path="yolo11m.pt", conf_threshold=0.3)
        print("✅ YOLO 檢測器準備就緒")
        print("   使用策略: 檢測到人物 → 可疑 | 無人物 → 正常\n")
    except Exception as e:
        print(f"⚠️  YOLO 載入失敗: {e}")
        print("⚠️  將繼續使用 RATNet 模型進行預測\n")
        yolo_detector = None
    
    # 處理每個測試影片
    print("\n" + "=" * 70)
    print("開始批次測試")
    print("=" * 70)
    
    all_results = []
    
    for idx, video_path in enumerate(video_files, 1):
        video_name = os.path.basename(video_path)
        print(f"\n{'=' * 70}")
        print(f"📹 [{idx}/{len(video_files)}] 正在測試: {video_name}")
        print(f"{'=' * 70}")
        
        # 處理影片
        predictions, probabilities, total_frames = stream_prediction(
            model, video_path, SEQ_LEN, IMG_SIZE, STRIDE, device, yolo_detector=yolo_detector
        )
        
        # 計算統計數據
        suspicious_count = sum(predictions)
        avg_prob = np.mean(probabilities)
        
        # 判定結果
        judgment = "可疑" if suspicious_count > 0 else "正常"
        
        # 保存結果
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"{video_name.replace('.mp4', '')}_{timestamp}.txt"
        output_path = os.path.join(RESULTS_DIR, output_filename)
        
        save_test_results(video_name, predictions, probabilities, total_frames, output_path)
        
        # 記錄結果摘要
        all_results.append({
            'name': video_name,
            'judgment': judgment,
            'suspicious_prob': avg_prob * 100
        })
        
        print(f"\n💾 詳細結果已儲存至: {output_path}\n")
    
    # 輸出總結
    print("\n" + "=" * 70)
    print("🎉 批次測試完成！")
    print("=" * 70)
    
    print("\n測試總結:")
    print("-" * 70)
    print(f"{'影片名稱':<45} {'判斷結果':<10} {'可疑機率':<10}")
    print("-" * 70)
    for result in all_results:
        print(f"{result['name']:<45} {result['judgment']:<10} {result['suspicious_prob']:>6.2f}%")
    print("-" * 70)
    
    print(f"\n共測試 {len(video_files)} 個影片")
    print(f"詳細結果已儲存在 {RESULTS_DIR} 資料夾中")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
