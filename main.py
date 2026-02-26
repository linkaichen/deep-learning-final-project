"""
完整智能監控系統：YOLO + ConvLSTM + SmartRecorder

功能整合：
1. YOLO: 檢測人與物品的互動（接觸偵測）
2. ConvLSTM: 分析影片序列的異常行為
3. SmartRecorder: 智能錄影（緩衝回溯 + 縮時攝影）

工作流程：
    影片輸入 → YOLO檢測互動 → ConvLSTM分析異常 → 組合判斷 → 觸發錄影
    
使用方式：
    python 9_complete_surveillance.py --source test_videos/sus_video.mp4 --display
    python 9_complete_surveillance.py --source 0  # 即時攝影機
"""

import cv2
import torch
import torch.nn as nn
import numpy as np
from collections import deque
from datetime import datetime
from ultralytics import YOLO
import os
import argparse
from video_process import SmartRecorder

# --- ConvLSTM 模型定義 ---
class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size, bias=True):
        super(ConvLSTMCell, self).__init__()
        padding = kernel_size // 2
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.bias = bias
        self.conv = nn.Conv2d(
            in_channels=input_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias
        )

    def forward(self, x, h_prev, c_prev):
        combined = torch.cat([x, h_prev], dim=1)
        conv_output = self.conv(combined)
        (cc_i, cc_f, cc_o, cc_g) = torch.split(conv_output, self.hidden_channels, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next
    
    def init_hidden(self, batch_size, height, width):
        device = next(self.parameters()).device
        return (
            torch.zeros(batch_size, self.hidden_channels, height, width).to(device),
            torch.zeros(batch_size, self.hidden_channels, height, width).to(device)
        )


class ConvLSTMClassifier(nn.Module):
    def __init__(self):
        super(ConvLSTMClassifier, self).__init__()
        self.convlstm1 = ConvLSTMCell(3, 16, 3)
        self.convlstm2 = ConvLSTMCell(16, 32, 3)
        self.convlstm3 = ConvLSTMCell(32, 64, 3)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        batch_size, seq_len, C, H, W = x.size()
        h1, c1 = self.convlstm1.init_hidden(batch_size, H, W)
        h2, c2 = self.convlstm2.init_hidden(batch_size, H, W)
        h3, c3 = self.convlstm3.init_hidden(batch_size, H, W)
        for t in range(0, seq_len, 2):
            h1, c1 = self.convlstm1(x[:, t], h1, c1)
            h2, c2 = self.convlstm2(h1, h2, c2)
            h3, c3 = self.convlstm3(h2, h3, c3)
        out = self.pool(h3)
        out = self.fc(out)
        return out


# --- YOLO 互動檢測器 ---
class YOLOInteractionDetector:
    """YOLO 物件互動檢測"""
    
    def __init__(self, model_path="yolo11m.pt", conf_threshold=0.2):
        """
        初始化 YOLO 檢測器
        
        Args:
            model_path: YOLO 模型路徑
            conf_threshold: 信心度閾值
        """
        print(f"🔄 載入 YOLO 模型: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        print("✅ YOLO 模型載入成功")
        
    def check_touching(self, box1, box2):
        """判斷兩個框框是否有重疊"""
        x1_max = max(box1[0], box2[0])
        y1_max = max(box1[1], box2[1])
        x2_min = min(box1[2], box2[2])
        y2_min = min(box1[3], box2[3])
        return x2_min > x1_max and y2_min > y1_max
    
    def detect_interaction(self, frame, visualize=True):
        """
        檢測人與物品的互動
        
        Args:
            frame: 原始影格
            visualize: 是否在影格上繪製檢測結果
            
        Returns:
            interaction_detected: 是否檢測到互動
            annotated_frame: 標註後的影格（如果 visualize=True）
        """
        # YOLO 預測
        results = self.model(frame, verbose=False, conf=self.conf_threshold)[0]
        
        persons = []
        valuables = []
        
        # 整理檢測結果
        for box in results.boxes:
            cls_id = int(box.cls[0])
            coords = box.xyxy[0].cpu().numpy()
            
            if cls_id == 0:  # 人
                persons.append(coords)
                if visualize:
                    cv2.rectangle(frame, (int(coords[0]), int(coords[1])), 
                                (int(coords[2]), int(coords[3])), (0, 255, 0), 2)
                    cv2.putText(frame, "Person", (int(coords[0]), int(coords[1])-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            else:  # 其他物品
                valuables.append(coords)
                if visualize:
                    cv2.rectangle(frame, (int(coords[0]), int(coords[1])), 
                                (int(coords[2]), int(coords[3])), (255, 0, 0), 2)
                    label = self.model.names[cls_id]
                    cv2.putText(frame, label, (int(coords[0]), int(coords[1])-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # 檢測互動
        interaction_detected = False
        for p_box in persons:
            for v_box in valuables:
                if self.check_touching(p_box, v_box):
                    interaction_detected = True
                    if visualize:
                        # 畫紅線表示接觸
                        cv2.line(frame, 
                               (int((p_box[0]+p_box[2])/2), int((p_box[1]+p_box[3])/2)), 
                               (int((v_box[0]+v_box[2])/2), int((v_box[1]+v_box[3])/2)), 
                               (0, 0, 255), 3)
        
        return interaction_detected, frame


# --- 完整監控系統 ---
class CompleteSurveillanceSystem:
    """整合 YOLO + ConvLSTM + SmartRecorder"""
    
    def __init__(self, convlstm_model_path, yolo_model_path="yolo11m.pt",
                 device=None, seq_len=15, img_size=(256, 256),
                 convlstm_threshold=0.95, output_dir="complete_surveillance_output"):
        """
        初始化完整監控系統
        
        Args:
            convlstm_model_path: ConvLSTM 模型路徑
            yolo_model_path: YOLO 模型路徑
            device: 運算裝置
            seq_len: ConvLSTM 序列長度
            img_size: ConvLSTM 影像尺寸
            convlstm_threshold: ConvLSTM 可疑閾值
            output_dir: 輸出資料夾
        """
        self.device = device
        self.seq_len = seq_len
        self.img_size = img_size
        self.convlstm_threshold = convlstm_threshold
        
        # 載入 ConvLSTM 模型
        print(f"🔄 載入 ConvLSTM 模型: {convlstm_model_path}")
        self.convlstm_model = ConvLSTMClassifier().to(device)
        self.convlstm_model.load_state_dict(
            torch.load(convlstm_model_path, map_location=device, weights_only=False))
        self.convlstm_model.eval()
        print("✅ ConvLSTM 模型載入成功")
        
        # 初始化 YOLO 檢測器
        self.yolo_detector = YOLOInteractionDetector(yolo_model_path)
        
        # 初始化錄影機
        self.recorder = SmartRecorder(output_dir=output_dir, buffer_duration=5, fps=30)
        
        # ConvLSTM 序列緩衝區
        self.sequence_buffer = deque(maxlen=seq_len)
        
        # 統計
        self.frame_count = 0
        self.yolo_interaction_count = 0
        self.convlstm_suspicious_count = 0
        self.combined_suspicious_count = 0
        self.total_convlstm_prob = 0.0
        
    def predict_convlstm(self):
        """使用 ConvLSTM 預測"""
        if len(self.sequence_buffer) < self.seq_len:
            return False, 0.0
        
        sequence = np.array(list(self.sequence_buffer), dtype=np.uint8)
        seq_tensor = torch.from_numpy(sequence).permute(0, 3, 1, 2).float() / 255.0
        seq_tensor = seq_tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.convlstm_model(seq_tensor)
            prob = torch.sigmoid(output).item()
        
        is_suspicious = prob > self.convlstm_threshold
        return is_suspicious, prob
    
    def process_frame(self, frame):
        """
        處理單一影格 (修改版：ConvLSTM 先行，YOLO 後補)
        邏輯：ConvLSTM (行為異常) -> 若異常 -> YOLO (接觸檢測) -> 警報
        """
        self.frame_count += 1
        
        # 預設變數 (如果沒跑模型，這些是預設值)
        yolo_interaction = False
        convlstm_suspicious = False
        convlstm_prob = 0.0
        annotated_frame = frame.copy() # 如果沒跑 YOLO，就顯示原圖
        
        # --- 第一階段：ConvLSTM 行為分析 ---
        # 先處理影像給 ConvLSTM
        processed = cv2.resize(frame, self.img_size)
        self.sequence_buffer.append(processed)
        
        # 只有當 (1) 緩衝區滿了 且 (2) 每 5 幀或是處於連續監控狀態時，才進行分析
        if len(self.sequence_buffer) >= self.seq_len and self.frame_count % 5 == 0:
            convlstm_suspicious, convlstm_prob = self.predict_convlstm()
            print(f"🔍 目前 ConvLSTM 異常機率: {convlstm_prob:.4f} (門檻: {self.convlstm_threshold})")
            self.total_convlstm_prob += convlstm_prob
            
            if convlstm_suspicious:
                self.convlstm_suspicious_count += 1
                
                # --- 第二階段：YOLO 互動檢測 ---
                # 只有在 ConvLSTM 覺得「可疑」的時候，才啟動 YOLO
                print(f"⚠️ 幀數 {self.frame_count}: 行為異常 ({convlstm_prob:.2f}) -> 啟動 YOLO 檢查")
                
                yolo_interaction, annotated_frame = self.yolo_detector.detect_interaction(
                    frame.copy(), visualize=True)
                
                if yolo_interaction:
                    self.yolo_interaction_count += 1

        # --- 第三階段：最終組合判斷 ---
        # 邏輯變更：必須是「行為異常」且「發生接觸」才算最終警報
        is_suspicious = convlstm_suspicious and yolo_interaction
        
        if is_suspicious:
            self.combined_suspicious_count += 1
        
        # 4. 傳遞給錄影機
        self.recorder.process_frame(frame, is_suspicious)
        
        return is_suspicious, yolo_interaction, convlstm_prob, annotated_frame
    
    def draw_info(self, frame, is_suspicious, yolo_interaction, convlstm_prob):
        """在畫面上繪製資訊"""
        height, width = frame.shape[:2]
        
        # 半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 180), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # YOLO 狀態
        yolo_status = "INTERACTION" if yolo_interaction else "No Interaction"
        yolo_color = (0, 0, 255) if yolo_interaction else (100, 100, 100)
        cv2.putText(frame, f"YOLO: {yolo_status}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, yolo_color, 2)
        
        # ConvLSTM 狀態
        convlstm_status = "SUSPICIOUS" if convlstm_prob > self.convlstm_threshold else "NORMAL"
        convlstm_color = (0, 0, 255) if convlstm_prob > self.convlstm_threshold else (0, 255, 0)
        cv2.putText(frame, f"ConvLSTM: {convlstm_status} ({convlstm_prob*100:.1f}%)", (20, 75), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, convlstm_color, 2)
        
        # 最終判斷
        final_status = "ALERT!" if is_suspicious else "Safe"
        final_color = (0, 0, 255) if is_suspicious else (0, 255, 0)
        cv2.putText(frame, f"Final: {final_status}", (20, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, final_color, 3)
        
        # 錄影狀態
        if self.recorder.is_recording_event:
            cv2.putText(frame, "REC", (width - 120, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            # 錄影紅點
            cv2.circle(frame, (width - 150, 30), 10, (0, 0, 255), -1)
        
        # 統計資訊
        cv2.putText(frame, f"Frame: {self.frame_count}", (20, height - 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Alerts: {self.combined_suspicious_count}", (20, height - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def release(self):
        """釋放資源並顯示統計"""
        self.recorder.release()
        
        print("\n" + "="*70)
        print("📊 完整監控統計")
        print("="*70)
        print(f"總影格數: {self.frame_count}")
        print(f"\nYOLO 檢測:")
        print(f"  互動次數: {self.yolo_interaction_count}")
        print(f"\nConvLSTM 分析:")
        print(f"  可疑次數: {self.convlstm_suspicious_count}")
        if self.frame_count > 0:
            avg_prob = self.total_convlstm_prob / max(self.frame_count // 5, 1)
            print(f"  平均可疑機率: {avg_prob*100:.2f}%")
        print(f"\n組合判斷:")
        print(f"  警報次數: {self.combined_suspicious_count} (互動 + 異常)")
        print("="*70)


# --- 主程式 ---
def main():
    parser = argparse.ArgumentParser(description='完整智能監控系統 - YOLO + ConvLSTM + SmartRecorder')
    parser.add_argument('--source', type=str, default='0',
                       help='影片來源：0=攝影機，或影片檔案路徑')
    parser.add_argument('--convlstm_model', type=str, default='convlstm_classifier_finetuned.pth',
                       help='ConvLSTM 模型路徑')
    parser.add_argument('--yolo_model', type=str, default='yolo11m.pt',
                       help='YOLO 模型路徑')
    parser.add_argument('--threshold', type=float, default=0.60,
                       help='ConvLSTM 可疑閾值')
    parser.add_argument('--output_dir', type=str, default='complete_surveillance_output',
                       help='輸出資料夾')
    parser.add_argument('--display', action='store_true',
                       help='是否顯示即時畫面')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🎥 完整智能監控系統啟動")
    print("="*70)
    print("📌 整合功能:")
    print("   ✅ YOLO - 物件互動檢測")
    print("   ✅ ConvLSTM - 異常行為分析")
    print("   ✅ SmartRecorder - 智能錄影")
    print("="*70)
    
    # 設定裝置
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"\n📱 使用裝置: Apple Silicon GPU (MPS)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"\n📱 使用裝置: CUDA GPU ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print(f"\n📱 使用裝置: CPU")
    
    # 檢查模型
    if not os.path.exists(args.convlstm_model):
        print(f"\n❌ 錯誤：找不到 ConvLSTM 模型 {args.convlstm_model}")
        return
    
    # 初始化系統
    system = CompleteSurveillanceSystem(
        convlstm_model_path=args.convlstm_model,
        yolo_model_path=args.yolo_model,
        device=device,
        convlstm_threshold=args.threshold,
        output_dir=args.output_dir
    )
    
    # 開啟影片源
    source = int(args.source) if args.source.isdigit() else args.source
    print(f"\n📹 影片來源: {source}")
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("❌ 錯誤：無法開啟影片源")
        return
    
    print(f"\n🎬 影片資訊:")
    print(f"   寬度: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}")
    print(f"   高度: {int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"   FPS: {int(cap.get(cv2.CAP_PROP_FPS))}")
    
    print("\n✅ 系統就緒，開始監控...")
    print("💡 提示：按 'q' 鍵停止監控\n")
    
    # 主迴圈
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("\n📹 影片結束")
                break
            
            # 處理影格
            is_suspicious, yolo_interaction, convlstm_prob, annotated_frame = system.process_frame(frame)
            
            # 顯示畫面
            if args.display:
                display_frame = system.draw_info(annotated_frame.copy(), 
                                                is_suspicious, yolo_interaction, convlstm_prob)
                cv2.imshow("Complete Surveillance System", display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n⏹️  用戶停止監控")
                    break
            
            # 即時狀態（每 100 幀）
            if system.frame_count % 100 == 0:
                yolo_sym = "🤝" if yolo_interaction else "�"
                convlstm_sym = "🚨" if convlstm_prob > args.threshold else "✅"
                final_sym = "🔴 警報" if is_suspicious else "⚪ 正常"
                rec = "🔴 錄影" if system.recorder.is_recording_event else "⚪ 待命"
                
                print(f"Frame {system.frame_count:6d} | YOLO:{yolo_sym} | "
                      f"LSTM:{convlstm_sym}({convlstm_prob*100:5.1f}%) | {final_sym} | {rec}")
    
    except KeyboardInterrupt:
        print("\n\n⏹️  收到中斷信號")
    
    finally:
        print("\n🔄 正在清理資源...")
        system.release()
        cap.release()
        if args.display:
            cv2.destroyAllWindows()
        
        print("\n✅ 系統已安全關閉")
        print(f"📁 輸出資料夾: {args.output_dir}")
        print("="*70)


if __name__ == "__main__":
    main()
