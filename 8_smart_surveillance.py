"""
整合腳本：ConvLSTM + SmartRecorder 智能監控系統

功能：
1. 使用微調後的 ConvLSTM 模型進行實時異常檢測
2. 可疑時自動觸發高畫質錄影（含回溯）
3. 平時進行縮時攝影壓縮儲存
4. 可選：整合 YOLO 進行物件檢測

使用方式：
    # 即時監控（攝影機）
    python 8_smart_surveillance.py --source 0
    
    # 處理影片檔案
    python 8_smart_surveillance.py --source test_videos/test_video.mp4
    
    # 使用不同模型
    python 8_smart_surveillance.py --model convlstm_classifier_finetuned.pth
"""

import cv2
import torch
import torch.nn as nn
import numpy as np
from collections import deque
from datetime import datetime
import os
import argparse
from video_process import SmartRecorder

# --- 模型定義（與訓練時相同）---
class ConvLSTMCell(nn.Module):
    """ConvLSTM Cell 實作"""
    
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
    """使用 ConvLSTM 的影片分類器"""
    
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


# --- 智能監控系統 ---
class SmartSurveillanceSystem:
    """整合 ConvLSTM 和 SmartRecorder 的智能監控系統"""
    
    def __init__(self, model_path, device, seq_len=15, img_size=(256, 256), 
                 threshold=0.5, stride=5, output_dir="surveillance_output"):
        """
        初始化智能监控系统
        
        Args:
            model_path: ConvLSTM 模型路径
            device: 运算装置 (cuda/mps/cpu)
            seq_len: 序列长度
            img_size: 影像处理尺寸
            threshold: 可疑判定阈值（0-1）
            stride: 滑动窗口步长（预测间隔）
            output_dir: 输出资料夹
        """
        self.device = device
        self.seq_len = seq_len
        self.img_size = img_size
        self.threshold = threshold
        self.stride = stride
        
        # 载入模型
        print(f"🔄 载入模型: {model_path}")
        self.model = ConvLSTMClassifier().to(device)
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
        self.model.eval()
        print("✅ 模型载入成功")
        
        # 初始化录影机
        self.recorder = SmartRecorder(output_dir=output_dir, buffer_duration=5, fps=30)
        
        # 帧缓冲区（保存所有处理过的帧用于滑动窗口）
        self.frame_buffer = deque(maxlen=1000)  # 保留足够的帧
        
        # 统计资料
        self.frame_count = 0
        self.prediction_count = 0  # 预测次数
        self.suspicious_count = 0
        self.total_prob = 0.0
        
    def preprocess_frame(self, frame):
        """預處理單一影格"""
        # 調整大小
        resized = cv2.resize(frame, self.img_size)
        return resized
    
    def predict_sequence(self, sequence_frames):
        """使用 ConvLSTM 预测给定序列
        
        Args:
            sequence_frames: list of numpy arrays (H, W, C)
        """
        if len(sequence_frames) < self.seq_len:
            return False, 0.0  # 序列不足，返回正常
        
        # 准备序列
        sequence = np.array(sequence_frames, dtype=np.uint8)
        
        # 转换为 Tensor: (T, H, W, C) -> (1, T, C, H, W)
        seq_tensor = torch.from_numpy(sequence).permute(0, 3, 1, 2).float() / 255.0
        seq_tensor = seq_tensor.unsqueeze(0).to(self.device)
        
        # 预测
        with torch.no_grad():
            output = self.model(seq_tensor)
            prob = torch.sigmoid(output).item()
        
        # 判断是否可疑
        is_suspicious = prob > self.threshold
        
        return is_suspicious, prob
    
    def process_frame(self, frame):
        """处理单一影格（使用滑动窗口）"""
        self.frame_count += 1
        
        # 预处理并加入帧缓冲区
        processed = self.preprocess_frame(frame)
        self.frame_buffer.append(processed)
        
        # 使用滑动窗口：每 stride 帧创建一个序列
        # 确保有足够的帧并且当前位置是stride的倍数
        should_predict = (
            len(self.frame_buffer) >= self.seq_len and
            (self.frame_count - self.seq_len) % self.stride == 0
        )
        
        if should_predict:
            # 取最近的 seq_len 帧作为序列
            sequence_frames = list(self.frame_buffer)[-self.seq_len:]
            is_suspicious, prob = self.predict_sequence(sequence_frames)
            
            # 更新统计
            self.prediction_count += 1
            if is_suspicious:
                self.suspicious_count += 1
            self.total_prob += prob
            
            # 传递给录影机
            self.recorder.process_frame(frame, is_suspicious)
            
            return is_suspicious, prob
        else:
            # 非预测帧，传递给录影机但标记为正常
            self.recorder.process_frame(frame, False)
            return False, 0.0
    
    def draw_info(self, frame, is_suspicious, prob):
        """在畫面上繪製資訊"""
        height, width = frame.shape[:2]
        
        # 狀態文字
        if is_suspicious:
            status = "SUSPICIOUS"
            color = (0, 0, 255)  # 紅色
            status_bg = (0, 0, 150)
        else:
            status = "NORMAL"
            color = (0, 255, 0)  # 綠色
            status_bg = (0, 150, 0)
        
        # 錄影狀態
        if self.recorder.is_recording_event:
            rec_status = "REC"
            rec_color = (0, 0, 255)
        else:
            rec_status = "Idle"
            rec_color = (100, 100, 100)
        
        # 繪製半透明背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 120), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # 繪製文字
        cv2.putText(frame, f"Status: {status}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        cv2.putText(frame, f"Probability: {prob*100:.1f}%", (20, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"{rec_status}", (width - 150, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, rec_color, 3)
        
        # 右下角統計
        avg_prob = self.total_prob / max(self.prediction_count, 1) if self.prediction_count > 0 else 0
        cv2.putText(frame, f"Frame: {self.frame_count}", (width - 250, height - 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Predictions: {self.prediction_count}", (width - 250, height - 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Avg Prob: {avg_prob*100:.1f}%", (width - 250, height - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def release(self):
        """釋放資源"""
        self.recorder.release()
        
        # 顯示統計
        print("\n" + "="*70)
        print("📊 監控統計")
        print("="*70)
        print(f"总影格数: {self.frame_count}")
        print(f"预测次数: {self.prediction_count}")
        print(f"可疑侦测次数: {self.suspicious_count}")
        if self.prediction_count > 0:
            avg_prob = self.total_prob / self.prediction_count
            print(f"平均可疑机率: {avg_prob*100:.2f}%")
            print(f"可疑侦测率: {(self.suspicious_count/self.prediction_count)*100:.2f}%")
        print("="*70)


# --- 主程式 ---
def main():
    parser = argparse.ArgumentParser(description='智能監控系統 - ConvLSTM + SmartRecorder')
    parser.add_argument('--source', type=str, default='0',
                       help='影片來源：0=攝影機，或影片檔案路徑（預設：0）')
    parser.add_argument('--model', type=str, default='convlstm_classifier_finetuned.pth',
                       help='ConvLSTM 模型路徑（預設：convlstm_classifier_finetuned.pth）')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='可疑判定閾值 0-1（預設：0.5，建議範圍：0.4-0.6）')
    parser.add_argument('--output_dir', type=str, default='surveillance_output',
                       help='輸出資料夾（預設：surveillance_output）')
    parser.add_argument('--display', action='store_true',
                       help='是否顯示即時畫面（預設：不顯示，適合後台運行）')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🎥 智能監控系統啟動")
    print("="*70)
    
    # 設定裝置
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"📱 使用裝置: Apple Silicon GPU (MPS)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"📱 使用裝置: CUDA GPU ({torch.cuda.get_device_name(0)})")
    else:
        device = torch.device("cpu")
        print(f"📱 使用裝置: CPU")
    
    # 檢查模型
    if not os.path.exists(args.model):
        print(f"\n❌ 錯誤：找不到模型 {args.model}")
        return
    
    # 初始化系统
    system = SmartSurveillanceSystem(
        model_path=args.model,
        device=device,
        threshold=args.threshold,
        stride=5,  # 滑动窗口步长（与6_test.py一致）
        output_dir=args.output_dir
    )
    
    print(f"\n⚙️  配置:")
    print(f"   序列长度: {system.seq_len}")
    print(f"   滑动步长: {system.stride}")
    print(f"   可疑阈值: {system.threshold}")
    
    # 開啟影片源
    if args.source.isdigit():
        source = int(args.source)
        print(f"\n📷 使用攝影機: {source}")
    else:
        source = args.source
        print(f"\n📹 處理影片: {source}")
        if not os.path.exists(source):
            print(f"❌ 錯誤：找不到影片檔案")
            return
    
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print("❌ 錯誤：無法開啟影片源")
        return
    
    print(f"🎬 影片資訊:")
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
                print("\n📹 影片結束或讀取失敗")
                break
            
            # 處理影格
            is_suspicious, prob = system.process_frame(frame)
            
            # 顯示畫面（可選）
            if args.display:
                display_frame = system.draw_info(frame.copy(), is_suspicious, prob)
                cv2.imshow("Smart Surveillance System", display_frame)
                
                # 檢查按鍵
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n⏹️  用戶停止監控")
                    break
            
            # 即時狀態輸出（每 100 幀）
            if system.frame_count % 100 == 0:
                status = "🚨 可疑" if is_suspicious else "✅ 正常"
                rec = "🔴 錄影中" if system.recorder.is_recording_event else "⚪ 待命"
                print(f"Frame {system.frame_count:6d} | {status} | Prob: {prob*100:5.1f}% | {rec}")
    
    except KeyboardInterrupt:
        print("\n\n⏹️  收到中斷信號，停止監控...")
    
    finally:
        # 清理資源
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
