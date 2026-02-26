"""
YOLO 物件檢測腳本
對影片進行 YOLO 物件檢測，框出所有檢測到的物件並保存結果
"""
import cv2
import os
from ultralytics import YOLO
import argparse
from datetime import datetime

def detect_objects_in_video(video_path, output_dir="yolo_results", conf_threshold=0.3, 
                            save_video=True, show_frames=False, frame_skip=5):
    """
    對影片進行 YOLO 物件檢測
    
    Args:
        video_path: 影片路徑
        output_dir: 輸出資料夾
        conf_threshold: 信心度閾值
        save_video: 是否保存標註後的影片
        show_frames: 是否即時顯示影格
        frame_skip: 每隔幾幀處理一次（加速處理）
    """
    # 建立輸出資料夾
    os.makedirs(output_dir, exist_ok=True)
    
    # 載入 YOLO 模型
    print("🔄 載入 YOLO 模型...")
    model = YOLO("yolo11m.pt")
    print("✅ YOLO 模型載入成功\n")
    
    # 開啟影片
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 無法開啟影片: {video_path}")
        return
    
    video_name = os.path.basename(video_path).replace('.mp4', '')
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"📹 影片資訊:")
    print(f"   檔案名稱: {video_name}")
    print(f"   總影格數: {total_frames}")
    print(f"   FPS: {fps}")
    print(f"   解析度: {width}x{height}\n")
    
    # 設定影片寫入器
    output_video_path = None
    out = None
    if save_video:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_video_path = os.path.join(output_dir, f"{video_name}_detected_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps // frame_skip, (width, height))
    
    # 統計資料
    detection_stats = {
        'total_frames_processed': 0,
        'frames_with_person': 0,
        'frames_with_objects': 0,
        'total_persons': 0,
        'total_objects': 0,
        'object_classes': {}
    }
    
    print(f"🚀 開始處理影片...")
    print(f"   信心度閾值: {conf_threshold}")
    print(f"   處理間隔: 每 {frame_skip} 幀\n")
    print("=" * 70)
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_idx += 1
        
        # 跳過某些幀以加速處理
        if frame_idx % frame_skip != 0:
            continue
        
        detection_stats['total_frames_processed'] += 1
        
        # YOLO 檢測
        results = model(frame, conf=conf_threshold, verbose=False)
        
        # 在影格上繪製檢測結果
        annotated_frame = frame.copy()
        frame_has_person = False
        frame_has_objects = False
        
        for result in results:
            for box in result.boxes:
                # 取得邊界框座標
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                
                # 取得類別和信心度
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = model.names[cls_id]
                
                # 更新統計
                frame_has_objects = True
                detection_stats['total_objects'] += 1
                detection_stats['object_classes'][class_name] = \
                    detection_stats['object_classes'].get(class_name, 0) + 1
                
                if cls_id == 0:  # person
                    frame_has_person = True
                    detection_stats['total_persons'] += 1
                    color = (0, 0, 255)  # 紅色框 - 人物
                else:
                    color = (0, 255, 0)  # 綠色框 - 其他物件
                
                # 繪製邊界框
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                
                # 繪製標籤
                label = f"{class_name}: {conf:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(annotated_frame, (x1, y1 - label_size[1] - 10), 
                            (x1 + label_size[0], y1), color, -1)
                cv2.putText(annotated_frame, label, (x1, y1 - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # 更新統計
        if frame_has_person:
            detection_stats['frames_with_person'] += 1
        if frame_has_objects:
            detection_stats['frames_with_objects'] += 1
        
        # 在影格上顯示統計資訊
        info_text = f"Frame: {frame_idx}/{total_frames} | Objects: {len(results[0].boxes) if results else 0}"
        cv2.putText(annotated_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 保存影格到影片
        if save_video and out is not None:
            out.write(annotated_frame)
        
        # 顯示影格
        if show_frames:
            cv2.imshow('YOLO Detection', annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # 每 100 幀輸出進度
        if detection_stats['total_frames_processed'] % 100 == 0:
            print(f"已處理: {detection_stats['total_frames_processed']} 幀 | "
                  f"檢測到人物: {detection_stats['frames_with_person']} 幀 | "
                  f"總物件數: {detection_stats['total_objects']}")
    
    # 清理
    cap.release()
    if out is not None:
        out.release()
    if show_frames:
        cv2.destroyAllWindows()
    
    # 輸出最終統計
    print("\n" + "=" * 70)
    print("📊 檢測結果統計")
    print("=" * 70)
    print(f"處理的影格數: {detection_stats['total_frames_processed']}")
    print(f"包含人物的影格: {detection_stats['frames_with_person']} "
          f"({detection_stats['frames_with_person']/detection_stats['total_frames_processed']*100:.1f}%)")
    print(f"包含物件的影格: {detection_stats['frames_with_objects']} "
          f"({detection_stats['frames_with_objects']/detection_stats['total_frames_processed']*100:.1f}%)")
    print(f"\n總檢測人物數: {detection_stats['total_persons']}")
    print(f"總檢測物件數: {detection_stats['total_objects']}")
    
    print(f"\n檢測到的物件類別:")
    for class_name, count in sorted(detection_stats['object_classes'].items(), 
                                    key=lambda x: x[1], reverse=True):
        print(f"  {class_name}: {count}")
    
    if save_video and output_video_path:
        print(f"\n✅ 標註後的影片已保存至: {output_video_path}")
    
    print("=" * 70)
    
    # 保存統計報告
    report_path = os.path.join(output_dir, f"{video_name}_detection_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("YOLO 物件檢測報告\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"影片: {video_name}\n")
        f.write(f"處理日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"信心度閾值: {conf_threshold}\n\n")
        f.write(f"處理的影格數: {detection_stats['total_frames_processed']}\n")
        f.write(f"包含人物的影格: {detection_stats['frames_with_person']} "
                f"({detection_stats['frames_with_person']/detection_stats['total_frames_processed']*100:.1f}%)\n")
        f.write(f"包含物件的影格: {detection_stats['frames_with_objects']} "
                f"({detection_stats['frames_with_objects']/detection_stats['total_frames_processed']*100:.1f}%)\n\n")
        f.write(f"總檢測人物數: {detection_stats['total_persons']}\n")
        f.write(f"總檢測物件數: {detection_stats['total_objects']}\n\n")
        f.write("檢測到的物件類別:\n")
        for class_name, count in sorted(detection_stats['object_classes'].items(), 
                                        key=lambda x: x[1], reverse=True):
            f.write(f"  {class_name}: {count}\n")
    
    print(f"📄 檢測報告已保存至: {report_path}\n")


def main():
    parser = argparse.ArgumentParser(description='YOLO 物件檢測腳本')
    parser.add_argument('--video', type=str, required=True,
                       help='影片路徑')
    parser.add_argument('--output', type=str, default='yolo_results',
                       help='輸出資料夾 (預設: yolo_results)')
    parser.add_argument('--conf', type=float, default=0.9,
                       help='信心度閾值 (預設: 0.9)')
    parser.add_argument('--no-save', action='store_true',
                       help='不保存標註後的影片')
    parser.add_argument('--show', action='store_true',
                       help='即時顯示檢測結果')
    parser.add_argument('--frame-skip', type=int, default=5,
                       help='處理間隔，每隔幾幀處理一次 (預設: 5)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        print(f"❌ 影片不存在: {args.video}")
        return
    
    detect_objects_in_video(
        video_path=args.video,
        output_dir=args.output,
        conf_threshold=args.conf,
        save_video=not args.no_save,
        show_frames=args.show,
        frame_skip=args.frame_skip
    )


if __name__ == "__main__":
    main()
