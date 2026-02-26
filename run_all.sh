#!/bin/bash
# 一鍵執行所有處理流程的腳本

# 檢查是否有 --cleanup 參數
CLEANUP_ARG=""
if [[ "$1" == "--cleanup" ]]; then
    CLEANUP_ARG="--cleanup"
    echo "🗑️  訓練完成後將自動清理序列資料"
fi

echo "🚀 開始執行影片處理與模型訓練流程..."
echo ""

# 啟用 conda 環境
echo "📦 啟用 conda 環境: video_anomaly_detection"
eval "$(conda shell.bash hook)"
conda activate video_anomaly_detection

# 檢查環境是否成功啟用
if [ $? -ne 0 ]; then
    echo "❌ 無法啟用 conda 環境"
    echo "請先執行: conda env create -f environment.yml"
    exit 1
fi

echo "✅ 環境已啟用"
echo ""

# 步驟 1: 影片轉檔
echo "📹 步驟 1/4: 影片轉檔 (AVI → MP4)"
python 1_convert_videos.py
if [ $? -ne 0 ]; then
    echo "❌ 影片轉檔失敗"
    exit 1
fi
echo ""

# 步驟 2: 提取影格
echo "🎞️ 步驟 2/4: 提取影格"
python 2_extract_frames.py
if [ $? -ne 0 ]; then
    echo "❌ 影格提取失敗"
    exit 1
fi
echo ""

# 步驟 3: 產生序列資料
echo "📊 步驟 3/4: 產生序列資料"
python 3_generate_sequences.py
if [ $? -ne 0 ]; then
    echo "❌ 序列資料產生失敗"
    exit 1
fi
echo ""

# 步驟 4: 訓練模型（使用改進版 - 處理類別不平衡）
echo "🤖 步驟 4/4: 訓練模型（改進版 - 類別權重平衡）"
python 5_train_balanced.py $CLEANUP_ARG
if [ $? -ne 0 ]; then
    echo "❌ 模型訓練失敗"
    exit 1
fi
echo ""

echo "🎉 所有流程執行完畢！"
echo "訓練好的模型已儲存為: convlstm_classifier_balanced.pth"
echo ""
echo "💡 改進版模型特點："
echo "   - 使用類別權重平衡處理資料不平衡問題"
echo "   - 加入 Dropout 層防止過擬合"
echo "   - 使用早停機制提升泛化能力"
echo "   - 監控每個類別的準確率"


