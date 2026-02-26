#!/bin/bash
# 切割 normal.mp4 为3段的脚本

echo "=== 切割 normal.mp4 为3段 ==="

# 获取影片总时长
DURATION=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 deeplearning_test_data_1080p/normal.mp4)
echo "影片总时长: $DURATION 秒"

# 计算每段时长
SEGMENT_DURATION=$(echo "$DURATION / 3" | bc -l)
echo "每段时长: $SEGMENT_DURATION 秒"

# 创建输出目录
mkdir -p normal_videos

# 切割第1段 (0 到 1/3)
echo "切割第1段..."
ffmpeg -i deeplearning_test_data_1080p/normal.mp4 \
    -ss 0 \
    -t $SEGMENT_DURATION \
    -c copy \
    -y normal_videos/normal_part1.mp4

# 切割第2段 (1/3 到 2/3)
echo "切割第2段..."
ffmpeg -i deeplearning_test_data_1080p/normal.mp4 \
    -ss $SEGMENT_DURATION \
    -t $SEGMENT_DURATION \
    -c copy \
    -y normal_videos/normal_part2.mp4

# 切割第3段 (2/3 到 结束)
SECOND_SEGMENT_START=$(echo "$SEGMENT_DURATION * 2" | bc -l)
echo "切割第3段..."
ffmpeg -i deeplearning_test_data_1080p/normal.mp4 \
    -ss $SECOND_SEGMENT_START \
    -c copy \
    -y normal_videos/normal_part3.mp4

echo "✅ 切割完成！"
ls -lh normal_videos/
