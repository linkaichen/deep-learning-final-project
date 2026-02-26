"""
模型定義
定義 ConvLSTM 相關的模型架構
"""
import torch
import torch.nn as nn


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
        combined = torch.cat([x, h_prev], dim=1)  # concatenate along channel axis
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
        # 減少層數和通道數以避免記憶體問題
        self.convlstm1 = ConvLSTMCell(3, 16, 3)
        self.convlstm2 = ConvLSTMCell(16, 32, 3)
        self.convlstm3 = ConvLSTMCell(32, 64, 3)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        batch_size, seq_len, C, H, W = x.size()
        h1, c1 = self.convlstm1.init_hidden(batch_size, H, W)
        h2, c2 = self.convlstm2.init_hidden(batch_size, H, W)
        h3, c3 = self.convlstm3.init_hidden(batch_size, H, W)

        # 只遍歷序列中的幾個關鍵影格，例如每隔一格取一個，以減少計算量
        for t in range(0, seq_len, 2):
            h1, c1 = self.convlstm1(x[:, t], h1, c1)
            h2, c2 = self.convlstm2(h1, h2, c2)
            h3, c3 = self.convlstm3(h2, h3, c3)

        # 最後的隱藏狀態用於分類
        out = self.pool(h3)
        out = self.fc(out)

        return out


if __name__ == "__main__":
    # 測試模型 - 優先使用 MPS (Apple Silicon), 其次 CUDA, 最後 CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    model = ConvLSTMClassifier().to(device)
    print("模型已成功建立並移至", device)
    
    # 測試前向傳播
    batch_size = 2
    seq_len = 15
    channels = 3
    height, width = 256, 256
    
    dummy_input = torch.randn(batch_size, seq_len, channels, height, width).to(device)
    output = model(dummy_input)
    print(f"輸入形狀: {dummy_input.shape}")
    print(f"輸出形狀: {output.shape}")
