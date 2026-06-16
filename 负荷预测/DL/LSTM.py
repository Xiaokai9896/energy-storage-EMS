import torch
import torch.nn as nn

class LSTMLoadPredictor(nn.Module):
    """
    LSTM负荷预测模型
    对比你的车辆功率预测模型，主要差异：
    1. 输入特征维度不同（电力场景更多维）
    2. 输出为多步预测（未来24小时负荷）
    3. 可选加入Self-Attention机制
    """

    def __init__(self, input_dim, hidden_dim, num_layers, output_dim,
                 dropout=0.2, use_attention=False):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_attention = use_attention

        # 输入特征投影（可选，帮助维度对齐）
        self.input_projection = nn.Linear(input_dim, hidden_dim)

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # Self-Attention层（对应你简历中的Bahdanau Attention）
        if use_attention:
            self.attention = TemporalAttention(hidden_dim)

        # 输出层
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )

        # 参数统计
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"模型参数量: {total_params:,} (可训练: {trainable_params:,})")

    def forward(self, x):
        """
        输入: x shape = (batch, look_back, input_dim)
        输出: out shape = (batch, output_dim) 即预测未来output_dim步
        """
        # 投影到hidden维度
        x = self.input_projection(x)  # (batch, look_back, hidden_dim)

        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)
        # lstm_out: (batch, look_back, hidden_dim) — 所有时间步的输出
        # h_n: (num_layers, batch, hidden_dim) — 最后一个时间步的隐状态

        # 聚合时间维度信息
        if self.use_attention:
            # Attention加权聚合（对应你的Bahdanau Attention经验）
            context = self.attention(lstm_out)  # (batch, hidden_dim)
        else:
            # 简单取最后一个时间步
            context = lstm_out[:, -1, :]  # (batch, hidden_dim)

        # 全连接输出
        out = self.fc(context)  # (batch, output_dim)

        return out


class TemporalAttention(nn.Module):
    """
    时间维度注意力机制
    对应你简历中的"Bahdanau序列注意力机制"
    自动学习对不同历史时间步赋予不同权重
    """

    def __init__(self, hidden_dim):
        super().__init__()
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.scale = hidden_dim ** 0.5

    def forward(self, lstm_output):
        """
        lstm_output: (batch, seq_len, hidden_dim)
        返回: context (batch, hidden_dim)
        """
        Q = self.W_q(lstm_output)  # (batch, seq_len, hidden_dim)
        K = self.W_k(lstm_output)
        V = self.W_v(lstm_output)

        # 计算注意力权重
        scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale  # (batch, seq, seq)
        attn_weights = torch.softmax(scores, dim=-1)  # (batch, seq, seq)

        # 加权聚合
        context = torch.bmm(attn_weights, V)  # (batch, seq, hidden_dim)
        context = context[:, -1, :]  # 取最后时间步的上下文 (batch, hidden_dim)

        return context