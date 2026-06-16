import warnings
warnings.filterwarnings('ignore')

import torch
import matplotlib.pyplot as plt

from LSTM import LSTMLoadPredictor
from data_utils import generate_electricity_data, prepare_lstm_data
from train import train_model, plot_training_history
from evaluate import evaluate_model, plot_comparison

# 设置中文字体和设备
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# ==================== 固定超参数 ====================
LOOK_BACK = 24
FORECAST_HORIZON = 24
HIDDEN_DIM = 64
NUM_LAYERS = 2
DROPOUT = 0.2
BATCH_SIZE = 64
N_EPOCHS = 100
LEARNING_RATE = 1e-3
PATIENCE = 15

# ==================== 1. 生成数据并准备DataLoader ====================
print("步骤1: 生成模拟数据...")
df = generate_electricity_data(n_days=365)

print("\n步骤2: 准备LSTM数据（特征工程、标准化、滑动窗口、DataLoader）...")
(train_loader, val_loader, test_loader,
 feat_scaler, tgt_scaler, input_dim) = prepare_lstm_data(
    df,
    look_back=LOOK_BACK,
    forecast_horizon=FORECAST_HORIZON,
    train_ratio=0.7,
    val_ratio=0.15,
    batch_size=BATCH_SIZE
)

# ==================== 2. 创建两个模型 ====================
print("\n步骤3: 创建模型...")
model_basic = LSTMLoadPredictor(
    input_dim=input_dim,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    output_dim=FORECAST_HORIZON,
    dropout=DROPOUT,
    use_attention=False
)

model_attn = LSTMLoadPredictor(
    input_dim=input_dim,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    output_dim=FORECAST_HORIZON,
    dropout=DROPOUT,
    use_attention=True
)

# ==================== 3. 训练基础LSTM ====================
print("\n" + "=" * 50)
print("模型1: 基础LSTM（取最后时间步）")
print("=" * 50)
model_basic, hist_basic = train_model(
    model_basic, train_loader, val_loader,
    n_epochs=N_EPOCHS, learning_rate=LEARNING_RATE,
    patience=PATIENCE, device=device
)
plot_training_history(hist_basic, title_suffix="_basic")

# ==================== 4. 训练LSTM+Attention ====================
print("\n" + "=" * 50)
print("模型2: LSTM + Self-Attention")
print("=" * 50)
model_attn, hist_attn = train_model(
    model_attn, train_loader, val_loader,
    n_epochs=N_EPOCHS, learning_rate=LEARNING_RATE,
    patience=PATIENCE, device=device
)
plot_training_history(hist_attn, title_suffix="_attn")

# ==================== 5. 评估两个模型 ====================
print("\n步骤5: 在测试集上评估...")
preds_basic, targets, _ = evaluate_model(
    model_basic, test_loader, tgt_scaler,
    model_name="基础LSTM", device=device
)
preds_attn, _, _ = evaluate_model(
    model_attn, test_loader, tgt_scaler,
    model_name="LSTM+Attention", device=device
)

# ==================== 6. 可视化对比 ====================
plot_comparison(
    {"基础LSTM": preds_basic, "LSTM+Attention": preds_attn},
    targets,
    save_path='model_comparison.png'
)

print("\n全部流程完成！")