import numpy as np
import torch


def evaluate_model(model, test_loader, target_scaler, model_name="LSTM", device='cpu'):
    """
    评估LSTM模型，返回预测值、真实值和逐小时指标
    """
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch_X, batch_Y in test_loader:
            batch_X = batch_X.to(device)
            pred = model(batch_X).cpu().numpy()
            # 反标准化
            pred_original = target_scaler.inverse_transform(pred)
            target_original = target_scaler.inverse_transform(batch_Y.numpy())
            all_preds.append(pred_original)
            all_targets.append(target_original)

    all_preds = np.concatenate(all_preds, axis=0)      # (n_test, horizon)
    all_targets = np.concatenate(all_targets, axis=0)  # (n_test, horizon)

    # 逐小时评价
    print(f"\n{'=' * 65}")
    print(f" {model_name} - 逐步长预测评价")
    print(f"{'=' * 65}")
    print(f"{'步长':>6} {'MAE(kW)':>10} {'RMSE(kW)':>10} {'MAPE(%)':>10} {'R²':>10}")
    print("-" * 65)

    step_metrics = {}
    for step in range(all_preds.shape[1]):
        y_true = all_targets[:, step]
        y_pred = all_preds[:, step]

        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-6))) * 100
        r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)

        step_metrics[step + 1] = {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}
        print(f"  t+{step+1:>2d}h  {mae:>10.2f} {rmse:>10.2f} {mape:>10.2f} {r2:>10.4f}")

    # 整体评价（所有预测步长合并）
    y_true_flat = all_targets.flatten()
    y_pred_flat = all_preds.flatten()
    overall_mae = np.mean(np.abs(y_true_flat - y_pred_flat))
    overall_rmse = np.sqrt(np.mean((y_true_flat - y_pred_flat) ** 2))
    overall_mape = np.mean(np.abs((y_true_flat - y_pred_flat) / (y_true_flat + 1e-6))) * 100
    overall_r2 = 1 - np.sum((y_true_flat - y_pred_flat) ** 2) / np.sum((y_true_flat - np.mean(y_true_flat)) ** 2)

    print("-" * 65)
    print(f"  整体   {overall_mae:>10.2f} {overall_rmse:>10.2f} {overall_mape:>10.2f} {overall_r2:>10.4f}")

    return all_preds, all_targets, step_metrics


def plot_comparison(predictions_dict, targets, save_path='comparison.png'):
    """
    绘制多个模型预测对比图（例如对比基础LSTM和Attention LSTM）
    predictions_dict: {'Model1': pred_array, 'Model2': pred_array2}
    targets: 真实值数组 (n_test, horizon)
    """
    import matplotlib.pyplot as plt

    # 选取第一个测试样本的预测结果作为示例
    sample_idx = 0
    horizon = targets.shape[1]

    plt.figure(figsize=(12, 6))
    plt.plot(range(1, horizon + 1), targets[sample_idx], 'k-o', label='实际值', linewidth=2)

    colors = ['#e74c3c', '#3498db']
    for (name, pred), color in zip(predictions_dict.items(), colors):
        plt.plot(range(1, horizon + 1), pred[sample_idx], 'o--', color=color, label=name, linewidth=1.5)

    plt.xlabel('预测步长 (小时)', fontsize=12)
    plt.ylabel('负荷 (kW)', fontsize=12)
    plt.title('不同模型单样本预测对比', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()