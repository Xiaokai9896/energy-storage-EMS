import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def train_model(model, train_loader, val_loader, n_epochs=100,
                learning_rate=1e-3, patience=15, device='cpu'):
    """
    完整的训练流程（含早停和学习率调度）
    返回训练好的模型和训练历史字典
    """
    model = model.to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    best_val_loss = np.inf
    patience_counter = 0
    best_model_state = None

    history = {
        'train_loss': [],
        'val_loss': [],
        'learning_rate': []
    }

    print(f"开始训练 (epochs={n_epochs}, lr={learning_rate}, patience={patience})")
    print(f"{'=' * 60}")

    for epoch in range(n_epochs):
        # 训练
        model.train()
        train_losses = []
        for batch_X, batch_Y in train_loader:
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_Y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)

        # 验证
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch_X, batch_Y in val_loader:
                batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
                pred = model(batch_X)
                loss = criterion(pred, batch_Y)
                val_losses.append(loss.item())
        avg_val_loss = np.mean(val_losses)

        current_lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['learning_rate'].append(current_lr)

        scheduler.step(avg_val_loss)

        # 早停
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or patience_counter == 0:
            print(f"Epoch {epoch+1:>3d}/{n_epochs} | "
                  f"Train Loss: {avg_train_loss:.6f} | "
                  f"Val Loss: {avg_val_loss:.6f} | "
                  f"LR: {current_lr:.2e} | "
                  f"Patience: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print(f"\n早停触发！Epoch {epoch+1}, 最优验证损失: {best_val_loss:.6f}")
            break

    model.load_state_dict(best_model_state)
    print(f"\n训练完成！最优验证损失: {best_val_loss:.6f}")
    return model, history


def plot_training_history(history, title_suffix=""):
    """绘制训练损失曲线和学习率曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history['train_loss'], label='训练损失', color='#2c3e50')
    ax1.plot(history['val_loss'], label='验证损失', color='#e74c3c')
    ax1.set_title(f'训练/验证损失曲线 {title_suffix}', fontsize=13)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history['learning_rate'], color='#3498db')
    ax2.set_title(f'学习率调度 {title_suffix}', fontsize=13)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Learning Rate')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'training_history{title_suffix}.png', dpi=150, bbox_inches='tight')
    plt.show()