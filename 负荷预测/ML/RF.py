import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ============ 完整的随机森林负荷预测Pipeline ============

class LoadPredictionPipeline:
    """负荷预测完整流水线"""

    def __init__(self, model_type='rf', **model_params):
        self.model_type = model_type
        self.model_params = model_params
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None

    def create_model(self):
        """创建模型"""
        if self.model_type == 'rf':
            return RandomForestRegressor(**self.model_params)
        elif self.model_type == 'xgb':
            import xgboost as xgb
            return xgb.XGBRegressor(**self.model_params)
        elif self.model_type == 'lgbm':
            import lightgbm as lgb
            return lgb.LGBMRegressor(**self.model_params)

    def train(self, X_train, y_train):
        """训练模型"""
        self.feature_names = X_train.columns.tolist()
        self.model = self.create_model()
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X):
        """预测"""
        return self.model.predict(X)

    def evaluate(self, X_test, y_test):
        """评估模型"""
        y_pred = self.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        r2 = 1 - np.sum((y_test - y_pred)**2) / np.sum((y_test - np.mean(y_test))**2)

        # 最大绝对误差
        max_error = np.max(np.abs(y_test - y_pred))

        results = {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'R2': r2,
            'MaxError': max_error
        }

        print(f"\n{'='*45}")
        print(f" {self.model_type.upper()} 模型评估结果")
        print(f"{'='*45}")
        for key, val in results.items():
            if key in ['MAE', 'RMSE', 'MaxError']:
                print(f" {key:>10}: {val:>10.2f} kW")
            elif key == 'MAPE':
                print(f" {key:>10}: {val:>10.2f} %")
            elif key == 'R2':
                print(f" {key:>10}: {val:>10.4f}")

        return results, y_pred

    def feature_importance(self, top_n=20):
        """输出特征重要度"""
        if self.model is None:
            print("模型尚未训练")
            return

        importance = self.model.feature_importances_
        feat_imp = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(top_n)

        print(f"\nTop {top_n} 重要特征:")
        print(f"{'排名':>4} {'特征名':<35} {'重要度':>8}")
        print("-" * 50)
        for i, (_, row) in enumerate(feat_imp.iterrows()):
            print(f"{i+1:>4} {row['feature']:<35} {row['importance']:>8.4f}")

        # 可视化
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.barh(range(top_n), feat_imp['importance'].values[::-1],
                color='#3498db', alpha=0.8)
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(feat_imp['feature'].values[::-1])
        ax.set_xlabel('Feature Importance')
        ax.set_title(f'Top {top_n} Feature Importance ({self.model_type.upper()})')
        ax.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(f'feature_importance_{self.model_type}.png', dpi=150)
        plt.show()

        return feat_imp