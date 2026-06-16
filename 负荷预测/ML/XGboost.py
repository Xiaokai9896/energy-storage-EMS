import xgboost as xgb

# ============ XGBoost训练 ============
xgb_pipeline = LoadPredictionPipeline(
    model_type='xgb',
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,      # L1正则化
    reg_lambda=1.0,      # L2正则化
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=-1
)

xgb_pipeline.train(X_train, y_train)
xgb_results, xgb_pred = xgb_pipeline.evaluate(X_test, y_test)
xgb_pipeline.feature_importance(top_n=20)