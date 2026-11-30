"""Метрики качества регрессии (R², MAE, RMSE + дополнительные) в одном месте."""
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

def regression_report(y_true, y_pred):
    """
    Возвращает словарь метрик.
      R2, MAE, RMSE, MedAE, MAPE
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MedAE": float(np.median(np.abs(y_true - y_pred))),
        "MAPE_%": float(np.mean(np.abs(y_true - y_pred) / y_true) * 100),
    }
