#!/usr/bin/env python
"""
Этап 3. Инференс на тестовой выборке.

Скрипт:
  1. загружает сохранённую модель (models/best_model.joblib) — ЕДИНЫЙ Pipeline «предобработка + Ridge»,
     который принимает сырые данные и сразу возвращает прогноз в рублях;
  2. читает СЫРУЮ тестовую выборку (кодировка и разделитель определяются автоматически);
  3. получает прогнозы функцией `predict`;
  4. считает R², MAE, RMSE на тесте без аномалий (оговорил с преподавателем);
  5. сохраняет в папку тестового файла:
        {имя_теста}_predicts.csv — исходный тест + колонка `predict` (в том же формате: кодировка, разделитель),
        {имя_теста}_metrics.txt  — одна строка: R2=...|MAE=...|RMSE=...

Запуск (из корня репозитория):
    python inference.py --test_path data/interim/test_raw.csv
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))          # чтобы joblib нашёл классы из modules/ (RentCleaner и др.)

from modules import config                                         # noqa: E402
from modules.data_io import read_raw, sniff_format, to_number     # noqa: E402
from modules.metrics import regression_report                      # noqa: E402

DEFAULT_MODEL = config.MODELS_DIR / "best_model.joblib"


def predict(model, df_raw):
    """
    Прогноз аренды (₽) по СЫРОМУ DataFrame.

    Служебные колонки (целевая `rent_rub`, если она есть, и старая `predict`) убираем: модель их не использует.
    Всю остальную предобработку (типы, очистка, признаки, пропуски, масштабирование) делает сам Pipeline внутри модели,
    используя только параметры, выученные на train.
    """
    features = df_raw.drop(columns=[c for c in (config.TARGET, config.PREDICT_COL) if c in df_raw.columns])
    return np.asarray(model.predict(features), dtype=float)


def main():
    parser = argparse.ArgumentParser(description="Инференс модели цены аренды на сырой тестовой выборке")
    parser.add_argument("--test_path", required=True, help="путь к СЫРОЙ тестовой выборке (.csv)")
    parser.add_argument("--model_path", default=str(DEFAULT_MODEL), help="путь к сохранённой модели (.joblib)")
    args = parser.parse_args()

    test_path = Path(args.test_path).resolve()
    model = joblib.load(args.model_path)
    df = read_raw(test_path)                                        # сырые строки, как в файле
    pred = predict(model, df)

    # --- метрики на тесте (строки с известной целью) ---
    y_true = to_number(df[config.TARGET]) if config.TARGET in df.columns else None
    if y_true is None or y_true.notna().sum() == 0:
        print("В тесте нет колонки rent_rub (или она пуста): метрики не считаются, сохраняются только прогнозы.")
        metrics_line = None
    else:
        known = y_true.notna().to_numpy()
        normal = known & (y_true.to_numpy() < config.RENT_ANOMALY_LIMIT)
        n_known = int(known.sum())
        n_normal = int(normal.sum())
        n_anom = n_known - n_normal
        limit_fmt = f"{config.RENT_ANOMALY_LIMIT:,}".replace(",", " ")

        if n_normal > 0:
            rep = regression_report(y_true[normal], pred[normal])
            metrics_line = f"R2={rep['R2']:.4f}|MAE={rep['MAE']:.2f}|RMSE={rep['RMSE']:.2f}"
            print(
                f"Метрики на тесте без битых записей "
                f"(rent < {limit_fmt}; {n_normal} из {n_known} объявлений, "
                f"исключено битых: {n_anom}): {metrics_line}"
            )
            if n_anom > 0:
                rep_all = regression_report(y_true[known], pred[known])
                print(
                    f"Справочно, на всех строках с целью ({n_known} объявлений, включая битые): "
                    f"R2={rep_all['R2']:.4f}|MAE={rep_all['MAE']:.2f}|RMSE={rep_all['RMSE']:.2f}"
                )
        else:
            rep_all = regression_report(y_true[known], pred[known])
            metrics_line = f"R2={rep_all['R2']:.4f}|MAE={rep_all['MAE']:.2f}|RMSE={rep_all['RMSE']:.2f}"
            print(f"Все известные цели >= {limit_fmt}: метрики по всем строкам ({n_known}): {metrics_line}")
            
    # --- сохранение: рядом с тестом, в том же формате (кодировка, разделитель) ---
    encoding, sep = sniff_format(test_path)
    stem = test_path.stem
    out_df = df.copy()
    out_df[config.PREDICT_COL] = np.round(pred, 2)
    predicts_path = test_path.parent / f"{stem}_predicts.csv"
    out_df.to_csv(predicts_path, sep=sep, encoding=encoding, index=False)
    print("Прогнозы сохранены:", predicts_path)

    if metrics_line is not None:
        metrics_path = test_path.parent / f"{stem}_metrics.txt"
        metrics_path.write_text(metrics_line + "\n", encoding="utf-8")
        print("Метрики сохранены: ", metrics_path)


if __name__ == "__main__":
    main()
