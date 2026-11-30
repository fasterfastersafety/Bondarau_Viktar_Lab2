"""Функции для графиков (единый стиль + повторяющиеся рисунки анализа остатков)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

GREEN, BLUE, RED, GRAY, YELLOW = "#21A038", "#0098F8", "#D64545", "#8C8C8C", "#F1E813"


def setup_style():
    """Единый стиль графиков: светлая сетка, без верхней и правой рамки, подписи по-русски."""
    sns.set_theme(style="whitegrid", context="notebook", palette=[GREEN, BLUE, "#7A4FE0", RED, GRAY, YELLOW])
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 100})


def rub_fmt(x, pos=None):
    """12345 -> '12 тыс' — компактные подписи осей в рублях."""
    return f"{x / 1000:.0f} тыс" if abs(x) >= 1000 else f"{x:.0f}"


def plot_residual_overview(y_true, y_pred, title=""):
    """
    Четыре стандартных графика анализа остатков (остаток = факт − прогноз, руб.):
      1) гистограмма остатков — смещены ли они от нуля, есть ли тяжёлые хвосты;
      2) остатки против прогноза — нет ли «воронки» (рост ошибки с ценой) и изгиба (недообучение);
      3) факт против прогноза — насколько точки лежат вдоль диагонали;
      4) относительная ошибка (в %) против прогноза — «воронка» уходит, если ошибка пропорциональна цене.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    res = y_true - y_pred
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    sns.histplot(res, bins=60, color=GREEN, ax=ax[0, 0])
    ax[0, 0].axvline(0, color=RED, ls="--")
    ax[0, 0].axvline(res.mean(), color=BLUE, ls=":")
    ax[0, 0].set(title="Распределение остатков", xlabel="Остаток (факт − прогноз), руб.", ylabel="Число объявлений")
    ax[0, 1].scatter(y_pred, res, s=6, alpha=.35, color=BLUE)
    ax[0, 1].axhline(0, color=RED, ls="--")
    ax[0, 1].set(title="Остатки против прогноза", xlabel="Прогноз, руб.", ylabel="Остаток, руб.")
    lim = max(y_true.max(), y_pred.max())
    ax[1, 0].scatter(y_pred, y_true, s=6, alpha=.35, color=GREEN)
    ax[1, 0].plot([0, lim], [0, lim], color=RED, ls="--")
    ax[1, 0].set(title="Факт против прогноза", xlabel="Прогноз, руб.", ylabel="Факт, руб.")
    ax[1, 1].scatter(y_pred, 100 * res / y_true, s=6, alpha=.35, color="#7A4FE0")
    ax[1, 1].axhline(0, color=RED, ls="--")
    ax[1, 1].set(title="Относительная ошибка против прогноза", xlabel="Прогноз, руб.", ylabel="(факт − прогноз) / факт, %")
    fig.suptitle(title)
    plt.show()


def error_by_group(y_true, y_pred, groups, title="", min_n=1):
    """
    Таблица ошибок по сегментам: n, MAE, смещение (среднее факт − прогноз) и MAPE.
    Положительное смещение = модель в среднем ЗАНИЖАЕТ цену сегмента.
    """
    d = pd.DataFrame({"y": np.asarray(y_true, float), "p": np.asarray(y_pred, float), "g": np.asarray(groups)})
    d["err"] = d.y - d.p
    d["ape"] = d.err.abs() / d.y * 100
    t = d.groupby("g", observed=True).agg(n=("err", "size"), MAE=("err", lambda s: s.abs().mean()),
                                         bias=("err", "mean"), MAPE=("ape", "mean"))
    t = t[t.n >= min_n].round(1)
    t.index.name = title
    return t
