"""
Чтение и запись файлов выгрузки.

"""
import csv
from pathlib import Path

import pandas as pd


def sniff_format(path):
    
    """
    Определяет кодировку и разделитель CSV по содержимому файла.

    Кодировку пробуем в таком порядке: utf-8 (строгая — на «чужих» байтах она падает),
    затем cp1251 (типичная кодировка выгрузок из Windows-систем).
    Разделитель определяет csv.Sniffer по первой строке с заголовком.
    """
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    header = text.split("\n", 1)[0]
    sep = csv.Sniffer().sniff(header, delimiters=",;|\t").delimiter
    return encoding, sep


def read_raw(path):
    """
    Читает сырой файл как текст. Все значения — строки, пустая ячейка — пустая строка.
    Возвращает DataFrame со столбцами-строками, из него
    pipeline (RentCleaner) сам приводит типы, поэтому на вход модели годится именно такой DataFrame.
    """
    encoding, sep = sniff_format(path)
    return pd.read_csv(path, sep=sep, encoding=encoding, dtype=str, keep_default_na=False)


def write_raw(df, path, encoding="cp1251", sep="|"):
    """Записывает DataFrame-строк обратно в CSV в формате исходного файла (кодировка, разделитель)."""
    df.to_csv(path, sep=sep, encoding=encoding, index=False)


def to_number(series):
    """
    Превращает колонку в число, понимая «русский» формат из выгрузки:
    пробелы как разделитель тысяч («38 500»), неразрывный пробел, запятая как десятичный знак («51,7»).
    Пустая строка и нечитаемое значение превращаются в NaN.
    """
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = (
        series.astype("string")
        .str.replace(r"[\s ]", "", regex=True)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(cleaned, errors="coerce").astype(float)
