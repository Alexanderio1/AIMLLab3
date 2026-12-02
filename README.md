# Лабораторная работа № 3. Кластеризация фиников

Сравнение K-means и иерархической кластеризации методом Уорда на признаках размера, формы и цвета плодов из **Date Fruit Datasets**. [Страница датасета на Kaggle](https://www.kaggle.com/datasets/muratkokludataset/date-fruit-datasets)

- [lab3.ipynb](lab3.ipynb) — выполненный отчёт с графиками, таблицами, пояснениями и выводами.
- [lab3.py](lab3.py) — полный листинг расчётов из приложения к отчёту.

Для сравнения выбраны три кластера по графику локтя и дендрограмме. При этом числе кластеров K-means показал силуэт **0,354**, метод Уорда — **0,319**. Оба метода выделили компактную группу тёмных вытянутых плодов. Метки сортов использованы для внешней оценки готовых разбиений.

## Запуск

Команды рассчитаны на Python 3.12. Выполнять из корня репозитория.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab lab3.ipynb
```

В PowerShell для активации используется `.\.venv\Scripts\Activate.ps1`.
В JupyterLab можно запустить все ячейки через **Run → Run All Cells**. Для запуска из терминала подходит `jupyter nbconvert --to notebook --execute --inplace lab3.ipynb`.

При первом вычислении ноутбук загружает ARFF в каталог `data/` и проверяет SHA-256. Формат и источник описаны в отчёте. Для повторного запуска используется скачанный файл. [Использованный файл ARFF](https://raw.githubusercontent.com/AsmaSyedTajuddin/Date_fruit_Classification/a251eaaf12440ab23eb72b1d83549cf9cbcf04e5/Date_Fruit_Datasets/Date_Fruit_Datasets.arff)
