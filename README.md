# Нейронные сети · МТИ

12 выполненных лабораторных работ. В каждой сохранены код, результаты запуска и выводы. Нажмите на название, чтобы посмотреть работу на GitHub, или откройте её в Colab для повторного запуска.

[Скачать все работы одним архивом](https://github.com/Decakeee/mti-neural-networks-labs/archive/refs/heads/main.zip)

| № | Работа | Что проверено | Запуск |
|---|---|---|---|
| 01 | [NumPy, pandas и перцептрон](lab_01.ipynb) | Две диагонали, расширение таблицы, фильтрация, масштабирование и XOR | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_01.ipynb) |
| 02 | [Распознавание цифр](lab_02.ipynb) | 97,71 % на 10 000 цифр MNIST. Проверка трёх отдельных рисунков | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_02.ipynb) |
| 03 | [Отзывы IMDb](lab_03.ipynb) | 88,08 % верных ответов, 11,92 % ошибок на 25 000 отзывах | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_03.ipynb) |
| 04 | [Генерация цифр WGAN-GP](lab_04.ipynb) | 750 вместо 1 000 шагов. Распознано 477 из 500 цифр при стандартном шуме и 500 из 500 при уменьшенном | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_04.ipynb) |
| 05 | [Вероятностная и регрессионная сети](lab_05.ipynb) | Подбор ширины гауссова ядра для PNN и GRNN на 2 400 заявках | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_05.ipynb) |
| 06 | [Удаление шума](lab_06.ipynb) | Свёрточный автоэнкодер повысил PSNR на 8,46 дБ относительно зашумлённых изображений | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_06.ipynb) |
| 07 | [Распознавание действий на видео](lab_07.ipynb) | CNN и LSTM верно классифицировали 68 из 75 роликов в тестовой части UCF101 из 10 классов | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_07.ipynb) |
| 08 | [Прогноз временного ряда](lab_08.ipynb) | [Анимация прогноза по шагам](data/forecast.gif), исторический курс USD/RUB и прогноз на 30 дней | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_08.ipynb) |
| 09 | [Крестики-нолики](lab_09.ipynb) | Минимакс, 40 000 учебных партий Q-агента и режим игры с человеком | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_09.ipynb) |
| 10 | [Промышленные аномалии](lab_10.ipynb) | Isolation Forest нашёл 49 из 52 отклонений после учёта нагрузки насоса | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_10.ipynb) |
| 11 | [Объяснение решений с SHAP](lab_11.ipynb) | Глобальный и локальный графики датчиков, карты вкладов пикселей для цифр 3 и 8 | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_11.ipynb) |
| 12 | [Генетический алгоритм](lab_12.ipynb) | Для случайного леса отобраны 7 из 13 признаков Wine. Тестовая macro-F1 составила 0,9765 | [Colab](https://colab.research.google.com/github/Decakeee/mti-neural-networks-labs/blob/main/lab_12.ipynb) |

## Как запустить

**Colab.** Перейдите по ссылке в последней колонке и выберите «Среда выполнения» → «Выполнить все». Для запуска кода может потребоваться вход в Google. Сохранённые результаты доступны прямо на GitHub.

**Kaggle.** Скачайте нужный файл `.ipynb` и импортируйте его в новый Notebook. Для № 8 при импорте отдельного файла включите Internet, чтобы загрузить CSV из этого репозитория. № 9 работает без сети. Чтобы сыграть, в последней ячейке задайте `PLAY = True`, выберите `SIDE = "X"` или `"O"` и запустите ячейку.

**На компьютере.** Из каталога проекта в отдельном окружении Python установите зависимости и запустите JupyterLab.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Ноутбуки независимы друг от друга. В № 6 и № 7 две части общего задания разделены для удобства. В № 6 используются зашумлённые оригиналы MNIST. В № 4 и № 6 модели обучаются с нуля. В № 7 извлечение признаков опирается на предобученную MobileNetV3 Small.

## Данные и воспроизводимость

- № 2, 3, 4 и 6 при первом запуске загружают MNIST или IMDb из хранилища Keras. № 7 загружает [405 видео UCF101](https://huggingface.co/datasets/sayakpaul/ucf101-subset) и веса MobileNetV3 Small, вместе около 182 МБ. Код сверяет контрольные суммы загрузок.
- В № 8 использован [ряд Банка России](https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1=01/01/2021&date_req2=31/12/2025&VAL_NM_RQ=R01235) за 2021–2025 годы. В [CSV](data/usd_rub_2021_2025.csv) записаны 1 237 значений в рублях за один доллар США. Пустые календарные дни заполняются предыдущим наблюдением в ноутбуке.
- Данные о заявках и промышленных датчиках синтетические. В № 11 изображения взяты из Digits, в № 12 использован Wine из scikit-learn.
- Все работы выполнены в отдельных ядрах Jupyter на CPU. Начальные состояния генераторов случайных чисел зафиксированы. Из-за версий библиотек и аппаратной платформы при повторении возможны небольшие различия в метриках и изображениях.
