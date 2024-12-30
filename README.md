# Regression with an Insurance Dataset

[Data / Данные](https://www.kaggle.com/competitions/playground-series-s4e12/data)

Does fitting log premiums improve relative errors?

Поможет ли логарифм взноса снизить относительную ошибку?

All results are local. Nothing was submitted to a competition.

Все результаты получены локально. Заявки на соревнования не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Проверка · RMSLE 1.049566

A random sample of 250,000 policies gave 160,000 fitting, 40,000 validation and 50,000 holdout rows. Boosting on log1p premiums won validation. The final fit uses all 1.2 million labels.

Из 250 000 случайно выбранных строк 160 000 использованы для обучения, 40 000 для выбора модели и 50 000 для контроля. По валидации победил бустинг с преобразованием log1p. Итоговое обучение использует все 1,2 млн строк.

| Validation / Валидация | RMSLE |
| --- | ---: |
| baseline | 1.175213 |
| linear | 1.172318 |
| median | 1.113192 |
| capped | 1.171459 |
| only_Age | 1.175276 |
| only_Gender | 1.175199 |
| only_Annual Income | 1.174272 |
| only_Marital Status | 1.175051 |
| only_Number of Dependents | 1.175202 |
| only_Education Level | 1.175228 |
| only_Occupation | 1.175168 |
| only_Health Score | 1.174291 |
| only_Location | 1.175213 |
| only_Policy Type | 1.175217 |
| only_Previous Claims | 1.174303 |
| only_Vehicle Age | 1.175205 |
| only_Credit Score | 1.174098 |
| only_Insurance Duration | 1.175200 |
| only_Customer Feedback | 1.174784 |
| tree4 | 1.169582 |
| tree8 | 1.146593 |
| tree14 | 1.143374 |
| extra | 1.144797 |
| small | 1.157253 |
| medium | 1.147257 |
| wide | 1.143514 |
| slow | 1.143270 |
| log_price | 1.049369 |
| cap_price | 1.142372 |
| robust | 1.083110 |
| pair | 1.145234 |
| three | 1.144823 |

## Reproduce / Повторить

Put the source files in `data/` and run from the repository root with Python 3.12. Outputs stay in `output/`.

Поместите исходные файлы в `data/` и выполните команды из корня проекта с Python 3.12. Результаты сохраняются в `output/`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_output.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
