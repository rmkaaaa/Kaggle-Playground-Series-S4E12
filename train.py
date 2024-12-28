from pathlib import Path
import json
import numpy as np
import pandas as pd
out = Path('output')
out.mkdir(exist_ok=True)
scores = {}
def log(name, value):
    scores[name] = float(value)
    print(name,round(value,7))
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
target, key = 'Premium Amount', 'id'
# %% Load labeled and unseen rows | Размеры таблиц
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
print(train.shape,test.shape)
# %% Check identifiers | Проверка ключей
assert train[key].is_unique and test[key].is_unique
print('Shared keys',train[key].isin(test[key]).sum())
# %% Check template order | Порядок строк шаблона
submission = pd.read_csv('data/sample_submission.csv')
assert submission.columns[1]==target and len(submission)==len(test)
assert test.id.equals(submission.id)
# %% Define the response | Целевая переменная
assert train[target].notna().all()
y = train[target].astype(float)
print(y.dtype)
# %% Fix the sampling scheme | Схема разбиения
def split(rows,seed):
    return train_test_split(rows,test_size=.2,random_state=seed,stratify=None)
# %% Reserve the holdout | Отложенная выборка
dev,hold = split(train.sample(250000, random_state=17).index,91)
fit,val = split(dev,92)
assert not set(dev)&set(hold)
print(len(fit),len(val),len(hold))
# %% Inspect training targets | Распределение цели
print(y.loc[fit].quantile([0,.5,.9,.99,.999,1]))
# %% Profile missing values | Пропуски
print(train.loc[fit].isna().mean().nlargest(8))
# %% Remove identifiers and labels | Исключение ключей и цели
raw = pd.concat([train,test],ignore_index=True).drop(columns=[key,target])
future = raw.index[len(train):]
x = raw.copy()
dt = pd.to_datetime(x.pop('Policy Start Date'))
print(x.shape)
# %% Derive year | Признак — год
x['year'] = dt.dt.year
print(x.loc[fit,'year'].isna().mean())
# %% Derive month | Признак — месяц
x['month'] = dt.dt.month
print(x.loc[fit,'month'].isna().mean())
# %% Derive weekday | Признак — день недели
x['weekday'] = dt.dt.weekday
print(x.loc[fit,'weekday'].isna().mean())
# %% Derive days | Признак — дни от начала 2019
x['days'] = (dt-pd.Timestamp("2019-01-01")).dt.days
print(x.loc[fit,'days'].isna().mean())
# %% Derive income | Признак — логарифм дохода
x['income'] = np.log1p(x["Annual Income"])
print(x.loc[fit,'income'].isna().mean())
# %% Derive claims_rate | Признак — частота обращений
x['claims_rate'] = x["Previous Claims"]/x["Insurance Duration"].clip(lower=1)
print(x.loc[fit,'claims_rate'].isna().mean())
# %% Derive start_age | Признак — возраст при оформлении
x['start_age'] = x.Age-x["Insurance Duration"]
print(x.loc[fit,'start_age'].isna().mean())
# %% Derive income_share | Признак — доход на человека
x['income_share'] = x["Annual Income"]/(1+x["Number of Dependents"])
print(x.loc[fit,'income_share'].isna().mean())
# %% Derive missing | Признак — число пропусков
x['missing'] = raw.isna().sum(axis=1)
print(x.loc[fit,'missing'].isna().mean())
# %% Derive risk_group | Признак — тариф и курение
x['risk_group'] = x["Policy Type"]+"_"+x["Smoking Status"]
print(x.loc[fit,'risk_group'].isna().mean())
# %% Identify discrete fields | Категориальные поля
cats = x.select_dtypes(exclude='number').columns
print(list(cats))
# %% Learn categories on fitting rows | Словарь обучающей части
def encode(rows):
    frame = x.copy()
    for c in cats:
        values = frame[c].fillna('missing').astype(str)
        counts = values.loc[rows].value_counts()
        order = counts[counts>=5].index
        frame[c] = values.map(dict(zip(order,range(len(order))))).fillna(-1)
    return frame.astype(np.float32).fillna(-1)
X = encode(fit)
print(X.shape)
# %% Check numeric consistency | Проверка чисел
assert np.isfinite(X.to_numpy()).all()
print('Duplicate features',X.loc[fit].duplicated().sum())
# %% Define validation metric | Метрика сравнения
def metric(rows,p,t=.5):
    return root_mean_squared_error(np.log1p(y.loc[rows]),np.log1p(p))
preds, models = {}, {}
def record(name,p):
    preds[name] = p
    log(name,metric(val,p))
# %% Fit independent candidates | Обучение моделей
def predict(recipe,frame,rows,dest):
    model,columns,mode = recipe
    labels = y.loc[rows]
    if mode=='log':
        labels = np.log1p(labels)
    if mode=='cap':
        labels = labels.clip(upper=labels.quantile(.995))
    model.fit(frame.loc[rows,columns],labels)
    p = model.predict(frame.loc[dest,columns])
    return np.maximum(0,np.expm1(p) if mode=='log' else p)

def run(name,model,columns=X.columns,mode='raw'):
    models[name] = model, columns,mode
    record(name,predict(models[name],X,fit,val))
# %% Constant baseline | Постоянный прогноз
run('baseline',DummyRegressor())
# %% Fit the linear baseline | Линейная модель
run('linear',make_pipeline(StandardScaler(),Ridge(alpha=10)))
# %% Test median pricing | Медианная цена
run('median',DummyRegressor(strategy='median'))
# %% Shrink price outliers | Ограничение крупных взносов
run('capped',make_pipeline(StandardScaler(),Ridge(alpha=10)),mode='cap')
# %% Build shallow probes | Проверка отдельных факторов
def probe(c):
    model = DecisionTreeRegressor(max_depth=4,min_samples_leaf=60,random_state=9)
    record('only_'+c,predict((model,[c],'raw'),X,fit,val))
# %% Test Age alone | Отдельный признак Age
probe('Age')
# %% Test Gender alone | Отдельный признак Gender
probe('Gender')
# %% Test Annual Income alone | Отдельный признак Annual Income
probe('Annual Income')
# %% Test Marital Status alone | Отдельный признак Marital Status
probe('Marital Status')
# %% Test Number of Dependents alone | Отдельный признак Number of Dependents
probe('Number of Dependents')
# %% Test Education Level alone | Отдельный признак Education Level
probe('Education Level')
# %% Test Occupation alone | Отдельный признак Occupation
probe('Occupation')
# %% Test Health Score alone | Отдельный признак Health Score
probe('Health Score')
# %% Test Location alone | Отдельный признак Location
probe('Location')
# %% Test Policy Type alone | Отдельный признак Policy Type
probe('Policy Type')
# %% Test Previous Claims alone | Отдельный признак Previous Claims
probe('Previous Claims')
# %% Test Vehicle Age alone | Отдельный признак Vehicle Age
probe('Vehicle Age')
# %% Test Credit Score alone | Отдельный признак Credit Score
probe('Credit Score')
# %% Test Insurance Duration alone | Отдельный признак Insurance Duration
probe('Insurance Duration')
# %% Test Customer Feedback alone | Отдельный признак Customer Feedback
probe('Customer Feedback')
# %% Tree depth 4 | Дерево глубины 4
run('tree4',DecisionTreeRegressor(max_depth=4,min_samples_leaf=25,random_state=9))
# %% Tree depth 8 | Дерево глубины 8
run('tree8',DecisionTreeRegressor(max_depth=8,min_samples_leaf=25,random_state=9))
# %% Tree depth 14 | Дерево глубины 14
run('tree14',DecisionTreeRegressor(max_depth=14,min_samples_leaf=25,random_state=9))
# %% Average randomized trees | Случайные пороги
run('extra',ExtraTreesRegressor(n_estimators=16,min_samples_leaf=25,max_features=.8,random_state=9))
# %% Define boosting parameters | Параметры бустинга
def boost(leaves=15,steps=80,rate=.1,penalty=1):
    return HistGradientBoostingRegressor(max_leaf_nodes=leaves,max_iter=steps,learning_rate=rate,
        l2_regularization=penalty,early_stopping=False,random_state=9)
# %% Boosting small | Бустинг — малые деревья
run('small',boost(7,60))
# %% Boosting medium | Бустинг — увеличение глубины
run('medium',boost(15,90))
# %% Boosting wide | Бустинг — больше листьев
run('wide',boost(31,100))
# %% Boosting slow | Бустинг — снижение шага
run('slow',boost(31,160,.055))
# %% Log price target | Логарифм цены
run('log_price',boost(),mode='log')
# %% Cap the top half percent | Ограничение верхних цен
run('cap_price',boost(31,100),mode='cap')
# %% Blend log and clipped fits | Смесь устойчивых оценок
record('robust',(preds['log_price']+preds['cap_price'])/2)
# %% Blend two boosters | Смесь бустингов
mix = {'pair':['medium','slow'],'robust':['log_price','cap_price']}
record('pair',np.mean([preds[n] for n in mix['pair']],axis=0))
# %% Diversify with Extra Trees | Добавление Extra Trees
mix['three'] = ['medium','wide','extra']
record('three',np.mean([preds[n] for n in mix['three']],axis=0))
# %% Choose by validation | Выбор модели
best = min([*models,*mix],key=scores.get)
chosen = mix.get(best,[best])
print(best,chosen)
# %% Inspect validation errors | Ошибки валидации
def diagnose(rows,p):
    print('MAE',mean_absolute_error(y.loc[rows],p))
    print(pd.Series(p-y.loc[rows]).groupby(pd.qcut(y.loc[rows],5,duplicates='drop'),observed=True).mean())
diagnose(val,preds[best])
# %% Refit without holdout | Обучение без отложенной части
def refit(rows,dest):
    frame = encode(rows)
    return np.mean([predict(models[n],frame,rows,dest) for n in chosen],axis=0)
p = refit(dev,hold)
# %% Measure holdout performance | Итоговая оценка
log('holdout',metric(hold,p))
diagnose(hold,p)
# %% Use all labeled rows | Обучение на всех метках
test_p = refit(train.index,future)
assert len(test_p)==len(test) and np.isfinite(test_p).all()
print(len(test_p))
# %% Save ordered predictions | Экспорт по порядку
submission[target] = test_p
submission.to_csv(out/'submission.csv',index=False)
# %% Save the experiment log | Сохранение журнала
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(len(scores))
