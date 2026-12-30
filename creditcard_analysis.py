import pandas as pd

df = pd.read_csv('creditcard.csv')

print(df.shape)
print(df.info())
print(df.isnull().sum())

print(df['Class'].value_counts())
print(df['Class'].value_counts(normalize=True)*100)

print(df.groupby('Class')['Amount'].mean())
print(df.groupby('Class')['Amount'].median())
print(df.groupby('Class')['Amount'].max())

print(df.groupby('Class')['Amount'].describe())

import matplotlib.pyplot as plt

normal = df[df['Class'] == 0]['Amount']
fraud = df[df['Class'] == 1]['Amount']

plt.boxplot(
    [normal.apply(lambda x: __import__('math').log1p(x)),
     fraud.apply(lambda x: __import__('math').log1p(x))],
    tick_labels=['Normal', 'Fraud']
)

plt.title('Transaction Amount Distribution')
plt.xlabel('Transaction Type')
plt.ylabel('Log(Amount + 1)')

plt.show(block=False)
plt.pause(1)
plt.close('all')

# 전체 거래 시간 범위
print("최초 거래 시간:", df['Time'].min())
print("최종 거래 시간:", df['Time'].max())

# 정상 거래와 이상거래의 평균 발생 시간
print(df.groupby('Class')['Time'].mean())

# 정상 거래와 이상거래의 중앙 발생 시간
print(df.groupby('Class')['Time'].median())

# 거래 발생 시간을 1시간 단위로 구분
df['Elapsed_Hour'] = (df['Time'] // 3600).astype(int)

print(df[['Time', 'Elapsed_Hour']].head(10))

# 시간대별 거래 현황
hourly = df.groupby('Elapsed_Hour').agg(
    total_transactions=('Class', 'count'),
    fraud_count=('Class', 'sum')
)

# 시간대별 이상거래 비율
hourly['fraud_rate'] = (
    hourly['fraud_count'] / hourly['total_transactions'] * 100
)

print(hourly)


import matplotlib.pyplot as plt

# 시간대별 이상거래 비율 그래프
plt.figure(figsize=(12, 5))

plt.plot(
    hourly.index,
    hourly['fraud_rate'],
    marker='o'
)

# 전체 이상거래 비율 표시
plt.axhline(
    y=0.172749,
    linestyle='--',
    label='Overall Fraud Rate'
)

plt.title('Fraud Rate by Elapsed Hour')
plt.xlabel('Elapsed Hour')
plt.ylabel('Fraud Rate (%)')

plt.xticks(range(0, 48, 2))
plt.legend()
plt.grid(alpha=0.3)

plt.show(block=False)
plt.pause(1)
plt.close('all')

# 6시간 단위로 구간 분류
df['Elapsed_6Hour'] = (df['Elapsed_Hour'] // 6) * 6

# 6시간 구간별 거래 현황
hourly_6 = df.groupby('Elapsed_6Hour').agg(
    total_transactions=('Class', 'count'),
    fraud_count=('Class', 'sum')
)

# 이상거래 비율 계산
hourly_6['fraud_rate'] = (
    hourly_6['fraud_count'] /
    hourly_6['total_transactions'] * 100
)

print(hourly_6)


from scipy.stats import chi2_contingency

# 시간 구간과 거래 유형의 교차표 생성
contingency_table = pd.crosstab(
    df['Elapsed_6Hour'],
    df['Class']
)

print("교차표")
print(contingency_table)

# 카이제곱 독립성 검정
chi2, p_value, dof, expected = chi2_contingency(
    contingency_table
)

print("카이제곱 통계량:", chi2)
print("p-value:", p_value)
print("자유도:", dof)

import numpy as np

n = contingency_table.sum().sum()

cramers_v = np.sqrt(
    chi2 / (n * min(
        contingency_table.shape[0] - 1,
        contingency_table.shape[1] - 1
    ))
)

print("Cramér's V:", cramers_v)

print(hourly_6[['total_transactions', 'fraud_count', 'fraud_rate']])

# 기대빈도를 데이터프레임으로 변환
expected_df = pd.DataFrame(
    expected,
    index=contingency_table.index,
    columns=contingency_table.columns
)

# 표준화 잔차 계산
residuals = (
    contingency_table - expected_df
) / np.sqrt(expected_df)

print(residuals)

# 거래금액 구간별 이상거래율

print(df['Amount'].describe())

bins = [0, 10, 50, 100, 500, float('inf')]

# 거래금액 구간 설정

labels = ['0~10', '10~50', '50~100', '100~500', '500+']

df['Amount_Group'] = pd.cut(
    df['Amount'],
    bins=bins,
    labels=labels,
    include_lowest=True
)

amount_analysis = df.groupby('Amount_Group', observed=False).agg(
    total_transactions=('Class', 'count'),
    fraud_count=('Class', 'sum')
)

amount_analysis['fraud_rate'] = (
    amount_analysis['fraud_count']
    / amount_analysis['total_transactions'] * 100
)

print(amount_analysis)

# V1~V28 변수 목록 만들기
v_columns = [f'V{i}' for i in range(1, 29)]

# 정상거래와 이상거래의 변수별 평균 비교
v_mean = df.groupby('Class')[v_columns].mean()

print(v_mean.T)

# 정상거래와 이상거래의 평균 차이 계산
mean_diff = (
    v_mean.loc[1] - v_mean.loc[0]
).abs()

# 차이가 큰 순서대로 정렬
mean_diff_sorted = mean_diff.sort_values(
    ascending=False
)

print(mean_diff_sorted)

import matplotlib.pyplot as plt
import seaborn as sns

top_features = ['V3', 'V14', 'V17', 'V12', 'V10']

for col in top_features:
    plt.figure(figsize=(8, 4))

    sns.boxplot(
        data=df,
        x='Class',
        y=col
    )

    plt.title(f'{col} Distribution by Class')
    plt.show(block=False)
    plt.pause(1)
    plt.close('all')
    
## 머신러닝 모델링

# 데이터 분리

from sklearn.model_selection import train_test_split

# 원본 변수만 사용
X = df.drop(
    columns=['Class', 'Elapsed_Hour', 'Elapsed_6Hour', 'Amount_Group']
)

# 정답 데이터
y = df['Class']

# 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(X_train.shape)
print(X_test.shape)

from sklearn.preprocessing import StandardScaler

# 표준화 객체 생성
scaler = StandardScaler()

# 학습 데이터로 기준을 학습하고 변환
X_train_scaled = scaler.fit_transform(X_train)

# 학습 데이터에서 구한 기준으로 테스트 데이터 변환
X_test_scaled = scaler.transform(X_test)

print(X_train_scaled.shape)
print(X_test_scaled.shape)

from sklearn.linear_model import LogisticRegression

# 모델 생성
model = LogisticRegression(max_iter=1000)

# 학습 데이터로 모델 학습
model.fit(X_train_scaled, y_train)

print("모델 학습 완료")

# 테스트 데이터 예측
y_pred = model.predict(X_test_scaled)

# 예측 결과 확인
print(y_pred[:20])

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# 혼동행렬 생성
cm = confusion_matrix(y_test, y_pred)

print(cm)

# 시각화
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Normal', 'Fraud']
)

display.plot(cmap='Blues')
plt.title('Confusion Matrix')
plt.show(block=False)
plt.pause(1)
plt.close('all')

# 클래스 가중치를 적용한 모델
model_weighted = LogisticRegression(
    max_iter=1000,
    class_weight='balanced'
)

# 모델 학습
model_weighted.fit(X_train_scaled, y_train)

# 예측
y_pred_weighted = model_weighted.predict(X_test_scaled)

# 성능 평가
print(classification_report(y_test, y_pred_weighted))

from sklearn.metrics import classification_report

# 이상거래일 확률 예측
y_proba = model_weighted.predict_proba(X_test_scaled)[:, 1]

# 임계값 0.3 적용
y_pred_03 = (y_proba >= 0.3).astype(int)

print("Threshold = 0.3")
print(classification_report(y_test, y_pred_03))

from sklearn.metrics import precision_score, recall_score, f1_score

thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]

for threshold in thresholds:

    y_pred_temp = (y_proba >= threshold).astype(int)

    precision = precision_score(y_test, y_pred_temp)
    recall = recall_score(y_test, y_pred_temp)
    f1 = f1_score(y_test, y_pred_temp)

    print(f"Threshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("-" * 30)
    
from sklearn.ensemble import RandomForestClassifier

# 랜덤 포레스트 모델 생성
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

# 모델 학습
rf_model.fit(X_train, y_train)

print("Random Forest 학습 완료")

from sklearn.metrics import classification_report

# 테스트 데이터 예측
rf_pred = rf_model.predict(X_test)

# 성능 평가
print(classification_report(y_test, rf_pred))

from sklearn.metrics import precision_score, recall_score, f1_score

# 이상거래 확률 예측
rf_proba = rf_model.predict_proba(X_test)[:, 1]

thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]

for threshold in thresholds:

    rf_pred_temp = (rf_proba >= threshold).astype(int)

    precision = precision_score(y_test, rf_pred_temp)
    recall = recall_score(y_test, rf_pred_temp)
    f1 = f1_score(y_test, rf_pred_temp)

    print(f"Threshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("-" * 30)
    
from sklearn.metrics import confusion_matrix

rf_pred_04 = (rf_proba >= 0.4).astype(int)

print(confusion_matrix(y_test, rf_pred_04))

from sklearn.metrics import average_precision_score

rf_ap = average_precision_score(y_test, rf_proba)

print("Random Forest PR-AUC:", rf_ap)

import pandas as pd

feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print(feature_importance.head(15))

from sklearn.inspection import permutation_importance

perm_result = permutation_importance(
    rf_model,
    X_test,
    y_test,
    scoring='average_precision',
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

perm_importance = pd.DataFrame({
    'Feature': X_test.columns,
    'Importance': perm_result.importances_mean
})

perm_importance = perm_importance.sort_values(
    by='Importance',
    ascending=False
)

print(perm_importance.head(15))

from sklearn.model_selection import train_test_split

X_train_new, X_val, y_train_new, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print("Train:", X_train_new.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

rf_model.fit(X_train_new, y_train_new)

rf_val_proba = rf_model.predict_proba(X_val)[:, 1]

from sklearn.metrics import precision_score, recall_score, f1_score

thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]

for threshold in thresholds:
    rf_val_pred = (rf_val_proba >= threshold).astype(int)

    precision = precision_score(y_val, rf_val_pred)
    recall = recall_score(y_val, rf_val_pred)
    f1 = f1_score(y_val, rf_val_pred)

    print(f"Threshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("-" * 30)
    
    from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)

# Test 데이터 이상거래 확률 예측
rf_test_proba = rf_model.predict_proba(X_test)[:, 1]

# 확정한 Threshold 적용
rf_test_pred = (rf_test_proba >= 0.4).astype(int)

# 성능 평가
print("Confusion Matrix")
print(confusion_matrix(y_test, rf_test_pred))

print("\nClassification Report")
print(classification_report(y_test, rf_test_pred))

print("PR-AUC:", average_precision_score(y_test, rf_test_proba))

print("Final Test PR-AUC:", average_precision_score(y_test, rf_test_proba))

# 전체 중복 행 개수
duplicate_count = df.duplicated().sum()

print("전체 데이터:", df.shape[0])
print("중복 데이터:", duplicate_count)
print("중복 비율:", duplicate_count / len(df) * 100, "%")

duplicate_rows = df[df.duplicated(keep=False)]

print(duplicate_rows['Class'].value_counts())

print(
    duplicate_rows.groupby('Class').size()
)

# Class를 제외한 모든 특성이 동일한 데이터끼리 그룹화
duplicate_label_check = (
    df.groupby(list(df.drop(columns=['Class']).columns))['Class']
    .nunique()
)

# 동일한 특성인데 Class가 서로 다른 그룹 확인
conflict_count = (duplicate_label_check > 1).sum()

print("레이블 충돌 그룹 수:", conflict_count)

# 각 데이터셋의 원본 행 인덱스 확인
train_idx = set(X_train_new.index)
val_idx = set(X_val.index)
test_idx = set(X_test.index)

# 중복 그룹에 속한 원본 행 인덱스
duplicate_idx = set(df[df.duplicated(keep=False)].index)

# 각 데이터셋에 포함된 중복 행 개수
print("Train 중복 행:", len(train_idx & duplicate_idx))
print("Validation 중복 행:", len(val_idx & duplicate_idx))
print("Test 중복 행:", len(test_idx & duplicate_idx))

# 각 데이터의 소속 구분
split_label = pd.Series(index=df.index, dtype='object')

split_label.loc[list(X_train_new.index)] = 'Train'
split_label.loc[list(X_val.index)] = 'Validation'
split_label.loc[list(X_test.index)] = 'Test'

# Class를 제외한 거래 특성으로 행별 고유 해시 생성
row_hash = pd.util.hash_pandas_object(
    df.drop(columns=['Class']),
    index=False
)

# 데이터셋별 소속과 해시 결합
leakage_check = pd.DataFrame({
    'hash': row_hash,
    'split': split_label
})

# 동일한 거래 특성이 여러 데이터셋에 존재하는 그룹 확인
split_count = leakage_check.groupby('hash')['split'].nunique()

leakage_groups = split_count[split_count > 1]

print("여러 데이터셋에 분산된 중복 그룹:", len(leakage_groups))





from sklearn.model_selection import GroupShuffleSplit
import pandas as pd

# 분석 변수와 정답 변수
X = df.drop(columns=['Class', 'Elapsed_Hour', 'Elapsed_6Hour', 'Amount_Group'])
y = df['Class']

# Class를 제외한 거래 특성으로 그룹 생성
groups = pd.util.hash_pandas_object(
    X,
    index=False
)

# 1차 분할: Train+Validation / Test
gss1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_val_idx, test_idx = next(
    gss1.split(X, y, groups=groups)
)

X_train_val = X.iloc[train_val_idx]
X_test = X.iloc[test_idx]

y_train_val = y.iloc[train_val_idx]
y_test = y.iloc[test_idx]

groups_train_val = groups.iloc[train_val_idx]

# 2차 분할: Train / Validation
gss2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, val_idx = next(
    gss2.split(
        X_train_val,
        y_train_val,
        groups=groups_train_val
    )
)

X_train_new = X_train_val.iloc[train_idx]
X_val = X_train_val.iloc[val_idx]

y_train_new = y_train_val.iloc[train_idx]
y_val = y_train_val.iloc[val_idx]

# 데이터 크기 확인
print("Train:", X_train_new.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# 각 데이터셋의 그룹 해시
train_groups = set(groups.iloc[train_val_idx][
    groups_train_val.index.isin(X_train_new.index)
])

val_groups = set(groups_train_val.iloc[val_idx])

test_groups = set(groups.iloc[test_idx])

# 데이터셋 간 공통 그룹 개수
print("Train-Test 중복:", len(train_groups & test_groups))
print("Train-Validation 중복:", len(train_groups & val_groups))
print("Validation-Test 중복:", len(val_groups & test_groups))

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

# 모델 학습
rf_model.fit(X_train_new, y_train_new)

# Validation 예측 확률
rf_val_proba = rf_model.predict_proba(X_val)[:, 1]

print("모델 학습 완료")

from sklearn.metrics import precision_score, recall_score, f1_score

thresholds = [0.1, 0.2, 0.3, 0.4, 0.5]

for threshold in thresholds:

    val_pred = (rf_val_proba >= threshold).astype(int)

    precision = precision_score(y_val, val_pred)
    recall = recall_score(y_val, val_pred)
    f1 = f1_score(y_val, val_pred)

    print(f"Threshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print("--------------------")
    
    from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)

# Test 데이터 예측
rf_test_proba = rf_model.predict_proba(X_test)[:, 1]

# Validation에서 선택한 threshold 적용
rf_test_pred = (rf_test_proba >= 0.3).astype(int)

# 혼동행렬
print("Confusion Matrix")
print(confusion_matrix(y_test, rf_test_pred))

# 분류 성능
print("\nClassification Report")
print(classification_report(y_test, rf_test_pred))

# PR-AUC (Average Precision)
ap_score = average_precision_score(y_test, rf_test_proba)

print("PR-AUC:", ap_score)

# 정상 거래와 이상거래 분포 시각화

class_counts = df['Class'].value_counts().sort_index()

plt.figure(figsize=(8, 5))
plt.bar(
    ['Normal (0)', 'Fraud (1)'],
    class_counts.values
)

plt.title('Distribution of Normal and Fraud Transactions')
plt.xlabel('Transaction Class')
plt.ylabel('Number of Transactions')

for i, count in enumerate(class_counts.values):
    plt.text(i, count, f'{count:,}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('images/fraud_distribution.png', dpi=300)
plt.show()

# 거래 금액별 이상거래 비율 시각화

amount_fraud_rate = df.groupby('Amount_Group')['Class'].mean() * 100

plt.figure(figsize=(9, 5))

plt.bar(
    amount_fraud_rate.index.astype(str),
    amount_fraud_rate.values
)

plt.title('Fraud Rate by Transaction Amount')
plt.xlabel('Transaction Amount Group')
plt.ylabel('Fraud Rate (%)')

for i, rate in enumerate(amount_fraud_rate.values):
    plt.text(i, rate, f'{rate:.3f}%', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('images/amount_analysis.png', dpi=300)
plt.show()

# 혼동행렬 시각화

from sklearn.metrics import confusion_matrix
import seaborn as sns

cm = confusion_matrix(y_test, rf_test_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt=',d',
    cmap='Blues',
    xticklabels=['Normal', 'Fraud'],
    yticklabels=['Normal', 'Fraud']
)

plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')

plt.tight_layout()
plt.savefig('images/confusion_matrix.png', dpi=300)
plt.show()

# Random Forest 변수 중요도 시각화

feature_importance = pd.Series(
    rf_model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

top_features = feature_importance.head(10).sort_values()

plt.figure(figsize=(9, 6))

plt.barh(
    top_features.index,
    top_features.values
)

plt.title('Top 10 Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Features')

plt.tight_layout()
plt.savefig('images/feature_importance.png', dpi=300)
plt.show()