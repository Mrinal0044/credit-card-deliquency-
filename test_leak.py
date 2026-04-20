import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("UCI_Credit_Card.csv")
X = df.drop(['default.payment.next.month', 'ID'], axis=1)
y = df['default.payment.next.month']

# DataLeakage SMOTE (SMOTE before split)
smote = SMOTE(random_state=42)
X_smote, y_smote = smote.fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X_smote, y_smote, test_size=0.2, random_state=42)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

preds = rf.predict(X_test)
print("RF Oversampled (target leakage) Accuracy:", accuracy_score(y_test, preds))

xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb.fit(X_train, y_train)
preds2 = xgb.predict(X_test)
print("XGB Oversampled (target leakage) Accuracy:", accuracy_score(y_test, preds2))
