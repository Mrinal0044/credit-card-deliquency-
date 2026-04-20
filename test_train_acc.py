import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("UCI_Credit_Card.csv")
X = df.drop(['default.payment.next.month', 'ID'], axis=1)
y = df['default.payment.next.month']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
print("RF Train Acc:", accuracy_score(y_train, rf.predict(X_train)))
print("RF Test Acc :", accuracy_score(y_test, rf.predict(X_test)))

xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb.fit(X_train, y_train)
print("XGB Train Acc:", accuracy_score(y_train, xgb.predict(X_train)))
print("XGB Test Acc :", accuracy_score(y_test, xgb.predict(X_test)))
