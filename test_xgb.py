import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
df = pd.read_csv("UCI_Credit_Card.csv")
X = df.drop(['default.payment.next.month', 'ID'], axis=1)
y = df['default.payment.next.month']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
xgb.fit(X_train, y_train)
preds = xgb.predict(X_test)
print("XGBoost Baseline Accuracy:", accuracy_score(y_test, preds))
