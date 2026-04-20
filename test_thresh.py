import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("UCI_Credit_Card.csv")
y = df['default.payment.next.month']
X = df.drop(['default.payment.next.month', 'ID'], axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_estimators=300, max_depth=5, learning_rate=0.03)
xgb.fit(X_train, y_train)

y_proba = xgb.predict_proba(X_test)[:, 1]

for thresh in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    preds = (y_proba >= thresh).astype(int)
    print(f"Threshold: {thresh}")
    print(f"Accuracy:  {accuracy_score(y_test, preds)*100:.2f}%")
    print(f"Precision: {precision_score(y_test, preds)*100:.2f}%")
    print(f"Recall:    {recall_score(y_test, preds)*100:.2f}%\n")
