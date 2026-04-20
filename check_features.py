import joblib
xgb = joblib.load('credit_card_final_model.pkl')
print(xgb.feature_names_in_)
