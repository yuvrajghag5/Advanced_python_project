import pandas as pd 
import joblib
from clean_and_kmeans import df_train,features_scaled,scaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score


# training logistic regression model

X = df_train[features_scaled]
Y = df_train['label'] 

x_train, x_test, y_train, y_test = train_test_split(X, Y, stratify = Y, random_state = 42)
lr = LogisticRegression(class_weight = 'balanced', solver = 'liblinear', random_state = 42)
lr.fit(x_train, y_train)


# making predictions

y_pred = lr.predict(x_test)
y_prob = lr.predict_proba(x_test)[:,1]

auc = roc_auc_score(y_test, y_prob)
print(classification_report(y_test, y_pred))
print("\n Roc-AUC:", auc)

co_df = pd.DataFrame({'features' : features_scaled,'co-efficient' : lr.coef_[0]}).sort_values(by ='co-efficient',ascending = False)

print(co_df)


df_train['high_potential_prob'] = lr.predict_proba(X)[:, 1]

df_train.sort_values(
    by='high_potential_prob',
    ascending=False
).head(10)

joblib.dump(lr, "logistic_model.pkl")
joblib.dump(scaler, "scaler.pkl")