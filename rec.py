import pandas as pd
import joblib


df = pd.read_csv(r"C:\Users\yuvra\OneDrive\Desktop\Codex\Python_for_data science\project\test_data.csv")

# df = pd.read_csv(r"C:\Users\yuvra\OneDrive\Desktop\Codex\Python_for_data science\project\stackoverflow_users_with_tags.csv")


features = ['reputation','badge_bronze','badge_silver','badge_gold']
features_scaled = ['reputation_std','badge_bronze_std','badge_silver_std','badge_gold_std']



# print(df.info())



# load the model
model = joblib.load("logistic_model.pkl")
scaler = joblib.load("scaler.pkl")

df[features_scaled] = scaler.transform(df[features])


df['high_potential_prob'] = model.predict_proba(df[features_scaled])[:, 1]
df['prediction'] = (df['high_potential_prob'] >= 0.5).astype(int)

# df.sort_values('high_potential_prob', ascending=False).head(10)
# print(df['prediction'].value_counts())
# print(df[['high_potential_prob', 'prediction']].head())
# df.sort_values('high_potential_prob', ascending=False).head(10)

# print("MAX probability:", df['high_potential_prob'].max())
# print(df['high_potential_prob'].describe())
# print(df['high_potential_prob'].quantile([0.90, 0.95, 0.99]))


print(df.sort_values('high_potential_prob', ascending=False)[['display_name','reputation','badge_gold','high_potential_prob', 'prediction']].head(10))