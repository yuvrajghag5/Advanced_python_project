#Importing libaraies

import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler 
from sklearn.cluster import KMeans
from pandas.plotting import parallel_coordinates
import csv
import joblib




#Reading data stored in csv 

df = pd.read_csv(r"C:\Users\yuvra\OneDrive\Desktop\Codex\Python_for_data science\project\stackoverflow_users_with_tags.csv")



# Data analysis

# print(df.shape)
# print(df.isnull().sum())



#splitting the data for training and testing.

df_train, df_test = train_test_split(df, train_size = 0.5, random_state = 42)
# print(df_train.shape)
# print(df_train.head(10))

# df_test.to_csv("test_data.csv", index=False)

#Standardizing for K-means clustering

scaler = StandardScaler()
df_train[['reputation_std','badge_bronze_std','badge_silver_std','badge_gold_std']] = scaler.fit_transform(df_train[['reputation','badge_bronze','badge_silver','badge_gold']])
features = ['reputation','badge_bronze','badge_silver','badge_gold']
# print(df_train.head(10))
features_scaled = ['reputation_std','badge_bronze_std','badge_silver_std','badge_gold_std']



#applying K-means clustering

k = KMeans(n_clusters = 2, random_state = 42)
df_train['cluster'] = k.fit_predict(df_train[['reputation_std','badge_bronze_std','badge_silver_std','badge_gold_std']])
Kshow = df_train.groupby('cluster')[features_scaled].mean()
# print(Kshow)
# print(df_train['cluster'].head(10))
# print(df_train['cluster'].value_counts())



#plotting cluster 0 & 1 for analysis

# plot_df_train = df_train[['cluster','reputation_std','badge_gold_std','badge_silver_std','badge_bronze_std']]
# parallel_coordinates(plot_df_train, class_column = 'cluster', colormap = 'viridis')
# plt.title('Parallel Coordinates Plot of Features by Cluster')
# plt.ylabel('Standardized Value')
# plt.show()


#labeling Kmeans output 

Kshow['strength_score'] = Kshow.sum(axis=1)
# print(Kshow)

good_cand = Kshow['strength_score'].idxmax()
bad_cand = Kshow['strength_score'].idxmin()

df_train['label'] = df_train['cluster'].apply(lambda x: 1 if x == good_cand else 0)
# elite_rep = df_train['reputation'].quantile(0.99)
# df_train['label'] = ((df_train['cluster'] == 1) | (df_train['reputation'] >= elite_rep)).astype(int)
# print(f"\n labels {df_train['label'].value_counts()}")

label_show = df_train.groupby('label')[features].mean()
# print(f"\n after labeling \n {label_show}\n see below\n ")

# print(df_train['label'].head(10))




## Important codes 

# Scatter Plot for K-means clustering 


# centers = k.cluster_centers_
# plt.scatter(
#     df_train['badge_gold_std'],
#     df_train['badge_silver_std'],
#     df_train['badge_bronze_std'],
#     df_train['reputation_std'],
#     c=df_train['cluster']
# )
# plt.scatter(
#     centers[:, 0],
#     centers[:, 3],   
#     marker='.',
#     s=200
# )
# plt.xlabel('Reputation (standardized)')
# plt.ylabel('Gold Badge Count (standardized)')
# plt.title('Clusters with Centroids')
# plt.show()

