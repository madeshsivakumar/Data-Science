import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


df = pd.read_csv("train.csv")   
print(df.head(), df.shape)

df.to_json("titanic.json", orient="records")   
df_json = pd.read_json("titanic.json")         
print(df_json.shape)

# 2. Pre-processing: missing values
print(df.isnull().sum())
df = df.drop(columns=["Cabin"])                                   
df["Age"] = df["Age"].fillna(df["Age"].median())                  
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])  
print(df.isnull().sum().sum(), "missing left")

# 3. Pre-processing: outliers (IQR method, capping)
q1, q3 = df["Fare"].quantile([0.25, 0.75])
iqr = q3 - q1
low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print("Fare outliers:", ((df["Fare"] < low) | (df["Fare"] > high)).sum())
df["Fare"] = df["Fare"].clip(low, high)

# 4. Filtering, sorting, grouping
print(df[(df["Sex"] == "female") & (df["Age"] > 30)].head())      
print(df.sort_values("Fare", ascending=False).head())             
print(df.groupby("Pclass")[["Age", "Fare", "Survived"]].mean())   

# 5. Feature scaling
cols = ["Age", "Fare"]
df[["Age_minmax", "Fare_minmax"]] = MinMaxScaler().fit_transform(df[cols])
df[["Age_std", "Fare_std"]] = StandardScaler().fit_transform(df[cols])
print(df[["Age", "Age_minmax", "Age_std", "Fare", "Fare_minmax", "Fare_std"]].head())
