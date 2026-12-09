import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler

df = pd.read_csv("train.csv")   
df = df.drop(columns=["Cabin", "Name", "Ticket", "PassengerId"])
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Pclass"] = df["Pclass"].astype(str)   

print("Original Dataset:\n", df.head())
print("\nDataset Shape:", df.shape)

# Numerical features
num = ["Age", "Fare", "SibSp"]
X = df[num]
print("\nNumerical Features:\n", X.head())

# Standardization and normalization
std_df = pd.DataFrame(StandardScaler().fit_transform(X), columns=num)
norm_df = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=num)
print("\nStandardized Data:\n", std_df.head())
print("\nNormalized Data:\n", norm_df.head())

# Dummification
cat = ["Sex", "Embarked", "Pclass"]
dummy_df = pd.get_dummies(df[cat], dtype=int)
print("\nDummified Data:\n", dummy_df.head())

# Final dataset
final_df = pd.concat([std_df, dummy_df, df[["Survived"]]], axis=1)
print("\nFinal Processed Dataset:\n", final_df.head())
print("\nFinal Dataset Shape:", final_df.shape)

# Graphs
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1); X.boxplot(); plt.title("Before Standardization")
plt.subplot(1, 2, 2); std_df.boxplot(); plt.title("After Standardization")
plt.tight_layout(); plt.show()

norm_df.boxplot()
plt.title("Normalized Features"); plt.ylabel("Values")
plt.tight_layout(); plt.show()

dummy_df.sum().plot(kind="bar", figsize=(10, 5))
plt.title("Distribution of Dummy Variables"); plt.ylabel("Count")
plt.xticks(rotation=45); plt.tight_layout(); plt.show()

print("\nFeature Scaling and Dummification Completed Successfully!")
