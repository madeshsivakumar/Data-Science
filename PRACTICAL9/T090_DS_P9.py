import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

wine = load_wine()

df = pd.DataFrame(wine.data, columns=wine.feature_names)
df['target'] = wine.target

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)
print("Missing Values:", df.isnull().sum().sum())

X = df.drop('target', axis=1)
y = df['target']

X_scaled = StandardScaler().fit_transform(X)

pca = PCA()
X_pca = pca.fit_transform(X_scaled)

explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)
components = range(1, len(explained) + 1)

table = pd.DataFrame({'Variance %': explained * 100,
                      'Cumulative %': cumulative * 100},
                     index=[f'PC{i}' for i in components])

print("\nExplained Variance:")
print(table.round(2))


n_components = int(np.argmax(cumulative >= 0.95)) + 1
X_reduced = X_pca[:, :n_components]

print("\nNumber of Selected Components:", n_components)
print("Original Dataset Shape:", X_scaled.shape)
print("Reduced Dataset Shape:", X_reduced.shape)
print(f"Total Explained Variance: {cumulative[n_components - 1]:.2%}")

plt.figure(figsize=(8, 5))
plt.bar(components, explained, label='Individual')
plt.plot(components, cumulative, marker='o', color='black', label='Cumulative')
plt.axhline(y=0.95, color='red', linestyle='--', label='95% Variance')
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("PCA Explained Variance - Wine Dataset")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(8, 5))
for label, name in enumerate(wine.target_names):
    points = X_pca[y == label]
    plt.scatter(points[:, 0], points[:, 1], label=name.title(),
                edgecolors='black', alpha=0.7)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title(f"PCA 2D Visualization ({cumulative[1]:.1%} variance retained)")
plt.legend()
plt.grid()

plt.show()
