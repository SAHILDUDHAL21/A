import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

data = pd.read_csv("employee.csv").dropna()
X = data[['Income']]

inertia, scores = [], []

for k in range(2, 6):
    m = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    inertia.append(m.inertia_)
    scores.append(silhouette_score(X, m.labels_))

plt.plot(range(2, 6), inertia, marker='o')
plt.title("Elbow Method")
plt.xlabel("K")
plt.ylabel("Inertia")
plt.show()

plt.plot(range(2, 6), scores, marker='o')
plt.title("Silhouette Score")
plt.xlabel("K")
plt.ylabel("Score")
plt.show()

k = scores.index(max(scores)) + 2
print("Best K:", k)

m = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
data['Cluster'] = m.labels_
print(data)

n = float(input("Enter Employee Income: "))
print("Income Group:", m.predict(pd.DataFrame({'Income': [n]}))[0] + 1)