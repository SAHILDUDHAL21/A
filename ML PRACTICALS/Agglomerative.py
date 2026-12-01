from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

X, y = make_blobs(n_samples=100, centers=3, random_state=42)

model = AgglomerativeClustering(n_clusters=3)
labels = model.fit_predict(X)

print("Cluster Labels:", labels)
print("Silhouette Score:", silhouette_score(X,labels))
