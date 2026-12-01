from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

pca = PCA(n_components=2)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

model = LogisticRegression()
model.fit(X_train, y_train)
print("Accuracy:", model.score(X_test, y_test) * 100, "%")

a = float(input("Sepal Length: "))
b = float(input("Sepal Width: "))
c = float(input("Petal Length: "))
d = float(input("Petal Width: "))
new = pca.transform(sc.transform([[a, b, c, d]]))
print("Flower:", iris.target_names[model.predict(new)[0]])
