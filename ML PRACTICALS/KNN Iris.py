from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test) * 100, "%")

a = float(input("Sepal Length: "))
b = float(input("Sepal Width: "))
c = float(input("Petal Length: "))
d = float(input("Petal Width: "))

print("Flower:", iris.target_names[model.predict([[a, b, c, d]])[0]])
