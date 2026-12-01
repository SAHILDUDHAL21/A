from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

for k in ['linear','poly','rbf','sigmoid']:
    model = SVC(kernel=k)
    model.fit(X_train, y_train)
    print(k, "Accuracy:", accuracy_score(y_test, model.predict(X_test))*100)

a = float(input("Sepal Length: "))
b = float(input("Sepal Width: "))
c = float(input("Petal Length: "))
d = float(input("Petal Width: "))

model = SVC(kernel='linear')
model.fit(X, y)

print("Flower:", iris.target_names[model.predict([[a,b,c,d]])[0]])