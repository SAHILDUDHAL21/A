import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data = pd.read_csv("crash.csv")
X, y = data[['age', 'speed']].values, data['survived'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)
print("Accuracy:", model.score(X_test, y_test) * 100, "%")

a = float(input("Enter Age: "))
b = float(input("Enter Speed: "))

result = model.predict([[a, b]])
print("Survived" if result[0] == 1 else "Not Survived")
