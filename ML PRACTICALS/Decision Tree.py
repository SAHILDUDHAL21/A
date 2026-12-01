import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

data = pd.read_csv("banknote.csv")
X, y = data.iloc[:, :-1].values, data.iloc[:, -1].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
print("Accuracy:", model.score(X_test, y_test) * 100)

pred = model.predict([[3.6216, 8.6661, -2.8073, -0.44699]])[0]
print("Banknote is", "Genuine" if pred == 0 else "Forged")
