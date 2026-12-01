from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

X = [[1000, 2], [1500, 3], [2000, 3], [2500, 4], [3000, 4]]
y = [20, 30, 35, 45, 50]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("R2 Score:", model.score(X_test, y_test))

a = float(input("Enter House Size: "))
b = int(input("Enter Bedrooms: "))

print("House Price:", model.predict([[a, b]])[0], "Lakhs")
