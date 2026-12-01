import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

data = pd.read_csv("Salary_positions.csv")
X, y = data[['Level']].values, data['Salary'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

poly = PolynomialFeatures(degree=4)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

model = LinearRegression()
model.fit(X_train_poly, y_train)
print("R2 Score:", model.score(X_test_poly, y_test))

for i in [11, 12]:
    result = model.predict(poly.transform([[i]]))
    print("Salary of Level", i, ":", result[0])
