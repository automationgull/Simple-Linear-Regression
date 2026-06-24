import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model

df= pd.read_csv("D:/Pycharm/PythonProjectML/.venv/Data/SalaryPrediction.csv")
print(df.head())
print(df.info())
df.rename(columns={'Experience Years':'Experience_Years'}, inplace=True)

plt.scatter(df["Experience_Years"], df["Salary"], color="blue")
plt.xlabel("Experience_Years", color='green')
plt.ylabel("Salary", color='red')

#Train model
lr = linear_model.LinearRegression()
lr.fit(df[["Experience_Years"]], df.Salary)
plt.plot(
    df["Experience_Years"],
    lr.predict(df[["Experience_Years"]]),
    color="red"
)
plt.show()

lr.score(df[["Experience_Years"]], df.Salary)
