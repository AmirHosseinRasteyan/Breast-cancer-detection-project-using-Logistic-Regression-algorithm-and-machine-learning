import pandas as pd
import numpy as np
import matplotlib.pyplot as ply
from sklearn import linear_model
from sklearn.model_selection import train_test_split



data = pd.read_csv('cancer.csv')

data = data.drop(['id'], axis=1)

data['diagnosis'] = data['diagnosis'].replace({'M': 0, 'B': 1})

y = data['diagnosis']
x = data.drop('diagnosis', axis=1)

x = ((x - np.min(x)) / (np.max(x) - np.min(x))) # Normalize inputs

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.15)

model = linear_model.LogisticRegression(max_iter=10000)

model.fit(x_train,y_train)

test = model.predict(x_test) 

print(test)

print(y_test)

Accuracy = model.score(x_test,y_test)

print(Accuracy)