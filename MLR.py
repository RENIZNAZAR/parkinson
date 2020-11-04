import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data = pd.read_csv('pd.csv')
print(data.head())

data_x = data.iloc[:,0:-1].values
data_y = data.iloc[:,-1].values
print(data_y)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state=8)

clf_lr = LogisticRegression()
clf_lr.fit(X_train, y_train)

print("Train Score:", clf_lr.score(X_train,y_train))
print("Test Score:", clf_lr.score(X_test,y_test))

pickle.dump(clf_lr, open('finalized_model.pkl','wb'))

model = pickle.load(open('finalized_model.pkl','rb'))
print(model.predict([[80, 1770000, 6000, 85]]))
