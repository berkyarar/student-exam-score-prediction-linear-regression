import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

df = pd.read_csv("2-multiplegradesdataset.csv")
print(df.head().to_string())
print(df.describe().to_string())
print(df.info(max_cols=None))
print(df.isnull().sum())

sns.pairplot(df)
plt.show()

print(df.corr(numeric_only=True).to_string())
heat_map=sns.heatmap(df.corr(numeric_only=True),annot=True)
plt.show()


print(sns.regplot(x=df["Study Hours"], y=df["Exam Score"]))
plt.show()


# INDEPENDENT AND DEPENDENT FEATURES

X=df[["Study Hours","Sleep Hours","Attendance Rate","Social Media Hours"]]
y=df["Exam Score"]


# train test split

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(X,y, test_size=0.25 ,random_state=15 )

from sklearn.preprocessing import StandardScaler

scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

from sklearn.linear_model import LinearRegression

regression=LinearRegression()
regression.fit(X_train,y_train)

print("Coefficient: ",regression.coef_)
print("Intercept: ",regression.intercept_)

first_predict=regression.predict(scaler.transform([[8,8,1,3]]))
print("first student score: ",first_predict)

# PREDİCTİON

y_predict_test=regression.predict(X_test)

from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

mse=mean_squared_error(y_test,y_predict_test)
mae=mean_absolute_error(y_test,y_predict_test)
rmse=np.sqrt(mse)
r2=r2_score(y_test,y_predict_test)

print("mse: ",mse)
print("mae: ",mae)
print("rmse: ",rmse)
print("r2 score: ",r2)


# adjusted r score

adjusted_r2_score=1-(1-r2)*(len(y_test)-1)/(len(y_test)-X_test.shape[1]-1)
print("adjusted r2 score :",adjusted_r2_score)


residuals=y_test-y_predict_test # arasındaki farkları gösterir tahmin ile gerçeğin

sns.displot(residuals,kind="kde")
plt.show()

students=[
    [12,3,100,1],
    [8,8,100,1],
    [2,12,20,9],
    [5,6,90,4],
    [7,4,100,4]
]

five_students=regression.predict(scaler.transform(students))
print(five_students)

