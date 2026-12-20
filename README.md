# Regression-

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

loan_data= pd.read_excel('/content/loan_raw_data.xlsx')

loan_data

loan_data.info()

loan_data.head(10)

loan_data.describe(include='O')

loan_data.describe()

loan_data.isnull().sum()

loan_data.duplicated().any()

loan_data.shape

from sklearn.preprocessing import LabelEncoder

le= LabelEncoder()

cols= ['Gender', 'Married', 'Self_Employed', 'Education', 'Property_Area']

for i in cols:
  if loan_data[i].dtypes=='object':
    loan_data[i]= le.fit_transform(loan_data[i])

loan_data

loan_data.drop(columns=['Loan_Term_Months'], inplace=True)

loan_data.columns

for i in loan_data:
  if loan_data[i].dtypes!='object':
    sns.boxplot(loan_data[i])
    plt.title([i])
    plt.show()

loan_data['Self_Employed'].value_counts()

outliers=['Gender', 'Self_Employed', 'Applicant_Income']

loan_data.info()

for i in outliers:
  if loan_data[i].dtypes!='object':
    q1=loan_data[i].quantile(0.25)
    q3=loan_data[i].quantile(0.75)
    iqr= q3-q1
    lb= q1-1.5*iqr
    ub= q3+1.5*iqr

loan_data= loan_data[(loan_data[i]>lb)& (loan_data[i]<ub)]

for i in loan_data:
  if loan_data[i].dtypes!='object':
    sns.boxplot(loan_data[i])
    plt.title([i])
    plt.show()

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics import *

## split data in xand y

loan_data.info()

x = loan_data.drop(columns=['Loan_ID', 'Loan_Amount_000'])
y = loan_data['Loan_Amount_000']

x

x_train, x_test, y_train, y_test= train_test_split(x,y, test_size=0.3, random_state=42)

y_train

model= LinearRegression()

model.fit(x_train, y_train)

y_predict= model.predict(x_test)

y_predict

result= pd.DataFrame({'actual_values':y_test,'predicted_values':y_predict})

result['error']= y_test-y_predict

result

r2_score(y_test, y_predict)

mean_squared_error(y_test, y_predict)

mean_absolute_error(y_test, y_predict)

sns.regplot(x=y_predict, y=y_test, line_kws={'color':'red'})



























