import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

df_new = pd.read_csv('titanic_dataset_01.csv')
bool_cols = df_new.select_dtypes(include=['bool']).columns
df_new[bool_cols] = df_new[bool_cols].astype(int)
df_new = df_new.drop(columns=['alive','embark_town','class'])
df_new['family_size'] = df_new['sibsp'] + df_new['parch'] + 1

X = df_new.drop(columns='survived')
y = df_new['survived']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

cols_encode_train = X_train[['embarked','who']]
cols_encode_test = X_test[['embarked','who']]
cols = ['embarked','who']

encoder = OneHotEncoder(drop='first',sparse_output=False)
encoded_train = encoder.fit_transform(cols_encode_train)
encoded_test = encoder.transform(cols_encode_test)

encoded_df_train = pd.DataFrame(encoded_train,columns=encoder.get_feature_names_out(cols))
encoded_df_test = pd.DataFrame(encoded_test,columns=encoder.get_feature_names_out(cols))

# Reset index (VERY IMPORTANT)
X_train = X_train.reset_index(drop=True)
X_test = X_test.reset_index(drop=True)

encoded_df_train = encoded_df_train.reset_index(drop=True)
encoded_df_test = encoded_df_test.reset_index(drop=True)

# Concatenate
X_train = pd.concat([X_train, encoded_df_train], axis=1)
X_test = pd.concat([X_test, encoded_df_test], axis=1)

# Drop original categorical columns
X_train = X_train.drop(columns=cols)
X_test = X_test.drop(columns=cols)

# scaler = MinMaxScaler()
# X_train[['age','fare']] = scaler.fit_transform(X_train[['age','fare']])
# X_test[['age','fare']] = scaler.transform(X_test[['age','fare']])

scaled = X_train.columns[(X_train > 1).any()].tolist()
scaler = MinMaxScaler()

X_train[scaled] = scaler.fit_transform(X_train[scaled])
X_test[scaled] = scaler.transform(X_test[scaled])


#Part II models
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

#Logistic
lr = LogisticRegression(class_weight="balanced",max_iter=1000)
lr.fit(X_train,y_train)
lr_predict = lr.predict(X_test)

#Linear
lin = LinearRegression()
lin.fit(X_train,y_train)
lin_predict = lin.predict(X_test)
lin_predict = (lin_predict>0.5).astype(int)

#Random Forest
rf = RandomForestClassifier(n_estimators=300,max_depth=10,random_state=42)
rf.fit(X_train,y_train)
rf_predict = rf.predict(X_test)

#KNN
knn = KNeighborsClassifier(n_neighbors=8)
knn.fit(X_train,y_train)
knn_predict = knn.predict(X_test)

#Decision Tree
dt = DecisionTreeClassifier(max_depth=7)
dt.fit(X_train,y_train)
dt_predict = dt.predict(X_test)

from sklearn.metrics import accuracy_score

print("Logistic:", accuracy_score(y_test, lr_predict))
print("Linear:", accuracy_score(y_test, lin_predict))
print("Random Forest:", accuracy_score(y_test, rf_predict))
print("KNN:", accuracy_score(y_test, knn_predict))
print("Decision Tree:", accuracy_score(y_test, dt_predict))

from sklearn.metrics import classification_report

print(classification_report(y_test, rf_predict))