import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder


df = sns.load_dataset('titanic')

#Removing the NULL string value columns
df_new = df.drop(columns='deck')
df_new = df_new.dropna(subset=['embarked','embark_town'])

#Filling NULL values with average mean
df_new['age'] = df['age'].fillna(df['age'].mean())

#converting income to log for outliers
df_new['fare'] = np.log1p(df['fare'])

#Converting true/false ,yes/no , male/female to numbers
df_new['is_female'] = df_new['sex'].map({'female':1,'male':0})
df_new = df_new.drop(columns='sex')
df_new['alive'] = df_new['alive'].map({'yes':1,'no':0})


#new column
# df_new['family_size'] = df_new['sibsp']+ df_new['parch']

# plt.figure(figsize=(10,8))
# sns.histplot(data=df_new,x='age',bins=20,kde=True)
# plt.title("Distribution of Passengers Age in Titanic")
# plt.xlabel('Age')
# plt.ylabel('Count')
# plt.show()

#Correlation Matrix
# df_new_num = df_new.select_dtypes(include=['number'])
# corr_matrix = df_new_num.corr()
# plt.figure(figsize=(10,8))
# sns.heatmap(corr_matrix,annot=True,cmap='coolwarm',vmin=-1,vmax=1)
# plt.title("Correlation between Titanic Columns")
# plt.show()

#Count plot
# sns.countplot(data=df_new,x='survived')
# plt.title("Survived 0 or 1")
# plt.show()

# bar plot
# plt.figure(figsize=(10,8))
# sns.barplot(data=df_new,x='pclass',y='survived',hue='sex')
# plt.title("Survival Rate by Class and geneder")
# plt.ylabel("Survival Probability")
# plt.show()

#age distribution kde plot
# plt.figure(figsize=(10,6))
# sns.kdeplot(data=df_new[df_new['survived']==1],x='age',label='survived',fill=True)
# sns.kdeplot(data=df_new[df_new['survived']==0],x='age',label='Did not survived',fill=True)
# plt.title("Age Distribution: Survived vs Deceased")
# plt.legend()
# plt.show()

#age pointplot
# plt.figure(figsize=(10,6))
# sns.pointplot(data=df_new,x='family_size',y='survived')
# plt.title("Survival Probability based on family Size")
# plt.show()

#point plot
# plt.figure(figsize=(10,8))
# sns.pointplot(data=df_new,x='pclass',y='survived')
# plt.title("Survived based on pclass")
# plt.show()

#boxplot
# plt.figure(figsize=(10,8))
# sns.boxplot(data=df,x='fare')
# plt.title('Fare Boxplot')
# plt.xlabel("Fare")
# plt.show()

#Histplot
# plt.figure(figsize=(10,6))
# sns.histplot(data=df,x='fare',kde=True)
# plt.xlabel("Fare")
# plt.show()


# print(df_new[['embarked','who','embark_town']])
# print(df_new.info())
df_new.to_csv("titanic_dataset_01.csv",index=False)

print(df_new['embarked','who','embark_town'])