import pandas as pd 

train_df = pd.read_csv('data/train_data.csv')
test_df = pd.read_csv('data/test_data.csv')

# (Train data preprocessing)

# Check The data  
print(train_df.info())
print("----------------------------------------------------------------")
print(train_df.head())
print("----------------------------------------------------------------")
print(train_df.describe())

# get The Null values  
print("Null values in train data:\n")
print(train_df.isnull().sum())

#Age                        4 -> Numerical  -> fill with Median (Not Affected By Outliers)  
#Gender                     6 -> Categorical -> fill with Mode
#work_type                  7 -> Categorical -> fill with Mode
#smoking_status             5 -> Categorical -> fill with Mode

#fill The Null Values in new dataframe 
train_df_nonull = train_df.copy()

#Fill Age with Median To Avoid The Outliers and Floating values 
train_df_nonull['Age'] = train_df_nonull['Age'].fillna(train_df_nonull['Age'].median())

#Fill Categorical Values with Mode
train_df_nonull['Gender'] = train_df_nonull['Gender'].fillna(train_df_nonull['Gender'].mode()[0])
train_df_nonull['work_type'] = train_df_nonull['work_type'].fillna(train_df_nonull['work_type'].mode()[0])
train_df_nonull['smoking_status'] = train_df_nonull['smoking_status'].fillna(train_df_nonull['smoking_status'].mode()[0])

print("----------------------------------------------------------------")
print("Null values in train data after filling:\n")
print(train_df_nonull.isnull().sum())

# Get The Outliers  
# find Box plot for numerical columns 

print("----------------------------------------------------------------")
print("Box plot for numerical columns:\n")

import matplotlib.pyplot as plt
import seaborn as sns

# Select numerical columns
numerical_cols = ['Age', 'BP', 'Cholesterol', 'Max HR', 'ST depression']

# Create box plots
plt.figure(figsize=(15, 10))
for i, col in enumerate(numerical_cols):
    plt.subplot(3, 3, i+1)
    sns.boxplot(x=train_df_nonull[col])
    plt.title(f'Box plot of {col}')

plt.tight_layout()
plt.show()

# -------------------------
# Label Encoding mappings
# -------------------------
gender_map = {
    'Male': 1,
    'Female': 0
}

heart_map = {
    'Yes': 1,
    'No': 0
}

# -------------------------
# Apply to TRAIN data
# -------------------------
train_df['Gender'] = train_df['Gender'].map(gender_map)
train_df['Heart Disease'] = train_df['Heart Disease'].map(heart_map)

