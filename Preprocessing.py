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
# plt.figure(figsize=(15, 10))
# for i, col in enumerate(numerical_cols):
#     plt.subplot(3, 3, i+1)
#     sns.boxplot(x=train_df_nonull[col])
#     plt.title(f'Box plot of {col}')

# plt.tight_layout()
# plt.show()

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
train_df_nonull['Gender'] = train_df_nonull['Gender'].map(gender_map)
train_df_nonull['Heart Disease'] = train_df_nonull['Heart Disease'].map(heart_map)

# Get data values

print("Unique work_type values:", train_df_nonull['work_type'].unique())
# ['Private', 'Self-employed', 'Govt_job', 'children']

print(train_df_nonull[train_df_nonull['work_type'] == 'children']['Age'].value_counts().sort_index())
# There is One work_type = children ----> with Age 55  it will be Replaced With (mode )
train_df_nonull.loc[(train_df_nonull['work_type'] == 'children') & (train_df_nonull['Age'] > 18), 'work_type'] = None
train_df_nonull['work_type'] = train_df_nonull['work_type'].fillna(train_df_nonull['work_type'].mode()[0])


print("Unique smoking_status values:", train_df_nonull['smoking_status'].unique())

# 1. One-Hot Encoding for work_type and smoking_status
categorical_cols = ['work_type', 'smoking_status']
train_df_encoded = pd.get_dummies(train_df_nonull, columns=categorical_cols, prefix=categorical_cols, dtype=int)

# 2. Path A: Removing Cholesterol Outliers (IQR Method)
Q1 = train_df_encoded['Cholesterol'].quantile(0.25)
Q3 = train_df_encoded['Cholesterol'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

train_df_no_outliers = train_df_encoded[(train_df_encoded['Cholesterol'] >= lower_bound) & (train_df_encoded['Cholesterol'] <= upper_bound)]
train_df_no_outliers.to_csv('data/train_encoded_no_outliers.csv', index=False)

# 3. Path B: Keeping Cholesterol Outliers
train_df_with_outliers = train_df_encoded.copy()
train_df_with_outliers.to_csv('data/train_encoded_with_outliers.csv', index=False)

print("Preprocessing completed successfully.")
print(f"Path 1 (No Outliers) Shape: {train_df_no_outliers.shape}")
print(f"Path 2 (With Outliers) Shape: {train_df_with_outliers.shape}")



