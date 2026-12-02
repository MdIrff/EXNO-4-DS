# EXNO:4-DS

## AIM
To read the given data and perform Feature Scaling and Feature Selection, and save the processed data to files.

## ALGORITHM
- **STEP 1:** Read the given data (`bmi.csv`).
- **STEP 2:** Clean the data set using the data cleaning process (check for null values and duplicates).
- **STEP 3:** Apply Feature Scaling to the features in the data set.
- **STEP 4:** Apply Feature Selection to the features in the data set.
- **STEP 5:** Save the data to files.

## FEATURE SCALING
1. **Standard Scaler:** Also called Z-score normalization. It calculates the z-score of each value and replaces the value with it. The features are rescaled to have mean (x̄) = 0 and standard deviation (σ) = 1.
2. **MinMaxScaler:** Scales each feature to the range 0 to 1 using the feature's minimum and maximum values.
3. **Normalizer:** Scales each *row* (sample) individually so that it has unit norm (length 1).
4. **Maximum Absolute Scaler:** Divides every observation by the maximum absolute value of the variable. The values then lie within the range -1 to 1.
5. **RobustScaler:** Subtracts the median and divides by the interquartile range (75th percentile - 25th percentile), which makes it resistant to outliers.

## FEATURE SELECTION
Feature selection is the process of finding the best set of features that allows one to build useful models. Selecting the best features helps the model perform well.

The feature selection techniques used are:
1. **Filter Method:** `SelectKBest` with `f_classif` (ANOVA F-test)
2. **Wrapper Method:** `RFE` (Recursive Feature Elimination) with a Random Forest estimator
3. **Embedded Method:** Feature importance from a `RandomForestClassifier`

## DATASET
BMI dataset (`bmi.csv`): 500 rows, 4 columns, no missing values.

| Column | Type | Description |
|--------|------|-------------|
| Gender | categorical | Male / Female |
| Height | int | Height in cm |
| Weight | int | Weight in kg |
| Index | int | BMI category label (0 to 5), used as the target |

Source: https://raw.githubusercontent.com/DHINESH-SEC/EXNO-4-DS/main/bmi.csv

## REQUIREMENTS
- Python 3.13
- pandas, numpy, scikit-learn, matplotlib, seaborn

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## CODING AND OUTPUT

### 1. Import libraries and read the data
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    Normalizer,
    MaxAbsScaler,
    RobustScaler,
    LabelEncoder
)

from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv(
    "https://raw.githubusercontent.com/DHINESH-SEC/EXNO-4-DS/main/bmi.csv"
)

df.head()
```
```
   Gender  Height  Weight  Index
0    Male     174      96      4
1    Male     189      87      2
2  Female     185     110      4
3  Female     195     104      3
4    Male     149      61      3
```

```python
df.shape
```
```
(500, 4)
```

```python
df.info()
```
```
<class 'pandas.DataFrame'>
RangeIndex: 500 entries, 0 to 499
Data columns (total 4 columns):
 #   Column  Non-Null Count  Dtype
---  ------  --------------  -----
 0   Gender  500 non-null    str
 1   Height  500 non-null    int64
 2   Weight  500 non-null    int64
 3   Index   500 non-null    int64
dtypes: int64(3), str(1)
memory usage: 15.8 KB
```

```python
df.describe()
```
```
           Height      Weight       Index
count  500.000000  500.000000  500.000000
mean   169.944000  106.000000    3.748000
std     16.375261   32.382607    1.355053
min    140.000000   50.000000    0.000000
25%    156.000000   80.000000    3.000000
50%    170.500000  106.000000    4.000000
75%    184.000000  136.000000    5.000000
max    199.000000  160.000000    5.000000
```

### 2. Data cleaning
```python
df.isnull().sum()
```
```
Gender    0
Height    0
Weight    0
Index     0
dtype: int64
```

```python
df = df.dropna()
df.duplicated().sum()
```
```
np.int64(11)
```

No null values were found, so `dropna()` removed nothing. 11 duplicate rows were detected.

### 3. Feature scaling
```python
features = ['Height', 'Weight']
X = df[features]
```

**Standard Scaler**
```python
sc = StandardScaler()
standard_scaled = sc.fit_transform(X)
standard_df = pd.DataFrame(standard_scaled, columns=features)
standard_df.head()
```
```
     Height    Weight
0  0.247939 -0.309117
1  1.164872 -0.587322
2  0.920357  0.123647
3  1.531645 -0.061823
4 -1.280283 -1.391027
```

**MinMax Scaler**
```python
scaler = MinMaxScaler()
minmax_scaled = scaler.fit_transform(X)
minmax_df = pd.DataFrame(minmax_scaled, columns=features)
minmax_df.head()
```
```
     Height    Weight
0  0.576271  0.418182
1  0.830508  0.336364
2  0.762712  0.545455
3  0.932203  0.490909
4  0.152542  0.100000
```

**Normalizer**
```python
scale = Normalizer()
normalized = scale.fit_transform(X)
normal_df = pd.DataFrame(normalized, columns=features)
normal_df.head()
```
```
     Height    Weight
0  0.875578  0.483077
1  0.908381  0.418144
2  0.859536  0.511075
3  0.882353  0.470588
4  0.925448  0.378875
```

**MaxAbs Scaler**
```python
scalen = MaxAbsScaler()
maxabs_scaled = scalen.fit_transform(X)
maxabs_df = pd.DataFrame(maxabs_scaled, columns=features)
maxabs_df.head()
```
```
     Height   Weight
0  0.874372  0.60000
1  0.949749  0.54375
2  0.929648  0.68750
3  0.979899  0.65000
4  0.748744  0.38125
```

**Robust Scaler**
```python
scaler = RobustScaler()
robust_scaled = scaler.fit_transform(X)
robust_df = pd.DataFrame(robust_scaled, columns=features)
robust_df.head()
```
```
     Height    Weight
0  0.125000 -0.178571
1  0.660714 -0.339286
2  0.517857  0.071429
3  0.875000 -0.035714
4 -0.767857 -0.803571
```

### 4. Feature selection

**Encoding the categorical column**
```python
data = df.copy()

le = LabelEncoder()
data['Gender'] = le.fit_transform(data['Gender'])

X = data[['Gender', 'Height', 'Weight']]
y = data['Index']

X.head()
```
```
   Gender  Height  Weight
0       1     174      96
1       1     189      87
2       0     185     110
3       0     195     104
4       1     149      61
```

**Filter Method: SelectKBest (f_classif)**
```python
selector = SelectKBest(score_func=f_classif, k=2)
selector.fit(X, y)

selected_features = X.columns[selector.get_support()]

print("Selected Features:")
print(selected_features)
```
```
Selected Features:
Index(['Height', 'Weight'], dtype='str')
```

**Wrapper Method: RFE with Random Forest**
```python
model = RandomForestClassifier(random_state=42)

rfe = RFE(estimator=model, n_features_to_select=2)
rfe.fit(X, y)

print("Selected Features:")
print(X.columns[rfe.support_])
```
```
Selected Features:
Index(['Height', 'Weight'], dtype='str')
```

**Embedded Method: Random Forest feature importance**
```python
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

importance = pd.Series(model.feature_importances_, index=X.columns)

print("Feature Importance:")
print(importance.sort_values(ascending=False))
```
```
Feature Importance:
Weight    0.638867
Height    0.349939
Gender    0.011193
dtype: float64
```

### 5. Save the data to files
```python
standard_df.to_csv("Standard_Scaled.csv", index=False)
minmax_df.to_csv("MinMax_Scaled.csv", index=False)
normal_df.to_csv("Normalized.csv", index=False)
maxabs_df.to_csv("MaxAbs_Scaled.csv", index=False)
robust_df.to_csv("Robust_Scaled.csv", index=False)

print("All scaled datasets saved successfully!")
```
```
All scaled datasets saved successfully!
```

```python
data.to_csv("Feature_Selected.csv", index=False)
print("Feature selected dataset saved successfully!")
```
```
Feature selected dataset saved successfully!
```

## OUTPUT FILES
| File | Contents |
|------|----------|
| `Standard_Scaled.csv` | Height, Weight scaled with StandardScaler |
| `MinMax_Scaled.csv` | Height, Weight scaled with MinMaxScaler |
| `Normalized.csv` | Height, Weight scaled with Normalizer |
| `MaxAbs_Scaled.csv` | Height, Weight scaled with MaxAbsScaler |
| `Robust_Scaled.csv` | Height, Weight scaled with RobustScaler |
| `Feature_Selected.csv` | Cleaned dataset with Gender label-encoded |

[Untitled1.ipynb - auto-i.pdf](https://github.com/user-attachments/files/35738531/Untitled1.ipynb.-.auto-i.pdf)



### **Summary**

In this experiment, the BMI dataset containing 500 rows and 4 columns (Gender, Height, Weight and Index) was successfully read using Python Pandas. The dataset was checked for missing values and duplicate records. No missing values were found, but 11 duplicate rows were detected.

Next, Feature Scaling was performed on the numerical features, Height and Weight, using five different techniques:

1. **StandardScaler:** Used to transform features so that their mean becomes 0 and standard deviation becomes 1. It helps when features have different ranges.
2. **MinMaxScaler:** Used to scale values between 0 and 1, making the features comparable.
3. **Normalizer:** Used to scale each row to a unit length, which is useful when the direction or proportion of values matters.
4. **MaxAbsScaler:** Used to scale values between -1 and 1 without shifting the data, while preserving zero values.
5. **RobustScaler:** Uses the median and interquartile range to scale data. It is useful when the dataset contains outliers.

After that, Feature Selection was performed using three methods:

- **Filter Method (SelectKBest):** Selects the best features based on statistical scores.
- **Wrapper Method (RFE):** Repeatedly removes less important features using a machine learning model.
- **Embedded Method (Random Forest):** Identifies important features during model training using feature importance scores.

The Filter and Wrapper methods selected Height and Weight as the two important features. The Embedded method also showed that Weight and Height had greater importance than Gender in predicting the BMI category (Index).

Finally, all five scaled datasets and the feature-selected dataset were saved separately as CSV files for future use.

**Thus, Feature Scaling and Feature Selection were successfully implemented on the BMI dataset using Python and Scikit-learn, and the processed data was saved into separate files.**

## RESULT
- The BMI dataset (500 rows, 4 columns) was read and cleaned. It had no missing values, and 11 duplicate rows were detected.
- Feature scaling was applied to `Height` and `Weight` using five techniques: Standard Scaler, MinMax Scaler, Normalizer, MaxAbs Scaler and Robust Scaler. Each scaled dataset was saved as a CSV file.
- Feature selection was performed using the Filter method (`SelectKBest`), the Wrapper method (`RFE`) and the Embedded method (Random Forest importance).
- Both the Filter and Wrapper methods selected **Height** and **Weight** as the best two features. The Embedded method agreed: Weight (0.639) and Height (0.350) are far more important than Gender (0.011) for predicting the BMI `Index`.
- Thus, Feature Scaling and Feature Selection were successfully performed on the data and the results were saved to files. give summary for this
