# Task 1: Data Cleaning & Preprocessing (Titanic Dataset)

## Objective
Clean and preprocess raw tabular data (`Titanic-Dataset.csv`) for machine learning using Python, Pandas, NumPy, Matplotlib, Seaborn, and scikit-learn[cite: 4, 5].

## Steps Performed
1. **Data Exploration**: Inspected dataset shape, column data types, missing value counts, and summary statistics.
2. **Feature Engineering & Dropping Non-Generalizable Columns**: Added `FamilySize`, `IsAlone`, and `HasCabin`; removed `PassengerId`, `Name`, `Ticket`, and raw `Cabin`.
3. **Outlier Inspection & Removal**: Generated boxplots before and after filtering extreme values on selected numerical features using the `1.5 * IQR` rule[cite: 4].
4. **Missing Value Imputation, Encoding & Scaling**: Used a stratified train/test split and a `ColumnTransformer` pipeline with median/mode imputation, one-hot and ordinal encoding, and `StandardScaler`.

## How to Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/preprocess_titanic.py