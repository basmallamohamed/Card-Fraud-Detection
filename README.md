# Credit Card Fraud Detection

This repository contains a machine learning project to detect fraudulent credit card transactions using the Credit Card Fraud dataset from Kaggle. The project implements data preprocessing, model training, and evaluation with visualizations.

## Dataset
- **Source**: [Credit Card Fraud Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?select=creditcard.csv)
- **Format**: The dataset is provided as a compressed Parquet file (`creditcard_sampled.parquet`) to reduce size for GitHub compatibility.
- **Original Size**: ~150MB (CSV); Sampled to 10,000 rows and converted to Parquet (~5-10MB).

## Project Steps
1. **Data Loading**: Downloaded the dataset using `kagglehub`.
2. **Duplicate Removal**: Checked and dropped duplicate entries.
3. **Null Value Check**: Verified and confirmed no null values.
4. **Outlier Handling**: Capped 'Amount' outliers at the 99th percentile.
5. **Data Scaling**: Applied `StandardScaler` to 'Time' and 'Amount' features.
6. **Data Splitting**: Split data into training and test sets.
7. **Imbalance Handling**: Used SMOTE to address class imbalance.
8. **Model Training**: Trained a Logistic Regression model with 5-fold StratifiedKFold cross-validation on resampled data.
9. **Evaluation**: Calculated accuracy score and metrics (precision, recall, F1, AUC-ROC).
10. **Visualizations**: Generated ROC Curve and Residuals plot.

## Requirements
Install the required Python packages using the provided `requirements.txt` file:
```bash
pip install -r requirements.txt
```

## How to Decompress the Parquet File
The dataset is stored as a compressed Parquet file (`creditcard_sampled.parquet`). Follow these steps to decompress and use it:

1. **Install Required Library**:
   Ensure `pyarrow` is installed:
   ```bash
   pip install pyarrow
   ```

2. **Decompress the Parquet File**:
   Parquet files are already in a compressed, columnar format and do not require traditional decompression like ZIP or gzip. You can directly read them into a pandas DataFrame using:
   ```python
   import pandas as pd
   df = pd.read_parquet('creditcard_sampled.parquet')
   print(df.head())  # View the first few rows
   ```

3. **Verify Data**:
   Check the DataFrame to ensure the data is loaded correctly. The file contains 10,000 sampled rows with features like 'Time', 'V1'-'V28', 'Amount', and 'Class'.

## Usage
- Clone the repository:
  ```bash
  git clone <repository-url>
  ```
- Run the Jupyter notebook (`CreditFraud_Detection.ipynb`) or Python script to reproduce the analysis.

## Results
- **Accuracy**: Achieved on test set (check notebook for exact value).
- **AUC-ROC**: ~0.978 (indicative of good model performance).
- Visualizations are included in the notebook for ROC Curve and Residuals.
