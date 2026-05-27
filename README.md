# Women's Health Analytics

## Project Overview
This project analyzes women's and maternal health data using data analytics, machine learning, PCA, and Tableau visualizations. Multiple healthcare datasets were combined to identify factors affecting maternal health risk.

## Dataset
Three datasets related to maternal health, diabetes, and lifestyle factors were integrated into a single dataset.

Key features include:

- Age
- Systolic Blood Pressure
- Diastolic Blood Pressure
- Blood Sugar
- BMI
- Heart Rate
- Glucose
- Sleep Duration
- Stress Level
- HealthScore

## Data Preprocessing

- Combined multiple datasets into one unified dataset
- Removed duplicate records
- Handled missing values using mean and mode imputation
- Encoded categorical risk levels
- Created a new feature called HealthScore

## Challenges

- The dataset was significantly imbalanced, with Low Risk cases forming the majority of records
- Accuracy alone was not sufficient for model evaluation
- SMOTE was applied to improve minority class representation

## Machine Learning Models Used

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

## Results

- SVM achieved the best balanced performance after hyperparameter tuning
- Macro F1 score improved after tuning
- PCA reduced multidimensional healthcare data into principal components
- Tableau dashboard enabled interactive exploration of health patterns

## Key Findings

- Higher blood pressure was associated with higher maternal risk
- Higher blood sugar levels correlated with increased risk
- BMI and HealthScore showed strong relationships with risk categories
- Majority of records belonged to the Low Risk class
