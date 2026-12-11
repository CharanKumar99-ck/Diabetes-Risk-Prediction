# Diabetes Risk Prediction

Machine learning pipeline that predicts whether a patient is likely to have diabetes from routine health measurements, to help a health insurer offer early support.

*Coursework project (M505 Intro to AI and Machine Learning, MSc Data Science, AI & Digital Business, Gisma University of Applied Sciences).*

## Problem
HealthFirst Insurance (a fictional German health insurer with over 500,000 customers) wants to identify customers who may have undiagnosed diabetes, so it can offer early support and reduce long-term costs. This is a binary classification problem: 0 = non-diabetic, 1 = diabetic.

## Data
- Source: [Diabetes Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)
- 100,000 records, 9 columns (gender, age, hypertension, heart disease, smoking history, BMI, HbA1c, blood glucose, diabetes)
- 96,146 records after removing 3,854 duplicates; no missing values
- Imbalanced: 91% non-diabetic, 9% diabetic
- The data file is not included in this repository.

## Method
1. Exploratory analysis: class balance, distributions, correlations, box plots
2. Encoded gender and smoking history; engineered age groups, WHO BMI categories and two clinical risk flags (glucose > 140 mg/dL, HbA1c > 6.5%)
3. Stratified 80/20 train-test split (76,916 / 19,230 patients)
4. Compared Logistic Regression, Random Forest and XGBoost with class weighting for the imbalance
5. Chose the model by 5-fold cross-validated F1 on the training data, tuned it with GridSearchCV, then evaluated it once on the test set

Accuracy was not used to choose the model: predicting "non-diabetic" for everyone would already give 91%.

## Results
Model comparison (test set):

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.43 | 0.87 | 0.57 | 0.961 |
| **Random Forest (chosen)** | **0.95** | **0.69** | **0.80** | **0.962** |
| XGBoost | 0.52 | 0.87 | 0.65 | 0.975 |

Final Random Forest on 19,230 unseen patients:
- Found 1,168 of 1,696 diabetic patients; 528 were missed
- Only 57 healthy patients were wrongly flagged
- Average precision: 0.855

The most important features were blood glucose and HbA1c, followed by age and BMI.

## How to run
1. Download `diabetes_prediction_dataset.csv` from the Kaggle link above.
2. Change the file path in the first code cell to where you saved it.
3. Install the libraries: `pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter`
4. Run all cells.

## Limitations
- The chosen model has the best F1 but the **lowest recall** (0.69): it misses about 3 in 10 diabetic patients. For screening, where missing a patient is worse than a false alarm, Logistic Regression or XGBoost (recall 0.87), or a lower decision threshold, may be the better choice.
- Blood glucose and HbA1c are part of how diabetes is diagnosed, so their high importance partly reflects the definition of the label rather than pure prediction.
- The dataset may not represent all patient groups, and the model would need retraining as patterns change.
- One text cell in the notebook ("Confusion Matrix Analysis") quotes figures from a different run (1,546 found, 150 missed, recall 0.91). The correct figures from the code output are the ones in this README.

## Planned improvements
- Tune the decision threshold to raise recall
- Choose the final model by recall or F2-score instead of F1
