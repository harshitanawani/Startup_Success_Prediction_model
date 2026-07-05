# Startup Success Prediction & Analysis

A machine learning project that predicts whether a startup will succeed or fail, using a dataset of 472 startups described across 81 features spanning funding history, team composition, market factors, and operational indicators.

## Overview

The goal of this project is to identify which characteristics most strongly separate successful startups from failed ones, and to build a classifier capable of making that prediction reliably. The pipeline covers data cleaning, exploratory data analysis, model training, evaluation, and feature importance analysis.

## Dataset

- **File:** `Final_master_data_project_ML.csv`
- **Records:** 472 startups
- **Features:** 81 columns (numerical + categorical)
- **Target variable:** `Dependent-Company Status` (Success / Failed)

The raw data contained disguised missing values (e.g. `"No Info"`, `"unknown amount"`, `"Not Applicable"`, `"Nothing"`, `"none"`), which were converted to proper `NaN`s before any imputation.

## Methodology

1. **Data Cleaning & EDA**
   - Replaced disguised missing value placeholders with `NaN`
   - Standardized numerical types
   - Visualized the class balance of the target variable

2. **Preprocessing**
   - Filled missing numerical values with the column median
   - Filled missing categorical values with the column mode
   - Label-encoded categorical columns for model compatibility

3. **Modeling**
   - 80/20 train-test split
   - Trained a `RandomForestClassifier` (`n_estimators=100`), chosen for its resistance to overfitting on datasets with many mixed-type columns

4. **Evaluation**
   - Accuracy score, full classification report, and confusion matrix
   - Feature importance ranking to identify the top predictors of startup success

## Results

| Metric | Value |
|---|---|
| Accuracy | 86.32% |
| Precision (Success) | 0.92 |
| Recall (Success) | 0.87 |
| Precision (Failed) | 0.78 |
| Recall (Failed) | 0.85 |

**Top predictors of success** (by feature importance): survival through recession, employees per year of company existence, focus on structured/unstructured data, skills score, and founder/co-founder experience.

## Repository Structure

```
.
├── SpaceECE_Final_project.ipynb   # Main notebook: cleaning, modeling, evaluation
├── Final_master_data_project_ML.csv  # Dataset (not included if private/licensed)
├── Startup_Success_Prediction_Report.pdf  # Final project report
└── README.md
```

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Usage

1. Clone this repository
2. Place `Final_master_data_project_ML.csv` in the project root
3. Open and run `SpaceECE_Final_project.ipynb` cell by cell in Jupyter Notebook / JupyterLab

## Key Insights

- **Data Integrity:** Cleaning disguised missing values into standard `NaN`s enabled robust, consistent model training.
- **Model Performance:** The Random Forest Classifier achieved 86.32% accuracy on unseen test data, with stronger precision on identifying successful companies (0.92) than failed ones (0.78).
- **Key Growth Drivers:** Startup success is primarily driven by factors like last funding amount, employee count, and company age.
- **Conclusion:** The pipeline reduces 81 raw variables to a small, interpretable set of decision-support indicators, helping focus due diligence on the metrics that matter most for assessing startup longevity.

## Known Limitations & Future Improvements

- Imputation and label encoding are currently fit on the full dataset before the train/test split; moving this into a `Pipeline`/`ColumnTransformer` fit only on the training set would remove this minor data leakage.
- Only a single train/test split is evaluated; adding k-fold cross-validation would give a more robust accuracy estimate.
- No hyperparameter tuning has been performed yet; a `GridSearchCV` sweep over parameters like `max_depth` and `min_samples_leaf` may improve performance.
- Label encoding imposes an arbitrary order on nominal categories; one-hot encoding could be explored for lower-cardinality categorical fields.

## Author

Add your name and contact/LinkedIn here.

## License

Add a license (e.g. MIT) here if you'd like this repository to be open source.
