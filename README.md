# Iris Species Classification using Logistic Regression

A multiclass logistic regression model that classifies iris flowers into three species from their sepal and petal measurements, built with Python and scikit-learn.

## Overview

The notebook covers a full classification workflow: loading and cleaning the data, exploring it visually, scaling the features, training a logistic regression model and evaluating it with a confusion matrix and classification report.

## Dataset

- **File:** `Iris.csv` (150 rows originally, 147 after removing duplicates)
- **Source:** the classic Iris dataset (UCI Machine Learning Repository, also available on Kaggle). Download it and place it in the `data/` folder (see [data/README.md](data/README.md)).

| Column | Type | Description |
|---|---|---|
| Id | int | Row identifier (dropped in the notebook) |
| SepalLengthCm | float | Sepal length in cm |
| SepalWidthCm | float | Sepal width in cm |
| PetalLengthCm | float | Petal length in cm |
| PetalWidthCm | float | Petal width in cm |
| **Species** | category | **Target**: Iris-setosa, Iris-versicolor or Iris-virginica |

## Workflow

1. **Load and inspect** the data with `head()`, `describe()`, `info()` and `isnull()`.
2. **Data quality check:** no missing values; 3 duplicate rows removed (147 rows remain).
3. **EDA:** class balance count plot, histograms, boxplots for outliers, correlation heatmap.
4. **Preprocessing:** label-encode `Species` (setosa → 0, versicolor → 1, virginica → 2) and scale the features with `MinMaxScaler`.
5. **Split:** 80/20 train/test split (`random_state=42`), giving 117 training and 30 test rows.
6. **Train:** `sklearn.linear_model.LogisticRegression`.
7. **Evaluate** with the confusion matrix, accuracy, precision, recall and F1.

## Results

| Metric | Value |
|---|---|
| Accuracy | 0.9667 |
| Precision (weighted) | 0.9697 |
| Recall (weighted) | 0.9667 |
| F1-score (weighted) | 0.9665 |

Confusion matrix on the 30 test samples:

| | Pred setosa | Pred versicolor | Pred virginica |
|---|---|---|---|
| **Actual setosa** | 11 | 0 | 0 |
| **Actual versicolor** | 0 | 10 | 0 |
| **Actual virginica** | 0 | 1 | 8 |

Only one sample was misclassified: a virginica predicted as versicolor. Setosa is separated perfectly, which matches the well-known fact that it is linearly separable from the other two species.

## Tech Stack

Python 3 · pandas · NumPy · Matplotlib · seaborn · scikit-learn · Jupyter / Google Colab

## Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/yashraj195/iris-logistic-regression.git
cd iris-logistic-regression

# 2. (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset to data/Iris.csv

# 5. Launch the notebook
jupyter notebook notebooks/Logistic_Regression_Ass.ipynb
```

> **Note:** The notebook was written in Google Colab and reads the CSV from a Google Drive path
> (`/content/drive/MyDrive/Logistic Regression/`). To run it locally, change that path to
> `../data/Iris.csv` and remove the `%cd` cell.

## Project Structure

```
iris-logistic-regression/
├── notebooks/
│   └── Logistic_Regression_Ass.ipynb
├── data/
│   └── README.md          # where to get Iris.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Possible Improvements

- Fit the scaler on the training set only and apply it to the test set, to avoid data leakage.
- Use stratified splitting (`stratify=y`) and cross-validation, since a 30-sample test set makes the scores noisy.
- Compare with other classifiers such as KNN, SVM or a decision tree.
- Remove the duplicated split/train cells and the empty cell in the notebook.

## Author

**Yash Raj**: [GitHub](https://github.com/yashraj195)
