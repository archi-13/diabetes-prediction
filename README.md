# Diabetes Prediction using Logistic Regression

A beginner-friendly machine learning project that predicts whether a patient is likely to have diabetes based on diagnostic measurements, using **Logistic Regression** in Python.

## Overview

The notebook walks through a complete, simple ML workflow: loading the data, exploring it, preprocessing, training a model, and evaluating it with accuracy, a confusion matrix and a classification report.

## Dataset

- **File:** `diabetes.csv` (Pima Indians Diabetes Dataset)
- **Size:** 768 records, 9 columns, no null values
- **Features:**

| Feature | Description |
|---|---|
| Pregnancies | Number of times pregnant |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-hour serum insulin (mu U/ml) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree (family history) score |
| Age | Age in years |

- **Target:** `Outcome` (`1` = diabetic, `0` = non-diabetic)

## Workflow

1. Import libraries (pandas, numpy, matplotlib, seaborn, scikit-learn)
2. Load and inspect the dataset (`head`, `info`, `describe`, null check)
3. Separate features (`X`) and target (`y`)
4. Standardize features with `StandardScaler`
5. Split data 80% train / 20% test (`random_state=42`)
6. Train a `LogisticRegression` model
7. Evaluate using accuracy, confusion matrix heatmap and classification report

## Results

**Test accuracy: 75%** (154 test samples)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| 0 (Non-diabetic) | 0.81 | 0.80 | 0.81 | 99 |
| 1 (Diabetic) | 0.65 | 0.67 | 0.66 | 55 |

## Tech Stack

- Python 3
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Structure

```
diabetes-prediction/
├── diabetespred.ipynb   # Main notebook
├── diabetes.csv         # Dataset
├── requirements.txt     # Dependencies
└── README.md            # Project documentation
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/diabetes-prediction.git
   cd diabetes-prediction
   ```

2. **(Optional) Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the notebook**
   ```bash
   jupyter notebook diabetespred.ipynb
   ```

5. Run all cells from top to bottom.

## Future Improvements

- Treat zero values in Glucose, BloodPressure, SkinThickness, Insulin and BMI as missing and impute them
- Fit the scaler on the training set only, to avoid data leakage
- Compare other models (Random Forest, SVM, XGBoost) and tune hyperparameters
- Use cross-validation and metrics such as ROC-AUC
- Add exploratory data visualizations (distributions, correlation heatmap)
- Build a small web app (Streamlit/Flask) for live predictions

## Disclaimer

This project is for educational purposes only and is not a medical diagnostic tool.

## Author

**Dhruv Bhavin Shah**
GitHub: [@your-username](https://github.com/your-username)

## License

This project is open source and available under the [MIT License](LICENSE).
