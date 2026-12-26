# loan_application_prediction

A machine learning project that predicts whether a loan application will be "approved or rejected" based on the applicant's details like income, credit history, education, loan amount and so on.

I made this project to practise the full workflow of a classification problem: exploring the data, cleaning it, creating new features, training a few models and comparing them.

## Dataset

The data comes from the DPhi loan dataset:

- Train data: 491 rows, 13 columns (includes the `Loan_Status` target)
- Test data: 123 rows, 12 columns (no target)

Column            | Description
Loan_ID           | Unique ID of the application
Gender            | Male / Female 
Married           | Applicant married or not
Dependents        | Number of dependents (0, 1, 2, 3+)
Education         | Graduate / Not Graduate
Self_Employed     | Self employed or not
ApplicantIncome   | Income of the applicant
CoapplicantIncome | Income of the co-applicant
LoanAmount        | Loan amount (in thousands)
Loan_Amount_Term  | Loan term in months
Credit_History    | 1 if the applicant has a good credit history, else 0
Property_Area     | Urban / Semiurban / Rural
Loan_Status       | "Target" - 1 = approved, 0 = rejected |

## What I did

1. **EDA** - Looked at each column using bar plots, histograms and box plots, and compared every feature with the loan status.
2. **Data cleaning** - Filled missing values (mode for categorical columns, median for loan amount). I used values from the training data only, and applied the same values on the test data so there is no data leakage.
3. **Feature engineering**
   - `TotalIncome` = applicant income + coapplicant income
   - Log of `LoanAmount` and `TotalIncome`, because both are right skewed
   - `EMI` = loan amount / loan term
   - `Balance_Income` = total income - EMI
4. **Encoding and scaling** - Converted text columns to numbers and used `StandardScaler` (fitted on the training data only).
5. **Modelling** - Trained Decision Tree, Naive Bayes and Logistic Regression.
6. **Evaluation** - Used accuracy, F1 score and the ROC curve with 5-fold stratified cross validation.
7. **Prediction** - Trained the final model on all the training data and predicted the test set.

## Results

5-fold cross validation on the training data:

Model                | Accuracy      | F1 score
Decision Tree        | ~0.79         | ~0.86
Naive Bayes          | ~0.81         | ~0.88
Logistic Regression  | ~0.81         | ~0.88

Logistic Regression was used as the final model (about **81% accuracy**). All the models gave similar scores, and the extra features I created (EMI, balance income) did not improve the result by much.

## Key observations

- About 70% of the loans in the training data were approved.
- **Credit history is the most important feature.** Applicants without a good credit history are almost never approved.
- Income and loan amount are heavily right skewed, so the log transform helped.
- Applicant income alone does not decide the approval much.

## How to run

1. Clone the repo
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```
2. Install the libraries
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
3. Open the notebook
   ```bash
   jupyter notebook Loan_Application_Prediction_project_fixed.ipynb
   ```
4. Run all the cells. The data is loaded directly from GitHub, so internet is needed. The predictions are saved in `loan_predictions.csv`.

## Project files

```
├── Loan_Application_Prediction_project.ipynb         # main notebook
├── loan_predictions.csv                              # predictions on the test data
└── README.md
```

## Tech used

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

## What I learned

- Why missing values should be filled using only the training data
- Why scaling and encoding must be fitted on the training set and not on the test set
- That a single train/validation split can be misleading on a small dataset, so cross validation is better
- Simple models like Logistic Regression can work as well as complex ones when the data is small

## Future improvements

- Try Random Forest and Gradient Boosting
- Tune the hyperparameters with GridSearchCV
- Handle the class imbalance (for example with SMOTE or class weights)
- Build a small web app so a user can enter details and get a prediction
