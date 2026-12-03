# Violent Crime Prediction \| Machine Learning

## Project Overview

This project explores the use of Machine Learning to predict
**`Violent_crime_total`** using a dataset containing crime statistics
from 2012.

The objective is to develop a regression model capable of estimating the
total number of violent crimes reported by an agency based on
demographic, geographic, and property-crime information.

The analysis is performed using Python, Pandas, Matplotlib, and
Scikit-learn, with a focus on understanding the predictive value of each
feature.

## Objectives

-   Explore and understand the crime dataset.
-   Perform data cleaning and preprocessing.
-   Identify relationships between variables.
-   Build a Linear Regression model to predict violent crime totals.
-   Evaluate the model using regression metrics.
-   Calculate permutation feature importance.
-   Analyze Linear Regression coefficients to understand feature
    relationships.

## Dataset

**File:** `LocalCrimeOneYearofData2012.csv`

The dataset contains **213 records and 15 columns**, representing crime
statistics from different police agencies.

### Main variables

  Variable                    Description
  --------------------------- ----------------------------------------
  `Agency`                    Police department or reporting agency
  `State`                     State associated with the agency
  `Months`                    Number of months covered
  `Population`                Population served by the agency
  `Violent_crime_total`       Total reported violent crimes (target)
  `Murder_and_Manslaughter`   Murder and manslaughter incidents
  `Forcible_rape`             Reported forcible rape incidents
  `Robbery`                   Reported robbery incidents
  `Aggravated_assault`        Reported aggravated assault incidents
  `Property_crime_total`      Total reported property crimes
  `Burglary`                  Reported burglary incidents
  `Larceny_theft`             Reported larceny-theft incidents
  `Motor_vehicle_theft`       Reported motor vehicle theft incidents
  `lat`                       Geographic latitude
  `long`                      Geographic longitude

## Technologies & Libraries

-   **Python** -- Main programming language.
-   **Jupyter Notebook** -- Interactive analysis environment.
-   **Pandas** -- Data manipulation and analysis.
-   **NumPy** -- Numerical operations.
-   **Matplotlib** -- Data visualization.
-   **Scikit-learn** -- Data preprocessing, model development,
    evaluation, and feature importance.

## Methodology

### 1. Exploratory Data Analysis (EDA)

The initial analysis includes:

-   Dataset dimensions and data types.
-   Descriptive statistics.
-   Missing-value analysis.
-   Duplicate-record detection.
-   Target variable distribution.
-   Correlation analysis.

An invalid longitude value was identified and treated as missing during
preprocessing.

### 2. Feature Selection

The target variable is:

`Violent_crime_total`

The following features are used as predictors:

-   `Months`
-   `Population`
-   `Property_crime_total`
-   `lat`
-   `long`
-   `State`

**Preventing target leakage**

The following columns are excluded because they directly contribute to
the calculation of the target:

-   `Murder_and_Manslaughter`
-   `Forcible_rape`
-   `Robbery`
-   `Aggravated_assault`

`Agency` is also excluded because it is an identifying variable rather
than a generalizable measurement.

The individual property-crime categories are excluded because
`Property_crime_total` is used as their aggregate representation.

### 3. Data Preprocessing

A Scikit-learn preprocessing pipeline is implemented.

**Numerical features:** - Missing values are handled using median
imputation. - StandardScaler is applied to normalize numerical features.

**Categorical features:** - Missing values are handled using the most
frequent category. - OneHotEncoder converts categorical values into
numerical representations.

The preprocessing pipeline is fitted using training data only.

### 4. Model Development

A Linear Regression model is implemented using Scikit-learn.

The dataset is divided into:

  Dataset      Percentage
  ---------- ------------
  Training            80%
  Testing             20%

Additional configuration:

-   `random_state = 42`
-   Model: `LinearRegression()`

### 5. Model Evaluation

The model is evaluated using three regression metrics:

-   **Mean Absolute Error (MAE):** Measures the average absolute
    difference between actual and predicted values.
-   **Root Mean Squared Error (RMSE):** Penalizes larger prediction
    errors more heavily.
-   **R² Score:** Measures how much of the target variable's variance is
    explained by the model.

## Model Performance

The initial Linear Regression model achieved the following results:

  Metric     Result
  -------- --------
  MAE        292.48
  RMSE       418.02
  R²          0.549

The model explains approximately **54.9% of the variance** in violent
crime totals on the held-out test dataset.

The notebook also includes an Actual vs. Predicted visualization to
assess prediction performance.

## Feature Importance Analysis

An important part of this project is understanding how each variable
contributes to the model.

Two complementary approaches are implemented.

### 1. Permutation Importance

Permutation Importance evaluates how much model performance decreases
when individual features are randomly shuffled.

The analysis uses:

-   The held-out test dataset.
-   R² as the scoring metric.
-   30 permutation repetitions.

Initial results:

  Feature                  Mean Importance
  ---------------------- -----------------
  Property_crime_total              1.6779
  State                             0.3445
  lat                               0.1469
  Population                        0.0060
  Months                            0.0000
  long                             -0.0024

**Key observation:**

`Property_crime_total` is the strongest predictive feature in this
model. It has substantially greater permutation importance than the
other predictors.

A negative permutation importance indicates that shuffling the feature
slightly improved the test score in this particular experiment. It does
not mean that the feature has a negative causal effect.

### 2. Linear Regression Coefficients

The notebook also extracts and ranks the model's coefficients by
absolute magnitude.

This helps investigate the direction and magnitude of the relationships
learned by the regression model.

-   Positive coefficients indicate positive modeled associations.
-   Negative coefficients indicate negative modeled associations.
-   Larger absolute coefficients indicate larger changes in the model's
    output under the corresponding feature representation.

Numerical features are standardized, while categorical features are
one-hot encoded. Therefore, coefficients should be interpreted according
to their respective scales and representations.

The notebook provides: - A complete coefficient table. - Absolute
coefficient values. - Coefficients sorted by magnitude. - A
visualization of the 20 largest coefficients. - The model intercept.

## Project Structure

``` text
violent-crime-prediction/
│
├── LocalCrimeOneYearofData2012.csv
├── violent_crime_prediction_analysis.ipynb
└── README.md
```

## How to Run the Project

### 1. Clone the repository

``` bash
git clone https://github.com/your-username/violent-crime-prediction.git
```

### 2. Navigate to the project directory

``` bash
cd violent-crime-prediction
```

### 3. Install dependencies

``` bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### 4. Launch Jupyter Notebook

``` bash
jupyter notebook
```

### 5. Open the notebook

Open:

`violent_crime_prediction_analysis.ipynb`

Make sure the CSV dataset is located in the same directory as the
notebook before executing the cells.

## Limitations & Future Improvements

Although the model provides useful predictive insights, several
limitations should be considered:

1.  **Dataset size:** Only 213 observations are available, which limits
    the model's ability to generalize.
2.  **Time coverage:** The dataset represents one year (2012), making it
    unsuitable for identifying long-term trends.
3.  **Model complexity:** Linear Regression may not capture nonlinear
    relationships or interactions between variables.
4.  **Geographic representation:** State and geographic coordinates may
    not fully capture regional differences.
5.  **Predictive limitations:** Crime statistics are influenced by many
    factors that are not represented in this dataset.

Potential improvements include:

-   Experimenting with Random Forest Regressors.
-   Testing Gradient Boosting models.
-   Comparing Linear Regression against Ridge Regression.
-   Implementing cross-validation.
-   Collecting additional years of crime statistics.
-   Investigating crime rates per 100,000 inhabitants instead of raw
    crime counts.

## Conclusion

This project demonstrates how Machine Learning can be applied to crime
statistics to investigate relationships between demographic, geographic,
and crime-related variables.

Beyond building a predictive model, the analysis emphasizes model
interpretability through permutation importance and regression
coefficients.

The results suggest that property crime totals are particularly useful
for predicting violent crime totals within this dataset.

However, these findings represent statistical associations rather than
causal relationships.

------------------------------------------------------------------------

**Project Focus:** Data Analysis \| Machine Learning \| Regression \|
Feature Importance \| Model Interpretability

**Model:** Linear Regression

**Target Variable:** `Violent_crime_total`
