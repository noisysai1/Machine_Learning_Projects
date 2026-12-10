# 🚗 Car Price Prediction Using Linear Regression

## 📌 Project Overview

This project focuses on analyzing automobile prices using Exploratory Data Analysis (EDA), data preprocessing, feature engineering and  statistical analysis to establish a foundation for a Linear Regression model.

The primary objective is to understand how different automobile characteristics, such as engine size, horsepower, fuel efficiency, vehicle dimensions and  brand, influence car prices.

By leveraging Python and data science libraries, this project explores meaningful patterns, identifies important pricing factors and  prepares the dataset for predictive modeling.

## 🎯 Project Objectives

- Understand the relationship between automobile features and car prices.
- Perform data cleaning and preprocessing.
- Identify missing values, duplicate records and  potential outliers.
- Perform feature engineering and standardize categorical variables.
- Analyze numerical and categorical features through visualizations.
- Identify significant variables associated with automobile prices.
- Establish a foundation for Multiple Linear Regression.
- Generate meaningful business insights through data analysis.

## 📊 Dataset Description

The project uses an automobile dataset containing various technical specifications, vehicle characteristics and  corresponding prices.

| Dataset Information | Description |
|---|---|
| Dataset | CarPrice_Assignment.csv |
| Total Records | 205 |
| Total Columns | 26 |
| Numerical Features | 16 |
| Object Features | 10 |
| Missing Values | 0 |
| Duplicate Records | 0 |
| Target Variable | price |
| Problem Type | Supervised Learning – Regression |

The accompanying data dictionary provides detailed information about the dataset attributes and their significance.

### Key Dataset Features

| Feature | Description |
|---|---|
| CarName | Name and brand of the automobile |
| symboling | Insurance risk rating |
| fueltype | Gasoline or diesel |
| aspiration | Standard or turbo |
| doornumber | Number of vehicle doors |
| carbody | Automobile body type |
| drivewheel | Drive wheel configuration |
| wheelbase | Distance between vehicle axles |
| carlength | Length of the automobile |
| carwidth | Width of the automobile |
| carheight | Height of the automobile |
| curbweight | Weight of the automobile |
| enginesize | Engine capacity |
| enginetype | Type of engine |
| cylindernumber | Number of engine cylinders |
| horsepower | Engine power |
| compressionratio | Engine compression ratio |
| citympg | City fuel efficiency |
| highwaympg | Highway fuel efficiency |
| price | Automobile price (target variable) |

## 🛠️ Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Programming and data analysis |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Jupyter Notebook | Interactive development environment |
| Kaggle | Notebook development environment |
| Scikit-learn | Planned machine learning implementation |
| Git & GitHub | Version control and project documentation |

## 🏗️ Project Architecture

```text
Raw Automobile Dataset
          |
          v
    Data Collection
          |
          v
    Data Understanding
          |
          v
    Data Cleaning
          |
          v
   Feature Engineering
          |
          v
 Exploratory Data Analysis
          |
          v
   Correlation Analysis
          |
          v
 Machine Learning Preparation
          |
          v
 Multiple Linear Regression
        (Planned)
          |
          v
    Model Evaluation
        (Planned)
```

## 🔍 Project Methodology

### 1. Data Collection and Understanding

The automobile dataset is imported using Pandas and analyzed to understand its structure, attributes and  statistical properties.

The initial analysis includes:

- Loading the CSV dataset.
- Understanding dataset dimensions.
- Examining column names and data types.
- Identifying numerical and categorical variables.
- Generating descriptive statistics.
- Examining unique values across features.

### 2. Data Cleaning and Preprocessing

Data preprocessing is performed to improve data quality and consistency before further analysis.

The following operations are performed:

- Checking for missing and null values.
- Identifying duplicate records.
- Removing unnecessary identifier columns.
- Examining inconsistent categorical values.
- Standardizing automobile brand names.
- Identifying potential outliers.
- Preparing relevant features for exploratory analysis.

The `car_ID` column is removed because it serves as a unique identifier rather than a meaningful pricing feature.

### 3. Feature Engineering

Feature engineering is performed to extract meaningful information from existing dataset attributes.

The automobile brand is extracted from the `CarName` column and stored in a new feature called `CarBrand`.

Inconsistent brand names are corrected to improve data consistency.

| Original Value | Corrected Value |
|---|---|
| toyouta | toyota |
| maxda | mazda |
| Nissan | nissan |
| vokswagen | volkswagen |
| vw | volkswagen |
| porcshce | porsche |

After extracting the automobile brand, the original `CarName` column is removed.

### 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the distribution of automobile prices, identify relationships between variables and  discover meaningful patterns within the dataset.

#### Univariate Analysis

Individual variables are analyzed to understand their distributions and characteristics.

- Automobile price distribution.
- Frequency distribution of categorical variables.
- Insurance risk rating distribution.
- Identification of potential outliers.
- Statistical summary of numerical features.

#### Bivariate Analysis

Relationships between individual features and automobile prices are examined.

The analysis explores factors including:

- Fuel type and car price.
- Engine specifications and car price.
- Vehicle dimensions and car price.
- Horsepower and car price.
- Fuel efficiency and car price.
- Insurance risk rating and car price.

#### Multivariate Analysis

Correlation analysis is performed to understand relationships between multiple numerical variables.

A correlation heatmap is used to identify strongly associated features and potential multicollinearity.

### 5. Data Visualization

Matplotlib and Seaborn are used to generate visualizations that simplify data interpretation and communicate analytical findings.

The project includes:

- Histograms.
- Box plots.
- Count plots.
- Correlation heatmaps.
- Feature-wise price comparisons.
- Numerical distribution analysis.

## 📈 Statistical Analysis

### Automobile Price Summary

| Statistical Measure | Value |
|---|---:|
| Minimum Price | 5,118 |
| Maximum Price | 45,400 |
| Average Price | 13,276.71 |
| Median Price | 10,295 |
| Standard Deviation | 7,988.85 |

The automobile price distribution is positively skewed, indicating that a smaller number of expensive vehicles influence the overall average price.

### Feature Correlation with Car Price

| Feature | Correlation |
|---|---:|
| Engine Size | +0.874 |
| Curb Weight | +0.835 |
| Horsepower | +0.808 |
| Car Width | +0.759 |
| Car Length | +0.683 |
| Highway MPG | -0.698 |
| City MPG | -0.686 |

Engine size, curb weight and  horsepower demonstrate strong positive correlations with automobile prices, making them promising candidate features for predictive modeling.

## 💡 Key Findings and Business Insights

- **Engine Size:** Vehicles with larger engines generally have higher prices.
- **Horsepower:** Higher engine performance is strongly associated with higher automobile prices.
- **Vehicle Weight:** Heavier automobiles tend to have higher prices within the dataset.
- **Vehicle Dimensions:** Car width and length demonstrate positive relationships with automobile prices.
- **Fuel Efficiency:** City and highway mileage demonstrate negative correlations with automobile prices.
- **Fuel Type:** Diesel vehicles have a higher median price than gasoline vehicles in the supplied dataset.
- **Price Distribution:** Automobile prices are right-skewed due to the presence of high-priced vehicles.
- **Data Quality:** The original dataset contains no missing values or exact duplicate records.

These insights can help automobile manufacturers, dealerships and  analysts understand important pricing factors and support data-driven pricing decisions.

Correlation represents statistical association and does not necessarily establish causation.

## 🤖 Machine Learning Approach

### Multiple Linear Regression

Multiple Linear Regression is the proposed machine learning algorithm for predicting automobile prices using multiple independent variables.

The general regression equation is:

```text
Y = β₀ + β₁X₁ + β₂X₂ + ... + βₙXₙ + ε
```

Where:

- `Y` represents the predicted automobile price.
- `β₀` represents the intercept.
- `β₁ ... βₙ` represent regression coefficients.
- `X₁ ... Xₙ` represent independent automobile features.
- `ε` represents the error term.

### Proposed Model Development

- Separate independent and dependent variables.
- Encode categorical features.
- Split the dataset into training and testing sets.
- Fit preprocessing transformations using training data.
- Train the Multiple Linear Regression model.
- Generate predictions using the testing dataset.
- Compare actual and predicted automobile prices.
- Evaluate model performance.
- Analyze residuals and multicollinearity.

### Model Evaluation Metrics

The following evaluation metrics are planned for assessing regression model performance.

| Metric | Description |
|---|---|
| R² Score | Proportion of target variance explained by the model |
| Adjusted R² | Model explanatory power adjusted for the number of predictors |
| MAE | Mean Absolute Error |
| MSE | Mean Squared Error |
| RMSE | Root Mean Squared Error |
| VIF | Variance Inflation Factor for multicollinearity analysis |

**Current Status:** Data cleaning, feature engineering, exploratory data analysis and  correlation analysis are completed. Regression model training and performance evaluation are planned for the next phase.

## 📂 Repository Structure

```text
Car-Price-Prediction/
│
├── eda-linear-regression.ipynb
├── CarPrice_Assignment.csv
├── Data Dictionary - carprices.xlsx
└── README.md
```

| File | Description |
|---|---|
| eda-linear-regression.ipynb | Python notebook containing data preprocessing, feature engineering and  exploratory analysis |
| CarPrice_Assignment.csv | Original automobile dataset |
| Data Dictionary - carprices.xlsx | Detailed dataset feature documentation |
| README.md | Project documentation |

## ⚙️ Installation and Setup

### Prerequisites

Ensure that the following tools are installed:

- Python 3.x
- pip
- Jupyter Notebook
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Car-Price-Prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Car-Price-Prediction
```

### Step 3: Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn notebook
```

For future machine learning implementation:

```bash
pip install scikit-learn statsmodels
```

### Step 4: Update the Dataset Path

Replace the Kaggle-specific dataset path in the notebook with the local dataset path:

```python
data_path = "CarPrice_Assignment.csv"
```

### Step 5: Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the following notebook and execute the cells sequentially:

```text
eda-linear-regression.ipynb
```

## 📋 Project Progress

- [x] Data collection
- [x] Data understanding
- [x] Data cleaning
- [x] Missing-value analysis
- [x] Duplicate-record analysis
- [x] Feature engineering
- [x] Exploratory data analysis
- [x] Statistical visualization
- [x] Correlation analysis
- [ ] Categorical feature encoding for modeling
- [ ] Train-test split
- [ ] Linear Regression model development
- [ ] Model performance evaluation
- [ ] Model deployment

## ⚠️ Project Limitations

- The dataset contains only 205 automobile records.
- The dataset may not represent current automobile market conditions.
- Potential outliers require further investigation before model training.
- Strongly correlated independent variables may introduce multicollinearity.
- Some quantitative variables require appropriate classification before modeling.
- Regression model performance has not yet been evaluated.

## 🚀 Future Enhancements

- Implement Multiple Linear Regression.
- Perform feature selection and multicollinearity analysis.
- Implement Ridge and Lasso Regression.
- Compare performance with Random Forest and Gradient Boosting models.
- Apply cross-validation and hyperparameter tuning.
- Develop an interactive automobile price prediction application using Streamlit.
- Build an interactive analytical dashboard.
- Deploy the trained model using cloud services.
- Expand the dataset with additional automobile records.

## 🌐 Real-World Applications

This project can be extended to support:

- Automobile price estimation.
- Vehicle dealership pricing strategies.
- Automotive market research.
- Vehicle valuation systems.
- Customer purchase decision support.
- Data-driven automobile pricing recommendations.

## 🎓 Skills Demonstrated

- Python Programming
- Data Analysis
- Data Cleaning and Preprocessing
- Exploratory Data Analysis
- Feature Engineering
- Statistical Analysis
- Data Visualization
- Correlation Analysis
- Business Insight Generation
- Machine Learning Fundamentals
- Technical Documentation
- Git and GitHub

## 🏁 Conclusion

This project demonstrates an end-to-end exploratory data analysis workflow for understanding the factors associated with automobile prices.

Through data cleaning, feature engineering, statistical analysis and  visualization, the project identifies engine size, curb weight, horsepower and  vehicle dimensions as important candidate predictors of automobile pricing.

The analytical findings establish a strong foundation for developing an interpretable Multiple Linear Regression model and demonstrate how data science techniques can support real-world business decisions in the automobile industry.


---

⭐ If you find this project useful, consider giving the repository a star!

**Turning raw automobile data into meaningful insights and data-driven pricing solutions.**
