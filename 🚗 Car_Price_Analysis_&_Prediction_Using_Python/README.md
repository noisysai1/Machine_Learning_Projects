# 🚗 Car Price Analysis and Prediction Using Python

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-Data_Visualization-blue?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-EDA_Completed-success?style=for-the-badge)

## 📌 Project Overview

Understanding the factors that influence automobile prices is essential for manufacturers, dealerships, consumers and  automotive market analysts.

This project performs comprehensive Exploratory Data Analysis (EDA) on an automobile dataset to identify the key characteristics associated with car prices. It explores vehicle specifications, engine performance, fuel 
efficiency, physical dimensions, insurance risk ratings and brand information to uncover meaningful patterns and relationships.

The project focuses on data quality assessment, data preprocessing feature engineering, statistical analysis and  data visualization establishing a foundation for developing a linear regression-based car price prediction model.

---

## 🎯 Business Problem

Car prices vary significantly depending on several technical, physical, 
and market-related characteristics. Understanding these relationships 
can help automotive businesses make more informed pricing decisions.

This project aims to answer the following business questions:

- Which automobile characteristics are most strongly associated with price?
- How do engine size, horsepower and  vehicle weight relate to car prices?
- How do fuel type, aspiration and  vehicle body style influence price distributions?
- What patterns exist between fuel efficiency and automobile prices?
- How can raw automobile data be transformed into a structured dataset 
  suitable for predictive modeling?
- Which features should be considered when developing a car price 
  prediction model?

---

## 📊 Dataset Overview

The dataset contains automobile specifications and corresponding prices 
for 205 vehicle observations.

The accompanying data dictionary references the UCI Machine Learning 
Repository's Automobile dataset.

**Dataset Reference:**  
[UCI Machine Learning Repository – Automobile Dataset](https://archive.ics.uci.edu/ml/datasets/Automobile)

### Dataset Summary

| Attribute | Description |
|---|---|
| Dataset | CarPrice_Assignment.csv |
| Total Observations | 205 |
| Original Columns | 26 |
| Integer Columns | 8 |
| Floating-Point Columns | 8 |
| Categorical Columns | 10 |
| Missing Values | 0 |
| Duplicate Records | 0 |
| Unique Brands After Cleaning | 22 |
| Columns After Preprocessing | 25 |
| Target Variable | price |
| Problem Type | Regression |
| Current Stage | Exploratory Data Analysis |

### Feature Description

The dataset contains a combination of numerical and categorical variables 
representing different automobile characteristics.

| Feature | Description |
|---|---|
| `car_ID` | Unique identifier for each automobile |
| `symboling` | Assigned insurance risk rating |
| `CarName` | Automobile manufacturer and model name |
| `fueltype` | Fuel type, such as gasoline or diesel |
| `aspiration` | Standard or turbo aspiration |
| `doornumber` | Number of vehicle doors |
| `carbody` | Automobile body style |
| `drivewheel` | Drive wheel configuration |
| `enginelocation` | Front or rear engine location |
| `wheelbase` | Distance between front and rear axles |
| `carlength` | Overall vehicle length |
| `carwidth` | Overall vehicle width |
| `carheight` | Overall vehicle height |
| `curbweight` | Vehicle weight without occupants or baggage |
| `enginetype` | Type of automobile engine |
| `cylindernumber` | Number of engine cylinders |
| `enginesize` | Engine size |
| `fuelsystem` | Fuel delivery system |
| `boreratio` | Engine bore measurement |
| `stroke` | Engine stroke measurement |
| `compressionratio` | Engine compression ratio |
| `horsepower` | Engine power output |
| `peakrpm` | Peak engine revolutions per minute |
| `citympg` | Fuel efficiency during city driving |
| `highwaympg` | Fuel efficiency during highway driving |
| `price` | Automobile price — target variable |

The `CarBrand` feature is additionally created during feature engineering by extracting manufacturer information from `CarName`.

---

## 🛠️ Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Data analysis and programming |
| Pandas | Data manipulation, cleaning and  transformation |
| NumPy | Numerical operations |
| Matplotlib | Statistical data visualization |
| Seaborn | Distribution analysis and correlation visualization |
| Jupyter Notebook | Interactive development and analysis |
| Microsoft Excel | Dataset documentation and feature interpretation |
| Git and GitHub | Version control and project documentation |

---

## 🔄 Project Workflow

```mermaid
flowchart TD
    A[Automobile Dataset] --> B[Data Understanding]
    B --> C[Data Quality Assessment]
    C --> D[Data Cleaning]
    D --> E[Feature Engineering]
    E --> F[Exploratory Data Analysis]
    F --> G[Statistical Analysis]
    G --> H[Correlation Analysis]
    H --> I[Business Insights]
    I --> J[Future Regression Modeling]
```

The workflow follows a structured data analytics approach, beginning with raw data inspection and progressing toward actionable insights and predictive modeling readiness.

---

## 🧹 Data Cleaning and Preprocessing

Data preprocessing was performed to improve data consistency, remove unnecessary attributes and prepare the dataset for meaningful analysis.

### 1. Data Inspection

The initial dataset was examined using Pandas to understand:

- Dataset dimensions
- Column names and data types
- Unique values
- Numerical summary statistics
- Categorical feature distributions
- Potential data quality issues

```python
df.head()
df.shape
df.info()
df.nunique()
df.describe()
df.describe(include='object')
```

### 2. Missing Value Analysis

Missing values were identified using:

```python
df.isna().sum()
```

No missing values were identified across the dataset.

Therefore, missing value imputation was not required.

### 3. Duplicate Record Analysis

```python
df.duplicated().sum()
```

No duplicate records were identified in the original dataset.

### 4. Removal of Unnecessary Columns

The `car_ID` column was removed because it represents a unique 
identifier rather than a meaningful automobile characteristic.

```python
df.drop('car_ID', axis=1, inplace=True)
```

Removing identifier columns helps prevent irrelevant information from 
being included in subsequent predictive analysis.

---

## ⚙️ Feature Engineering

### Automobile Brand Extraction

The original `CarName` column contains both manufacturer and model 
information.

To create a more meaningful categorical feature, the manufacturer 
name was extracted from the first word of each automobile name.

```python
df['CarBrand'] = df.CarName.apply(lambda s: s.split()[0])
```

### Brand Name Standardization

Several inconsistent brand names were identified, including spelling 
errors, abbreviations and  capitalization differences.

These inconsistencies were corrected using a mapping dictionary.

```python
brand_map = {
    'toyouta': 'toyota',
    'Nissan': 'nissan',
    'maxda': 'mazda',
    'vokswagen': 'volkswagen',
    'vw': 'volkswagen',
    'porcshce': 'porsche'
}

df['CarBrand'] = df.CarBrand.apply(
    lambda s: brand_map[s] if s in brand_map else s
)
```

| Original Brand Name | Standardized Brand Name |
|---|---|
| toyouta | toyota |
| Nissan | nissan |
| maxda | mazda |
| vokswagen | volkswagen |
| vw | volkswagen |
| porcshce | porsche |

After standardization, the dataset contains 22 unique automobile brands.

The original `CarName` column was subsequently removed.

```python
df.drop('CarName', axis=1, inplace=True)
```

### Most Frequently Represented Brands

| Automobile Brand | Number of Records |
|---|---:|
| Toyota | 32 |
| Nissan | 18 |
| Mazda | 17 |
| Honda | 13 |
| Mitsubishi | 13 |
| Volkswagen | 12 |
| Subaru | 12 |
| Peugeot | 11 |
| Volvo | 11 |
| Dodge | 9 |

Toyota is the most frequently represented automobile manufacturer in the dataset.

Brand representation reflects the composition of this dataset and should not be interpreted as overall automotive market share.

---

## 📈 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was conducted to understand data distributions identify potential outliers, investigate relationships between variables and discover patterns associated with automobile prices.

### 1. Automobile Price Distribution

Histograms and box plots were used to examine the distribution of automobile prices.

```python
sns.histplot(df['price'])
sns.boxplot(x=df['price'])
```

### Price Summary Statistics

| Statistical Measure | Value |
|---|---:|
| Total Observations | 205 |
| Minimum Price | 5,118.00 |
| Maximum Price | 45,400.00 |
| Mean Price | 13,276.71 |
| Median Price | 10,295.00 |
| Standard Deviation | 7,988.85 |
| First Quartile (Q1) | 7,788.00 |
| Third Quartile (Q3) | 16,503.00 |

### Key Observations

- Automobile prices exhibit a right-skewed distribution.
- The mean price is higher than the median price.
- Higher-priced automobiles contribute to the extended upper tail.
- Potential outliers are visible in the price distribution.
- The middle 50% of automobile prices range from 7,788 to 16,503.

Potential outliers were identified through visualization but were not removed from the dataset.

These observations are important when selecting preprocessing strategies and evaluating future regression models.

---

### 2. Insurance Risk Rating Analysis

The `symboling` feature represents the assigned insurance risk rating of an automobile.

According to the data dictionary, a rating of +3 represents a higher-risk automobile, while -3 represents a relatively safer automobile.

Count plots and box plots were used to investigate the distribution of insurance risk ratings and their relationship with automobile prices.

```python
sns.countplot(x='symboling', data=df)

sns.boxplot(
    x='symboling',
    y='price',
    data=df
)
```

The analysis indicates that automobile price distributions vary across different insurance risk rating categories.

---

### 3. Fuel Type Analysis

The relationship between fuel type and automobile price was explored using box plots.

```python
sns.boxplot(
    x='fueltype',
    y='price',
    data=df
)
```

| Fuel Type | Average Price | Median Price |
|---|---:|---:|
| Gasoline | 12,999.80 | 9,989.00 |
| Diesel | 15,838.15 | 13,852.50 |

Diesel automobiles have higher average and median prices than gasoline automobiles within this dataset.

This difference represents an observed association and does not establish that fuel type alone determines automobile price.

---

### 4. Aspiration Analysis

The relationship between engine aspiration and automobile prices was explored using box plots.

```python
sns.boxplot(
    x='aspiration',
    y='price',
    data=df
)
```

This analysis provides a visual comparison of price distributions between standard and turbocharged automobiles.

---

### 5. Vehicle Characteristics Analysis

Additional box plots were generated to explore automobile prices across different vehicle characteristics.

The analyzed features include:

- Automobile brand
- Body style
- Number of doors
- Drive wheel configuration
- Engine location
- Engine type
- Number of cylinders
- Fuel system
- Horsepower
- Engine size
- Curb weight
- Peak RPM
- City mileage
- Highway mileage

These visualizations help identify differences in price distributions and potential relationships between automobile specifications and the target variable.

---

## 🔍 Correlation Analysis

A Pearson correlation matrix was used to investigate linear relationships between numerical automobile features.

A heatmap was generated using Seaborn to visualize positive and negative correlations.

```python
plt.figure(figsize=(12, 8))

corr = df.select_dtypes(include='number').corr()

sns.heatmap(
    corr,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.show()
```

### Features Most Strongly Associated With Car Price

| Feature | Correlation With Price | Relationship |
|---|---:|---|
| Engine Size | +0.874 | Strong Positive |
| Curb Weight | +0.835 | Strong Positive |
| Horsepower | +0.808 | Strong Positive |
| Car Width | +0.759 | Strong Positive |
| Highway MPG | -0.698 | Negative |
| City MPG | -0.686 | Negative |
| Car Length | +0.683 | Positive |
| Wheelbase | +0.578 | Positive |
| Bore Ratio | +0.553 | Positive |

### Correlation Interpretation

**Engine Size**

Engine size has the strongest positive correlation with automobile price among the analyzed numerical features. Vehicles with larger engines generally have higher prices within this dataset.

**Curb Weight**

Heavier automobiles tend to be associated with higher prices potentially reflecting differences in vehicle size, construction and equipment.

**Horsepower**

Automobiles with higher horsepower generally have higher prices,  highlighting the relationship between engine performance and vehicle pricing.

**Vehicle Dimensions**

Car width, car length and  wheelbase demonstrate positive relationships with automobile prices.

**Fuel Efficiency**

City MPG and highway MPG demonstrate negative correlations with price. Higher-priced vehicles in this dataset tend to have lower fuel efficiency.

Correlation measures statistical association and should not be interpreted as proof of causation.

---

## 📉 Data Visualizations

The project uses multiple statistical visualization techniques to communicate findings effectively.

| Visualization | Analytical Purpose |
|---|---|
| Histogram | Understand automobile price distribution |
| Box Plot | Identify potential outliers |
| Count Plot | Analyze insurance risk rating frequencies |
| Categorical Box Plots | Compare prices across vehicle categories |
| Correlation Heatmap | Identify numerical feature relationships |
| Multiple Subplots | Compare automobile characteristics efficiently |

The visualizations are available directly within the Jupyter Notebook.

---

## 💡 Key Findings

The analysis produced the following findings:

1. **Engine size is the strongest numerical correlate of car price.**

   Engine size demonstrates a correlation of approximately 0.87 with automobile price.

2. **Engine performance is closely associated with pricing.**

   Horsepower demonstrates a strong positive relationship with automobile price.

3. **Vehicle weight and dimensions are important pricing indicators.**

   Curb weight, car width and  car length demonstrate positive correlations with automobile prices.

4. **Fuel efficiency has an inverse relationship with price.**

   Higher-priced automobiles generally demonstrate lower city and highway mileage within the analyzed dataset.

5. **Diesel automobiles have higher typical prices.**

   Both average and median prices are higher for diesel automobiles compared with gasoline automobiles in this dataset.

6. **Automobile prices are right-skewed.**

   A relatively small number of expensive automobiles contribute to the extended upper tail of the price distribution.

7. **Feature engineering improves data consistency.**

   Extracting and standardizing automobile brand names reduces inconsistent categorical values and improves interpretability.

8. **The dataset demonstrates good basic data quality.**

   No missing values or duplicate records were identified in the original dataset.

---

## 🏢 Business Applications

The insights generated through this project can support several potential automotive business applications.

### Automotive Manufacturers

- Understand vehicle characteristics associated with higher prices.
- Support product positioning and pricing analysis.
- Identify performance and design characteristics for further study.

### Automobile Dealerships

- Compare vehicle specifications across price segments.
- Support data-driven inventory and pricing decisions.
- Identify characteristics associated with premium automobiles.

### Consumers

- Understand how automobile specifications relate to prices.
- Compare engine performance, vehicle size and  fuel efficiency.
- Support informed vehicle purchasing decisions.

### Automotive Market Analysts

- Investigate pricing patterns across automobile manufacturers.
- Analyze relationships between technical specifications and price.
- Establish a foundation for predictive pricing analytics.

These are potential applications of the analysis rather than 
validated business outcomes.

---

## 🤖 Predictive Modeling Roadmap

The current project establishes the exploratory and preprocessing 
foundation for developing a car price prediction model.

The next phase will focus on implementing Multiple Linear Regression 
to estimate automobile prices using relevant vehicle characteristics.

### Proposed Modeling Workflow

```mermaid
flowchart LR
    A[Cleaned Dataset] --> B[Feature Encoding]
    B --> C[Feature Selection]
    C --> D[Train Test Split]
    D --> E[Linear Regression]
    E --> F[Model Evaluation]
    F --> G[Price Prediction]
```

### Planned Implementation

- Encode categorical variables using One-Hot Encoding.
- Separate independent variables from the target variable.
- Split the dataset into training and testing subsets.
- Investigate multicollinearity between numerical features.
- Evaluate potential outlier treatment strategies.
- Train a Multiple Linear Regression model.
- Evaluate model performance on unseen data.
- Analyze prediction residuals and regression assumptions.
- Compare predicted prices with actual automobile prices.

### Proposed Evaluation Metrics

| Metric | Purpose |
|---|---|
| R-Squared (R²) | Measure explained variance |
| Adjusted R-Squared | Account for the number of predictors |
| Mean Absolute Error (MAE) | Measure average absolute prediction error |
| Mean Squared Error (MSE) | Measure average squared prediction error |
| Root Mean Squared Error (RMSE) | Measure prediction error in target units |

Model training and evaluation are planned enhancements. No model 
accuracy or prediction performance is claimed in the current version.

---

## 📂 Repository Structure

```text
Car-Price-Analysis-and-Prediction/
│
├── eda-linear-regression.ipynb
├── CarPrice_Assignment.csv
├── Data Dictionary - carprices.xlsx
├── README.md
└── .gitignore
```

| File | Description |
|---|---|
| `eda-linear-regression.ipynb` | Main data analysis and visualization notebook |
| `CarPrice_Assignment.csv` | Original automobile dataset |
| `Data Dictionary - carprices.xlsx` | Feature definitions and dataset documentation |
| `README.md` | Project documentation |
| `.gitignore` | Recommended Git configuration for excluding temporary files |

---


## ⚠️ Project Limitations

- The dataset contains only 205 automobile observations.
- Brand representation is uneven across manufacturers.
- The analysis is based on historical automobile data and may not 
  reflect current market prices.
- Potential outliers have been identified but not treated.
- The notebook groups some integer-valued numerical features with 
  categorical features for box plot visualization.
- Correlation analysis does not establish causal relationships.
- Linear regression model training and validation are not yet implemented.

---

## 🔮 Future Enhancements

- Implement Multiple Linear Regression.
- Apply One-Hot Encoding to categorical features.
- Investigate feature selection techniques.
- Perform multicollinearity analysis using VIF.
- Explore logarithmic transformation of the target variable.
- Implement cross-validation.
- Compare Linear Regression, Ridge and  Lasso models.
- Explore Random Forest and Gradient Boosting regression.
- Perform hyperparameter optimization.
- Develop an interactive automobile pricing dashboard.
- Build a Streamlit application for automobile price prediction.
- Expand the dataset using more recent automobile market data.

---

## 🧠 Skills Demonstrated

This project demonstrates practical knowledge in:

- Python Programming
- Data Analytics
- Exploratory Data Analysis
- Data Cleaning and Preprocessing
- Data Quality Assessment
- Feature Engineering
- Descriptive Statistics
- Statistical Data Visualization
- Correlation Analysis
- Business Intelligence
- Analytical Problem-Solving
- Business Insight Generation
- Predictive Modeling Preparation
- Technical Documentation

---

## 📝 Conclusion

This project demonstrates how structured data analysis can transform raw automobile data into meaningful insights about vehicle pricing.

Through data cleaning, feature engineering, exploratory analysis and statistical visualization, the project identifies engine size,  curb weight, horsepower, vehicle dimensions and fuel efficiency 
as important characteristics associated with automobile prices.

The findings highlight the value of understanding data quality and feature relationships before developing machine learning models.

The completed exploratory analysis provides a foundation for future regression modeling, predictive analytics and data-driven decision-making within the automotive industry.

---

## 🙏 Acknowledgments

- UCI Machine Learning Repository for the referenced automobile dataset.
- Python open-source community.
- Pandas, NumPy, Matplotlib and Seaborn development communities.
