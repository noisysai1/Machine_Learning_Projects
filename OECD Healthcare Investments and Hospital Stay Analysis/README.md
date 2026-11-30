## Project Overview

Healthcare infrastructure plays an important role in improving healthcare accessibility, patient care, diagnostic capabilities and hospital operational efficiency. 
Understanding the relationship between healthcare resources and hospital length of stay can help healthcare organizations make informed decisions regarding infrastructure investments and resource allocation.
This project performs exploratory data analysis (EDA) and statistical analysis on historical healthcare data across 32 countries from 1990 to 2018. 
The analysis focuses on hospital length of stay, MRI units, CT scanners and hospital bed availability to identify historical trends, statistical relationships and variations in healthcare infrastructure.
Using Python and data visualization libraries, this project transforms healthcare data into meaningful analytical insights that can support healthcare planning, operational analysis and future research.

## Problem Statement

Healthcare organizations invest in medical equipment and hospital infrastructure to improve healthcare delivery. 
However, understanding how these resources relate to hospital length of stay requires systematic data analysis.
This project investigates historical healthcare infrastructure trends and examines whether changes in medical equipment and hospital resource availability are associated with changes in hospital length of stay.

## Project Objectives

- Analyze healthcare infrastructure data across 32 countries.
- Identify historical trends in hospital length of stay.
- Evaluate changes in MRI units, CT scanners and hospital beds.
- Calculate annual mean and variance for healthcare indicators.
- Explore statistical relationships between healthcare infrastructure variables.
- Identify positive and negative correlations using a correlation matrix.
- Generate meaningful insights through statistical visualizations.
- Support data-driven healthcare infrastructure planning.

## Dataset Description

The dataset contains historical healthcare indicators covering 32 countries over a 29-year period.

| Dataset Attribute | Description |
|---|---|
| Total Records | 518 |
| Total Features | 6 |
| Countries | 32 |
| Starting Year | 1990 |
| Ending Year | 2018 |
| Time Period | 29 Years |
| Missing Values | 0 |
| Duplicate Records | 0 |
| File Format | CSV |

### Data Dictionary

| Feature | Data Type | Description |
|---|---|---|
| Location | String | Country identification code |
| Time | Integer | Year of observation |
| Hospital_Stay | Float | Hospital length of stay |
| MRI_Units | Float | MRI equipment availability indicator |
| CT_Scanners | Float | CT scanner availability indicator |
| Hospital_Beds | Float | Hospital bed availability indicator |

## Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Programming and data analysis |
| Pandas | Data manipulation, aggregation, and exploration |
| NumPy | Numerical computing library |
| Matplotlib | Statistical and trend visualization |
| Seaborn | Correlation analysis and heatmap visualization |
| Jupyter Notebook | Interactive analytical development |

## Project Architecture

**Healthcare Dataset → Data Loading → Data Validation → Exploratory Data Analysis → Statistical Analysis → Data Visualization → Correlation Analysis → Healthcare Insights**

## Project Methodology

### 1. Data Collection and Loading

The healthcare dataset was imported into a Pandas DataFrame for further analysis.

The initial process involved:

- Importing required Python libraries.
- Loading the CSV dataset.
- Displaying the first five observations.
- Understanding the dataset structure.
- Identifying available healthcare indicators.

### 2. Data Exploration and Quality Validation

Initial data exploration was performed to understand the quality, structure, and completeness of the dataset.

The following operations were performed:

- Dataset dimension identification.
- Missing value analysis.
- Data type verification.
- DataFrame information analysis.
- Initial record inspection.

Additional dataset validation confirmed that the dataset contains no missing values or fully duplicated records.

However, the MRI_Units and Hospital_Beds columns contain identical values and require validation against the original data source.

### 3. Exploratory Data Analysis

Exploratory data analysis was performed to understand the historical behavior of healthcare indicators.

The dataset was grouped by observation year to calculate annual statistical measurements.

The analysis focused on:

- Hospital length of stay.
- MRI equipment availability.
- CT scanner availability.
- Hospital bed availability.
- Historical healthcare infrastructure trends.
- Variability across annual observations.

### 4. Hospital Length of Stay Analysis

Hospital length of stay was analyzed using annual mean and variance.

The analysis helps identify changes in hospital stay duration and variations across available country observations.

Key observations:

- The average hospital stay decreased from approximately 9.58 in 1990 to 6.24 in 2018.
- The endpoint averages represent an approximate reduction of 34.82%.
- Observation year demonstrated a negative correlation with hospital length of stay.

These findings indicate a historical decline in average hospital length of stay across available observations.

### 5. MRI Units Analysis

MRI equipment availability was analyzed using annual mean and variance calculations.

The analysis focused on:

- Historical MRI availability trends.
- Changes in diagnostic infrastructure.
- Annual variability in MRI availability.
- Relationships with other healthcare indicators.

The average MRI availability indicator increased from approximately 0.87 in 1990 to 14.58 in 2018.

### 6. CT Scanner Analysis

CT scanner availability was evaluated to understand historical changes in diagnostic imaging infrastructure.
Annual mean and variance visualizations were used to examine equipment availability and variability.
The average CT scanner availability indicator increased from 6.55 in 1990 to approximately 21.65 in 2018.

### 7. Hospital Bed Analysis

Hospital bed availability was analyzed using annual mean and variance calculations.
The objective was to explore historical changes in hospital capacity and infrastructure.
However, the supplied Hospital_Beds column contains values identical to MRI_Units. Therefore, independent conclusions regarding hospital bed availability require further source validation.

### 8. Statistical Analysis

Statistical analysis was performed using annual mean and sample variance.

**Mean Analysis**

Mean analysis was used to calculate the average value of each healthcare indicator for every observation year.

**Variance Analysis**

Variance analysis was used to understand the dispersion and variability of healthcare indicators across available country observations.
Annual mean and variance plots provide exploratory information about changes in healthcare indicators over time. Formal time-series stationarity testing was not performed.

### 9. Correlation Analysis

Pearson correlation analysis was performed to identify statistical relationships between numerical healthcare indicators.
A correlation heatmap was generated using Seaborn to visualize positive and negative relationships.

| Variable Relationship | Correlation | Interpretation |
|---|---:|---|
| Year vs. Hospital Stay | -0.360 | Negative correlation |
| Year vs. MRI Units | 0.478 | Moderate positive correlation |
| Year vs. CT Scanners | 0.275 | Weak positive correlation |
| MRI Units vs. CT Scanners | 0.760 | Strong positive correlation |
| MRI Units vs. Hospital Stay | 0.059 | Very weak positive correlation |
| CT Scanners vs. Hospital Stay | 0.249 | Weak positive correlation |
| MRI Units vs. Hospital Beds | 1.000 | Identical dataset values |

The correlation analysis identifies statistical associations between healthcare indicators. These relationships do not establish causation.

## Key Findings

- Average hospital length of stay decreased by approximately 34.82% between the first and last observation years.
- MRI equipment availability increased substantially over the observation period.
- CT scanner availability demonstrated an overall increase between 1990 and 2018.
- MRI units and CT scanners demonstrated a strong positive correlation of approximately 0.76.
- Observation year and hospital length of stay demonstrated a negative correlation of approximately -0.36.
- MRI availability showed a very weak relationship with hospital length of stay.
- CT scanner availability showed a weak positive relationship with hospital length of stay.
- MRI units and hospital beds contain identical values, highlighting an important data quality concern.
- Changes in healthcare equipment availability alone cannot explain changes in hospital length of stay.

## Data Visualizations

The project includes the following statistical visualizations:

| Visualization | Purpose |
|---|---|
| Hospital Stay Mean | Analyze annual average hospital stay |
| Hospital Stay Variance | Examine hospital stay variability |
| MRI Units Mean | Analyze MRI availability trends |
| MRI Units Variance | Examine MRI availability variability |
| CT Scanners Mean | Analyze CT scanner availability trends |
| CT Scanners Variance | Examine CT scanner variability |
| Hospital Beds Mean | Explore the supplied hospital bed indicator |
| Hospital Beds Variance | Examine the supplied hospital bed indicator variability |
| Correlation Heatmap | Identify relationships between numerical variables |

## Business Applications

The analytical methodology demonstrated in this project can support:

### Healthcare Infrastructure Planning

Evaluate historical healthcare infrastructure trends to support future investment planning.

### Hospital Resource Allocation

Explore healthcare resource availability and identify areas requiring further investigation.

### Healthcare Operational Analytics

Analyze historical hospital stay patterns to support operational research.

### Medical Equipment Planning

Understand historical changes in diagnostic equipment availability.

### Healthcare Policy Research

Support exploratory research into healthcare infrastructure and hospital performance indicators.

### Business Intelligence

Transform healthcare datasets into meaningful statistical reports and visualizations for decision-making.

## Project Structure

```text
OECD-Healthcare-Investments-and-Hospital-Stay-Analysis/
│
├── README.md
├── healthcare_analysis.ipynb
├── Healthcare_Investments_and_Hospital_Stay.csv
├── requirements.txt
└── .gitignore


## Skills Demonstrated

- Python Programming
- Healthcare Data Analytics
- Exploratory Data Analysis
- Data Quality Assessment
- Data Validation
- Data Manipulation
- Data Aggregation
- Descriptive Statistics
- Mean and Variance Analysis
- Pearson Correlation Analysis
- Historical Trend Analysis
- Data Visualization
- Analytical Problem-Solving
- Business Intelligence
- Data Interpretation

## Project Limitations

- The original dataset source and measurement units require additional documentation.
- MRI_Units and Hospital_Beds contain identical values and require source verification.
- Country coverage may vary across observation years.
- Annual averages are not necessarily representative of a consistent set of countries.
- Correlation analysis does not establish causal relationships.
- Healthcare expenditure amounts are not included in the dataset.
- Formal stationarity and hypothesis testing were not performed.
- The current implementation focuses on exploratory analysis rather than predictive modeling.

## Future Enhancements

- Validate healthcare indicators against the original OECD data source.
- Perform detailed country-level healthcare comparisons.
- Incorporate healthcare expenditure and population data.
- Implement formal statistical hypothesis testing.
- Perform ADF and KPSS stationarity tests.
- Develop regression models for hospital length of stay.
- Implement time-series forecasting techniques.
- Create interactive healthcare dashboards using Power BI or Tableau.
- Automate healthcare data ingestion and preprocessing.
- Develop additional healthcare performance indicators.

** Conclusion**

This project demonstrates the application of Python, exploratory data analysis, statistical analysis, and data visualization to historical healthcare data.
The analysis identifies changes in healthcare infrastructure indicators and hospital length of stay while examining statistical relationships between medical equipment availability and hospital performance indicators.
The project highlights the importance of data quality validation, statistical interpretation, and effective visualization in healthcare analytics.
It also establishes a foundation for future healthcare research, predictive analytics, and data-driven infrastructure planning.
