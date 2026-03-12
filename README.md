#  Unemployment Rate Analysis in India

##  Project Overview

This project analyzes unemployment trends in India using Python data
analysis and visualization techniques. The goal is to understand
unemployment patterns across **time, regions, and economic conditions**
and build a simple predictive model.

The project performs **Exploratory Data Analysis (EDA)** and applies a
**Linear Regression model** to analyze unemployment trends.

------------------------------------------------------------------------

#  Objectives

-   Analyze unemployment trends across India
-   Understand the **impact of COVID‑19 on unemployment**
-   Compare unemployment across **different regions/states**
-   Study **urban vs rural unemployment patterns**
-   Identify **monthly trends**
-   Build a **simple prediction model using Linear Regression**

------------------------------------------------------------------------

#  Dataset Information

Dataset used: **Unemployment in India**

Main features in the dataset:

  -----------------------------------------------------------------------
  Feature                  Description
  ------------------------ ----------------------------------------------
  Region                   State or region of India

  Date                     Date of observation

  Estimated Unemployment   Percentage of unemployment
  Rate (%)                 

  Estimated Employed       Number of employed individuals

  Estimated Labour         Labour participation percentage
  Participation Rate (%)   

  Area                     Urban or Rural
  -----------------------------------------------------------------------

Dataset file used:

Unemployment in India.csv

------------------------------------------------------------------------

#  Technologies Used

-   Python
-   NumPy
-   Pandas
-   Matplotlib
-   Seaborn
-   Scikit-learn

------------------------------------------------------------------------

#  Project Workflow

###  Data Loading

Dataset is loaded using **Pandas**.

###  Data Cleaning

-   Removed missing values
-   Cleaned column names
-   Converted Date column to datetime
-   Sorted dataset by date

###  Exploratory Data Analysis (EDA)

The project performs multiple analyses:

-       Unemployment Trend Over Time
-   COVID‑19 Impact Analysis
-   State‑wise Unemployment Analysis
-   Urban vs Rural Comparison
-   Correlation Analysis
-   Monthly Trend Analysis

------------------------------------------------------------------------

#  Machine Learning Model

A **Linear Regression model** is used to predict unemployment trends.

Steps: 1. Create time index 2. Split dataset into training and testing
sets 3. Train Linear Regression model 4. Evaluate model using **R²
score**

------------------------------------------------------------------------

#  Visualizations

The project generates:

-   Unemployment trend graph
-   COVID impact boxplot
-   State‑wise unemployment bar chart
-   Urban vs rural comparison
-   Correlation heatmap
-   Monthly unemployment trend
-   Regression prediction graph

------------------------------------------------------------------------

# How to Run the Project

### Install Required Libraries

pip install numpy pandas matplotlib seaborn scikit-learn

### Run the Python Script

python unemployment_analysis.py

------------------------------------------------------------------------

#  Project Structure

OIBSIP_DataScience_Task4/ │ ├── Unemployment in India.csv ├──
unemployment_analysis.py └── README.md

------------------------------------------------------------------------

# Key Insights

-   Unemployment increased during the **COVID‑19 period**
-   Some regions consistently show higher unemployment
-   Urban and rural unemployment trends differ
-   Monthly variations indicate seasonal employment patterns

------------------------------------------------------------------------

#  Future Improvements

Possible improvements:

-   Use advanced ML models (Random Forest, XGBoost)
-   Apply time series forecasting (ARIMA, Prophet)
-   Build an interactive dashboard
-   Create a web app using Streamlit

------------------------------------------------------------------------

#  Author

Harshit Shukla
