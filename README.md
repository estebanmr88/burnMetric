# BurnMetric: Precision Calorie and Workout Tracker

**BurnMetric** is a precision health analytics pipeline developed for **CSS 581: Machine Learning**. Traditional fitness trackers often rely on static, generic heuristic formulas that fail to adapt to individual physiological shifts. This project implements a machine learning architecture that replaces generic equations with a personalized regression model.

### The Problem
During Exploratory Data Analysis of the target Kaggle fitness dataset, I discovered that the reported `Calories Burn` metric lacked genuine underlying mathematical patterns. To demonstrate predictive power, this pipeline implements a **Data Calibration** layer:
1. **Recalibration:** Injects domain-specific sports by calculating base energy expenditure using the clinically validated **Keytel Equation**.
2. **Noise Injection:** Applies Gaussian sensor noise to mimic real-world wearable data.

### Architecture
The model utilizes a **Stacking Ensemble** framework to capture non-linear biometric relationships while minimizing residual error:
* **Level 0 (Base Estimators):** Random Forest Regressor and Gradient Boosting Regressor.
* **Level 1 (Meta-model):** Ridge Regression.
