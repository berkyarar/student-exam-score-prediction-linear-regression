# Student Exam Score Prediction (Multiple Linear Regression)

This project predicts student exam scores using **multiple linear regression** based on study hours, sleep hours,
attendance rate, and social media usage.  
The dataset used is `2-multiplegradesdataset.csv`.

---

## 📌 Features

- **Exploratory Data Analysis (EDA)**
    - Pairplot for visualizing relationships
    - Correlation matrix & heatmap
    - Regression plot between `Study Hours` and `Exam Score`
- **Modeling**
    - Train/test split (25% test set, random_state=15)
    - Feature scaling with `StandardScaler`
    - Linear Regression model training
- **Evaluation**
    - Performance metrics: MSE, MAE, RMSE, R², Adjusted R²
    - Residual analysis with KDE plot
- **Predictions**
    - Single and batch predictions for sample students

---

## 🛠️ Tech Stack

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/username/student-score-prediction.git
   cd student-score-prediction

2. Install requirements:
   pip install -r requirements.txt

3. Run the script:
   python main.py

📂 Dataset

File: 2-multiplegradesdataset.csv

Source: educational dataset for regression practice

📌 Note

This project demonstrates a complete machine learning workflow, from data preprocessing and visualization to model training, evaluation, and prediction.
