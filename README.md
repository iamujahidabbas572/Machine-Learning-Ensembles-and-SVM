# Machine Learning: SVM and Ensemble Methods

This repository contains the implementation of Support Vector Machines (SVM) and various Ensemble Learning techniques (Bagging and Gradient Boosting) applied to multiple datasets.

## 📌 Project Overview

The project is implemented in a Jupyter Notebook (`a4_i221969.ipynb`) and is divided into two main sections:

### 1. Pulsar Classification using SVM
The first part of the project focuses on classifying real pulsars versus spurious signals using Support Vector Machines.
- **Dataset:** Pulsar dataset (`pulsar_data_train.csv`, `pulsar_data_test.csv`).
- **Preprocessing:** Handling missing values and feature scaling using `StandardScaler`.
- **Model Evaluation:** Training models with different kernels (`linear`, `poly`, `sigmoid`).
- **Validation:** Stratified K-Fold Cross-Validation.
- **Hyperparameter Tuning:** Using `GridSearchCV` to find the optimal parameters.
- **Metrics:** Accuracy, Confusion Matrix, Classification Report, and ROC-AUC Score.

### 2. Ensemble Methods (Bagging & Gradient Boosting)
The second part implements ensemble methods on image classification datasets.
- **Datasets:** MNIST and Fashion MNIST (loaded via `tensorflow.keras.datasets`).
- **Bagging Classifier:** Using `BaggingClassifier` with `DecisionTreeClassifier` as the base estimator to predict image classes. Evaluated using accuracy and confusion matrices.
- **Gradient Boosting (Custom Implementation):** A from-scratch implementation of Gradient Boosting for multiclass classification. Uses `DecisionTreeRegressor` (max depth = 1) as weak learners iteratively updating predictions. Evaluated using Mean Absolute Error (MAE), R² Score, and Accuracy.

## 🛠️ Technologies Used

- Python
- pandas & numpy (Data manipulation)
- matplotlib & seaborn (Data visualization)
- scikit-learn (Machine learning models, preprocessing, evaluation metrics)
- TensorFlow / Keras (For loading MNIST and Fashion MNIST datasets)

## 🚀 How to Run

1. Clone this repository.
2. Ensure you have the required dependencies installed:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn tensorflow
   ```
3. Open the Jupyter Notebook:
   ```bash
   jupyter notebook a4_i221969.ipynb
   ```
4. Run the cells sequentially to see the results.
