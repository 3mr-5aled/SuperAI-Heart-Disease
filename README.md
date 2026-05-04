# Heart Disease Prediction

A machine learning project evaluating multiple classification models to predict the presence of heart disease based on clinical diagnostic features.

## Overview

This project focuses on building and evaluating machine learning classification models to detect heart disease. It involves extensive data preprocessing, exploratory data analysis (EDA), and hyperparameter tuning to optimize model performance. 

## Dataset

The dataset consists of clinical attributes, including:
- **Demographics:** Age, Gender
- **Clinical Measurements:** Resting blood pressure (BP), Serum cholesterol, Maximum heart rate achieved (Max HR)
- **Diagnostic Results:** Chest pain type, Fasting blood sugar (FBS over 120), Resting electrocardiographic results (EKG results), Exercise-induced angina, ST depression, Slope of the peak exercise ST segment, Number of major vessels colored by fluoroscopy, Thallium stress test results.
- **Target Variable:** `Heart Disease` (Yes/No)

## Models Evaluated

The following models were trained, tuned via Grid Search, and evaluated:
- Logistic Regression
- Support Vector Machine (SVM)
- Decision Tree Classifier
- K-Nearest Neighbors (KNN)

Evaluation metrics include Accuracy, Precision, Recall, F1-score, and Confusion Matrices.

## Project Structure

- `Heart-Disease-SuperAI.ipynb`: The main Jupyter Notebook containing all data preprocessing, EDA, model training, and evaluation.
- `data/`: Directory containing the training (`train_data.csv`) and testing (`test_data.csv`) datasets.
- `Project-Guide.pdf`: The original project specifications and requirements.
- `Report-Heart-Disease-SuperAI.docx`: Comprehensive report detailing the methodology, visualizations, and conclusions.

## Academic Context

This project was developed as part of the **Artificial Intelligence (AI) course** at the **Faculty of Computer and Information Sciences, Ain Shams University**.

**Supervised by:** Dr. Verena Nashaat

### Team SuperAI

- Omar Mohamed Abdelmoaty Mohie
- Amr Khaled Hassan Morsy
- Mahmoud Mohamed Abdelsalam Nassar
- Mohamed Gamal Abbas Ibrahim
- Essam Mohamed Elshahat Nour Elatar
- Mohanad Refaie Hussein Abdelrazek

## License

This project is licensed under the [MIT License](LICENSE).
