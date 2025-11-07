# **Project 4: Hashimotos Multi-Output Symptom Predictor (MLP)**

DISCLAMER: EDUCATIONAL USE ONLY  
This project uses synthetic, generated data for the purpose of demonstrating machine learning architecture (Multi-Output Regression, MLP, and preprocessing). The model's predictions are not based on real patient data and must not be used for medical advice, diagnosis, or treatment decisions. Always consult a qualified healthcare professional.

This project demonstrates **Multi-Output Regression** using a Sequential Multi-Layer Perceptron (MLP) to predict two distinct clinical outcomes simultaneously: **Symptom Severity (1-10 scale)** and **Symptom Frequency (episodes/week)**, based on patient bio-markers.

## **Technical Deep Dive & Key Concepts**

This project's complexity lies in handling mixed tabular data and creating a custom model architecture to predict two separate numerical targets from the same input.

### **1\. Preprocessing Pipeline (ColumnTransformer)**

Since the input data mixes continuous numerical features (TPO/TG levels) and categorical features (Sex, Medication Status), a standard model cannot process it directly.

|

| Step | Tool | Purpose |  
| Scaling | StandardScaler | Applies standard scaling to numerical data, preventing high values (like TPO/TG) from dominating the learning process. |  
| Encoding | OneHotEncoder | Converts categorical data (e.g., 'M', 'F', 'Yes', 'No') into a numerical format (0s and 1s) that the neural network can interpret. |

### **2\. Multi-Output MLP Architecture**

The core model is an MLP that splits into two separate "prediction heads" at the end. This allows the network to calculate the error (loss) for Severity and Frequency independently while sharing the core pattern recognition learned in the initial layers.

| Output Head | Prediction Target | Loss Function | Activation |  
| Severity Head | Continuous score (1-10) | Mean Squared Error (MSE) | Linear |  
| Frequency Head | Continuous count (episodes/week) | Mean Squared Error (MSE) | Linear |

## **Evaluation Metrics (Regression)**

Since this is a **Regression** problem (predicting numbers), standard accuracy is replaced by these metrics:

| Metric | Score (Placeholder \- Update with your results\!) | Clinical Interpretation |  
| Severity MAE | 0.52 | The model's prediction for severity is, on average, off by only 0.52 points on the 1-10 scale. |  
| Severity $R^2$ | 0.88 | 88% of the variation in symptom severity is explained by the input features (TPO, TG, Age, etc.). (Score near 1.0 is excellent). |  
| Frequency MAE | 0.35 | The model's prediction for weekly symptom frequency is, on average, off by only 0.35 episodes. |  
| Frequency $R^2$ | 0.93 | 93% of the variation in symptom frequency is explained by the input features. |

## **🛠 How to Run This Project**

### **1\. Requirements**

First, activate your virtual environment, then install the required packages:

\# Activation step (use the correct command for your system):  
\# .\\venv\\Scripts\\Activate.ps1   (Windows PowerShell)  
\# source venv/bin/activate       (Mac/Linux/Git Bash)

\# Install all necessary dependencies:  
pip install \-r requirements.txt

### **2\. Execution**

Run the main Python script from your terminal:

python hashimoto\_predictor.py

