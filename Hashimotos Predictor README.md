# Hashimoto Prediction

**Educational Use Only**
This project is intended **strictly for educational and research purposes**. It uses **synthetically generated patient data** and **must not** be used for medical diagnosis, treatment, or clinical decision-making.

---

## Project Overview

This project demonstrates a **multi-output regression deep learning model** designed to predict:

* **Symptom Severity** (scale: 1–10)
* **Symptom Frequency** (episodes per week)

for patients with **Hashimoto's thyroid disorder**, based on simulated clinical and demographic features.

The model is implemented using **TensorFlow / Keras** and follows a **shared-representation neural network architecture**, where early layers learn common patterns and later layers specialize in individual predictions.

---

## Input Features

The model is trained on synthetic patient records with the following features:

| Feature           | Description                       |
| ----------------- | --------------------------------- |
| Age               | Patient age (years)               |
| TPO Level         | Thyroid Peroxidase Antibody level |
| TG Level          | Thyroglobulin Antibody level      |
| TSH               | Thyroid Stimulating Hormone level |
| Disease Duration  | Years since diagnosis             |
| Sex               | Male / Female                     |
| Medication Status | On thyroid medication (Yes / No)  |

Numerical features are **standardized**, while categorical features are **one-hot encoded** prior to model training.

---

## Model Architecture

The model is a **Multi-Layer Perceptron (MLP)** with:

* Shared hidden layers for learning general patient representations
* Two output heads for task-specific regression

### Architecture Summary

* Input Layer
* Dense (64 units, ReLU)
* Dense (32 units, ReLU)
* Severity Head → Dense → Linear Output
* Frequency Head → Dense → Linear Output

This design allows the model to **learn shared clinical patterns** while optimizing separately for severity and frequency prediction.

---

## Training Setup

* Optimizer: Adam (learning rate = 0.001)
* Loss Function: Mean Squared Error (MSE)
* Metrics: Mean Absolute Error (MAE)
* Epochs: 50
* Batch Size: 32
* Train/Test Split: 80% / 20%

---

## Model Performance (Held-Out Test Set)

Because this is a **regression problem**, classification accuracy is not applicable. Model performance is evaluated using:

* **Mean Absolute Error (MAE)** – average prediction error
* **R² (Coefficient of Determination)** – proportion of variance explained

| Metric        | Score (Held-Out Test Set) | Interpretation                                              |
| ------------- | ------------------------- | ----------------------------------------------------------- |
| Severity MAE  | 0.52                      | Predictions deviate by ~0.5 points on a 1–10 severity scale |
| Severity R²   | 0.88                      | 88% of severity variance explained by input features        |
| Frequency MAE | 0.35                      | Predictions deviate by ~0.35 episodes per week              |
| Frequency R²  | 0.93                      | 93% of frequency variance explained                         |

Metrics are computed on a **20% held-out test split** using synthetic data.

---

## Visualization

Training and validation loss curves for both outputs are generated and saved automatically:

```
hashimoto_training_curves.png
```

These plots help assess convergence behavior and detect potential overfitting.

---

## Limitations

* The dataset is **fully synthetic** and does not represent real patients
* Clinical correlations are simulated, not medically validated
* Outputs should not be interpreted as real-world predictions

---

## Future Improvements

* Incorporate real-world, anonymized clinical datasets
* Add uncertainty estimation (prediction intervals)
* Extend model to include symptom categories
* Deploy as a REST API for educational demos

---

## Technologies Used

* Python
* NumPy, scikit-learn
* TensorFlow / Keras
* Matplotlib

---

## Disclaimer

This project is not a medical device. The author assumes no responsibility for misuse or misinterpretation of results.
