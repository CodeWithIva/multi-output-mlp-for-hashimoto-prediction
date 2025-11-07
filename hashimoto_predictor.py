# This script uses a Sequential Multi-Layer Perceptron (MLP) to predict both the severity (1-10) 
# and frequency (episodes/week) of Hashimoto's symptoms based on synthetic patient data.

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, concatenate
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

# --- CONFIGURATION ---
N_SAMPLES = 1000  # Number of synthetic patient records to generate
EPOCHS = 50       # Training epochs

# --- STEP 1: GENERATE SYNTHETIC DATA ---
# Generating realistic-looking data where higher TPO/TG levels generally correlate with higher severity/frequency.

np.random.seed(42)

# Input Features
age = np.random.randint(25, 75, N_SAMPLES)
tpo_level = np.random.uniform(100, 1500, N_SAMPLES) # TPO (Thyroid Peroxidase Ab)
tg_level = np.random.uniform(50, 800, N_SAMPLES)   # TG (Thyroglobulin Ab)
tsh = np.random.uniform(0.5, 10.0, N_SAMPLES)      # Thyroid Hormone (TSH)
duration = np.random.uniform(1, 20, N_SAMPLES)     # Duration of Disease (years)
sex = np.random.choice(['M', 'F'], N_SAMPLES, p=[0.2, 0.8])
medication = np.random.choice(['Yes', 'No'], N_SAMPLES, p=[0.6, 0.4])

# Target Outputs (Severity and Frequency)
# Severity (1-10) is heavily influenced by TPO/TG levels and duration.
severity_raw = (tpo_level * 0.003) + (tg_level * 0.005) + (duration * 0.1) + np.random.randn(N_SAMPLES) * 1.5
severity = np.clip(severity_raw, 1, 10).round().astype(int)

# Frequency (Episodes/Week) is also influenced by antibody levels and medication status.
frequency_raw = (tpo_level * 0.001) + (tg_level * 0.002) + np.where(medication == 'No', 2, 0) + np.random.randn(N_SAMPLES) * 1
frequency = np.clip(frequency_raw, 0, 7).round().astype(int)

# Combine into a single data array
X_data = np.column_stack([age, tpo_level, tg_level, tsh, duration, sex, medication])
y_data = np.column_stack([severity, frequency])

# --- STEP 2: PREPROCESSING (Scaling and Encoding) ---

# Define which columns are numerical and which are categorical
numerical_features = [0, 1, 2, 3, 4]  # Age, TPO, TG, TSH, Duration
categorical_features = [5, 6]        # Sex, Medication

# Create the Column Transformer
# StandardScaler scales numerical data (important for neural nets)
# OneHotEncoder converts categorical data (M/F, Yes/No) into 0s and 1s
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Apply preprocessing and split the data
X_processed = preprocessor.fit_transform(X_data)
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y_data, test_size=0.2, random_state=42
)

# Separate the two outputs for easier handling in the multi-output model
y_train_severity = y_train[:, 0]
y_train_frequency = y_train[:, 1]
y_test_severity = y_test[:, 0]
y_test_frequency = y_test[:, 1]

# --- STEP 3: BUILD MULTI-OUTPUT REGRESSION MODEL (MLP) ---

# Get the number of features after preprocessing (5 numerical + 4 categorical columns from One-Hot Encoding)
input_dim = X_train.shape[1]

# 1. Define the Input Layer
input_tensor = Input(shape=(input_dim,))

# 2. Shared Hidden Layers (The main body of the neural network)
shared_dense_1 = Dense(64, activation='relu', name='Shared_Layer_1')(input_tensor)
shared_dense_2 = Dense(32, activation='relu', name='Shared_Layer_2')(shared_dense_1)

# 3. Output Heads (Splitting the network for specific predictions)

# Head A: Severity Prediction (Regression, continuous value 1-10)
severity_head = Dense(16, activation='relu', name='Severity_Head')(shared_dense_2)
# Output layer uses linear activation for regression (no bounds)
severity_output = Dense(1, activation='linear', name='Severity_Output')(severity_head)

# Head B: Frequency Prediction (Regression, count value 0-7)
frequency_head = Dense(16, activation='relu', name='Frequency_Head')(shared_dense_2)
# Output layer uses linear activation for regression
frequency_output = Dense(1, activation='linear', name='Frequency_Output')(frequency_head)

# 4. Create the complete Model
model = Model(inputs=input_tensor, outputs=[severity_output, frequency_output], name='Hashimoto_Predictor')

# --- STEP 4: COMPILE AND TRAIN ---

# Since both outputs are numerical predictions (regression), we use Mean Squared Error (MSE) loss
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss={
        'Severity_Output': 'mse', 
        'Frequency_Output': 'mse'
    },
    metrics={
        'Severity_Output': ['mae'],  # Mean Absolute Error (MAE) for interpretability
        'Frequency_Output': ['mae']
    }
)

print("--- Model Architecture Summary ---")
model.summary()
print("----------------------------------")

# Train the model
history = model.fit(
    X_train, 
    {'Severity_Output': y_train_severity, 'Frequency_Output': y_train_frequency},
    epochs=EPOCHS,
    batch_size=32,
    validation_split=0.1, # Use 10% of training data for internal validation
    verbose=0
)

# --- STEP 5: EVALUATE MODEL PERFORMANCE ---

# Evaluate on the test set
loss, severity_loss, frequency_loss, severity_mae, frequency_mae = model.evaluate(
    X_test, 
    {'Severity_Output': y_test_severity, 'Frequency_Output': y_test_frequency}, 
    verbose=0
)

# Generate predictions for R-squared score
y_pred_severity, y_pred_frequency = model.predict(X_test, verbose=0)

# Calculate R2 (Coefficient of Determination) for goodness of fit
r2_severity = r2_score(y_test_severity, y_pred_severity)
r2_frequency = r2_score(y_test_frequency, y_pred_frequency)

print("\n--- Final Evaluation Results (Test Set) ---")
print(f"Total Combined Loss: {loss:.4f}")
print("------------------------------------------")
print(f"Severity Prediction (1-10):")
print(f"  > Loss (MSE): {severity_loss:.4f}")
print(f"  > MAE (Avg Error): {severity_mae:.2f} (This means the model is off by {severity_mae:.2f} on a 1-10 scale)")
print(f"  > R-squared (R2): {r2_severity:.2f} (Score near 1.0 is a good fit)")
print("------------------------------------------")
print(f"Frequency Prediction (Episodes/Week):")
print(f"  > Loss (MSE): {frequency_loss:.4f}")
print(f"  > MAE (Avg Error): {frequency_mae:.2f} (This means the model is off by {frequency_mae:.2f} episodes per week)")
print(f"  > R-squared (R2): {r2_frequency:.2f} (Score near 1.0 is a good fit)")
print("------------------------------------------")

# --- STEP 6: VISUALIZATION (Plotting Loss History) ---

plt.figure(figsize=(12, 5))

# Plot Severity Loss
plt.subplot(1, 2, 1)
plt.plot(history.history['Severity_Output_loss'], label='Severity Training Loss')
plt.plot(history.history['val_Severity_Output_loss'], label='Severity Validation Loss')
plt.title('Severity Prediction: Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.grid(True)

# Plot Frequency Loss
plt.subplot(1, 2, 2)
plt.plot(history.history['Frequency_Output_loss'], label='Frequency Training Loss')
plt.plot(history.history['val_Frequency_Output_loss'], label='Frequency Validation Loss')
plt.title('Frequency Prediction: Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('hashimoto_training_curves.png')
print("--- Training Visualization Saved: hashimoto_training_curves.png ---")
print("\nProject 4 Complete: Multi-Output Regression Model Trained and Evaluated.")