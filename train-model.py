import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

print("--- Part 1: Training Clinical Data Models (Risk, Duration & Cost) ---")

# Generate synthetic clinical dataset closely reflecting real-world scenarios (1000 records)
np.random.seed(42)
n_samples = 1000

tumor_types = ['notumor', 'meningioma', 'pituitary', 'glioma']
data = []

for _ in range(n_samples):
    t_type = np.random.choice(tumor_types)
    age = np.random.randint(15, 75)
    headache = np.random.randint(1, 11)    # Pain severity scale from 1 to 10
    vision_loss = np.random.choice([0, 1]) # 0 = No, 1 = Yes
    seizures = np.random.choice([0, 1])    # 0 = No, 1 = Yes

    if t_type == 'notumor':
        risk = 'Safe (No Risk)'
        duration_months = 0
        govt_cost = 5000     # Routine checkup and MRI scan cost
        pvt_cost = 25000
    elif t_type == 'pituitary':
        risk = 'Moderate Risk' if age < 55 else 'High Risk'
        duration_months = np.random.randint(2, 5)
        govt_cost = np.random.randint(60000, 120000)
        pvt_cost = np.random.randint(400000, 800000)
    elif t_type == 'meningioma':
        risk = 'Low to Moderate Risk' if (seizures == 0 and age < 50) else 'High Risk'
        duration_months = np.random.randint(2, 6)
        govt_cost = np.random.randint(80000, 180000)
        pvt_cost = np.random.randint(500000, 1100000)
    else:  # glioma
        risk = 'Critical / Very High Risk'
        duration_months = np.random.randint(8, 18)
        govt_cost = np.random.randint(150000, 350000)
        pvt_cost = np.random.randint(1200000, 2800000)

    data.append([t_type, age, headache, vision_loss, seizures, risk, duration_months, govt_cost, pvt_cost])

df = pd.DataFrame(data, columns=[
    'tumor_type', 'age', 'headache', 'vision_loss', 'seizures',
    'risk_level', 'duration_months', 'govt_cost_pkr', 'pvt_cost_pkr'
])

# Encode categorical text columns into numeric labels
le_tumor = LabelEncoder()
df['tumor_encoded'] = le_tumor.fit_transform(df['tumor_type'])

le_risk = LabelEncoder()
df['risk_encoded'] = le_risk.fit_transform(df['risk_level'])

X = df[['tumor_encoded', 'age', 'headache', 'vision_loss', 'seizures']]

# Train Random Forest models for classification and regression tasks
risk_model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, df['risk_encoded'])
duration_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, df['duration_months'])
govt_cost_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, df['govt_cost_pkr'])
pvt_cost_model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, df['pvt_cost_pkr'])

# Save trained clinical models and encoders
os.makedirs('models', exist_ok=True)
joblib.dump({
    'risk_model': risk_model,
    'duration_model': duration_model,
    'govt_cost_model': govt_cost_model,
    'pvt_cost_model': pvt_cost_model,
    'le_tumor': le_tumor,
    'le_risk': le_risk
}, 'models/clinical_models.pkl')

print("Clinical models successfully saved to 'models/clinical_models.pkl'!")

print("\n--- Part 2: Training MRI Image Deep Learning Model ---")

train_dir = 'dataset/Training'
test_dir = 'dataset/Testing'

if not os.path.exists(train_dir):
    print(f"Error: '{train_dir}' folder not found! Please extract the dataset and place it inside the 'dataset' folder first.")
else:
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        zoom_range=0.1,
        horizontal_flip=True
    )
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )

    # Fast and accurate MobileNetV2 Transfer Learning architecture
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(128, activation='relu')(x)
    predictions = Dense(4, activation='softmax')(x)

    model = Model(inputs=base_model.input, outputs=predictions)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Train the model (5 Epochs provide fast and solid results on laptop CPUs)
    model.fit(train_generator, epochs=5, validation_data=test_generator)

    # Save the trained CNN model and class labels
    model.save('models/brain_tumor_mri_model.keras')
    joblib.dump(train_generator.class_indices, 'models/class_indices.pkl')

    print("Success! MRI Deep Learning model saved to 'models/brain_tumor_mri_model.keras'!")