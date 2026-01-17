import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import randint
import pickle
import os

df = pd.read_csv('unique_gym_recommendation.csv')

# Encode categorical input columns
label_encoders = {}
categorical_cols = ['Sex', 'Hypertension', 'Diabetes', 'Level', 'Fitness Goal']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    
# Optimized Feature Engineering
# 1. Simple interaction features (most important)
df['BMI_Age_Interaction'] = df['BMI'] * df['Age']
df['Height_Weight_Ratio'] = df['Height'] / df['Weight']
df['Weight_Age_Ratio'] = df['Weight'] / df['Age']

# 2. BMI categories (clinical ranges)
df['BMI_Category'] = pd.cut(df['BMI'], bins=[0, 18.5, 25, 30, 100], labels=[0, 1, 2, 3])

# 3. Age groups
# df['Age_Group'] = pd.cut(df['Age'], bins=[0, 25, 35, 45, 100], labels=[0, 1, 2, 3])

# 4. Health risk combination
df['Health_Risk'] = ((df['Hypertension'] == 1) | (df['Diabetes'] == 1)).astype(int)

# 5. Body composition score
df['Body_Score'] = (df['BMI'] * 0.6) + (df['average_fat_percentage'] * 0.4)


# Encode output target columns
targets = ['Fitness Type', 'Exercises', 'Equipment', 'Diet', 'Recommendation']
target_encoders = {}

for target in targets:
    le = LabelEncoder()
    df[target] = le.fit_transform(df[target])
    target_encoders[target] = le
    
    
# Define features (including new engineered features)
features = ['Height', 'Weight', 'Age', 'Hypertension', 'Diabetes', 'BMI',
            'average_fat_percentage', 'Level', 'Fitness Goal', 'BMI_Category', 'Height_Weight_Ratio', 'Weight_Age_Ratio',
            'Health_Risk', 'BMI_Age_Interaction', 'Body_Score']
X = df[features].copy()

# Handle missing values from feature engineering
# For numerical columns, use mean; for categorical columns, use mode
for col in X.columns:
    if X[col].dtype in ['object', 'category']:
        X[col] = X[col].fillna(X[col].mode()[0] if not X[col].mode().empty else 0)
    else:
        X[col] = X[col].fillna(X[col].mean())

# Scale features for better performance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X = df[features]
y = df[targets]

# Define models
models = {
    'Naive Bayes': MultiOutputClassifier(GaussianNB()),
    'Neural Network': MultiOutputClassifier(MLPClassifier(max_iter=1000, random_state=42)),
    'SVM': MultiOutputClassifier(SVC(random_state=42)),
    'Extra Trees': MultiOutputClassifier(ExtraTreesClassifier(random_state=42)),
    'XGBoost': MultiOutputClassifier(XGBClassifier(eval_metric='mlogloss', random_state=42)),
    'Random Forest': MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=42))
    }

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

# Store trained models
trained_models = {}
model_accuracies = {}

for model_name, model in models.items():
    print(f"\n--- {model_name} ---")

    # Train model
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Store the trained model
    trained_models[model_name] = model

    # Evaluation
    accuracy = model.score(X_test, y_test)
    model_accuracies[model_name.lower().replace(' ', '_')] = accuracy
    print("Accuracy:", accuracy)

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

# Save trained models
for name, model in trained_models.items():
    # Convert model name to filename-safe format
    filename = name.lower().replace(' ', '_')
    with open(f'models/{filename}_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved {name} model to models/{filename}_model.pkl")

# Save label encoders for input features
with open('models/label_encoders.pkl', 'wb') as f:
    pickle.dump(label_encoders, f)
print("Saved label encoders")

# Save target encoders
with open('models/target_encoders.pkl', 'wb') as f:
    pickle.dump(target_encoders, f)
print("Saved target encoders")

# Save model accuracies
with open('models/model_accuracies.pkl', 'wb') as f:
    pickle.dump(model_accuracies, f)
print("Saved model accuracies")

# Save scaler
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Saved scaler")

# Save feature names and target names for reference
with open('models/feature_names.pkl', 'wb') as f:
    pickle.dump(features, f)
print("Saved feature names")

with open('models/target_names.pkl', 'wb') as f:
    pickle.dump(targets, f)
print("Saved target names")

print("\nAll models and preprocessing objects saved successfully!")