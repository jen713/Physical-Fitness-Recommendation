# ML-Powered Fitness Interface

This project integrates machine learning models with a Next.js fitness interface to provide personalized fitness recommendations using multiple trained ML models.

## Features

- 🤖 **4 ML Models**: Naive Bayes, Neural Network, SVM, and Extra Trees
- 🎯 **Personalized Recommendations**: Fitness Type, Exercises, Equipment, Diet, and overall recommendations
- 🔄 **Model Comparison**: Compare predictions from different ML models
- 📊 **Interactive UI**: Modern React interface with model selection buttons
- 🚀 **API Integration**: Flask API server serving trained ML models

## Project Structure

```
interface/
├── ML_models_vimi.py          # Train and save ML models
├── ml_api_server.py           # Flask API server for ML predictions
├── unique_gym_recommendation.csv  # Training dataset
├── app/
│   ├── api/fitness-assessment/route.ts  # Next.js API route
│   └── page.tsx               # Main fitness tracker interface
├── components/
│   ├── ml-predictions.tsx     # ML predictions display component
│   └── results-step.tsx       # Results step with ML integration
└── models/                    # Saved trained models (auto-generated)
```

## Setup Instructions

### Option 1: Quick Setup (Windows)
1. Run the setup script:
   ```bash
   setup.bat
   ```

### Option 2: Manual Setup

#### Step 1: Install Python Dependencies
```bash
pip install -r requirements.txt
```

#### Step 2: Train and Save ML Models
```bash
python ML_models_vimi.py
```
This will:
- Train 4 different ML models on the gym recommendation dataset
- Save trained models and preprocessing objects to the `models/` folder
- Display model accuracies

#### Step 3: Start ML API Server
```bash
python ml_api_server.py
```
The API server will start on `http://localhost:5000`

#### Step 4: Start Next.js Frontend
```bash
npm install
npm run dev
```
The frontend will start on `http://localhost:3000`

## How It Works

### 1. Data Flow
1. User fills out the fitness assessment form in the Next.js interface
2. Form data is sent to the Next.js API route (`/api/fitness-assessment`)
3. API route calls the Python ML API server (`http://localhost:5000/predict`)
4. ML API preprocesses the data and gets predictions from all 4 trained models
5. Predictions are returned to the frontend and displayed with interactive buttons

### 2. ML Models
- **Naive Bayes**: Probabilistic classifier based on Bayes' theorem
- **Neural Network**: Multi-layer perceptron with adaptive learning
- **SVM**: Support Vector Machine with optimal decision boundaries
- **Extra Trees**: Ensemble method with randomized decision trees

### 3. Features Used for Prediction
- Demographics: Sex, Age, Height, Weight
- Health: BMI, Body Fat %, Hypertension, Diabetes
- Fitness: Level, Fitness Goal
- Engineered Features: BMI categories, health risk scores, interaction features

### 4. Model Outputs
Each model predicts:
- **Fitness Type**: Type of fitness program
- **Exercises**: Recommended exercises
- **Equipment**: Required equipment
- **Diet**: Dietary recommendations
- **Recommendation**: Overall fitness advice

## API Endpoints

### ML API Server (Port 5000)
- `GET /health` - Health check
- `POST /predict` - Get predictions from all models
- `GET /models` - List available models

### Next.js API (Port 3000)
- `POST /api/fitness-assessment` - Submit fitness assessment

## Usage

1. Open `http://localhost:3000` in your browser
2. Fill out the 5-step fitness assessment form:
   - Personal Information
   - Health Information 
   - Fitness Profile
   - Diet Preferences
   - Results
3. Click "Get Recommendations" to generate predictions
4. View both traditional recommendations and ML model predictions
5. Click on different model buttons to compare predictions

## ML Model Integration Details

### Data Preprocessing
- Categorical variables are encoded using LabelEncoder
- Numerical features are standardized using StandardScaler
- Feature engineering includes BMI categories, health risk scores, and interaction terms

### Model Training
- Models are trained on the `unique_gym_recommendation.csv` dataset
- Multi-output classification for predicting multiple fitness aspects
- 80/20 train-test split with consistent random state

### Error Handling
- Graceful fallback to traditional recommendations if ML API is unavailable
- Error handling for unseen categorical values
- Model-specific error reporting in the UI

## Troubleshooting

### Common Issues

1. **ML API not connecting**: Ensure `ml_api_server.py` is running on port 5000
2. **Models not found**: Run `python ML_models_vimi.py` to train and save models
3. **Port conflicts**: Change ports in the respective configuration files
4. **Missing dependencies**: Run `pip install -r requirements.txt`

### Verify Setup
1. Check ML API health: `http://localhost:5000/health`
2. Check available models: `http://localhost:5000/models`
3. Test prediction: Use Postman or curl to test the `/predict` endpoint

## Development

### Adding New Models
1. Add model to `models` dictionary in `ML_models_vimi.py`
2. Update model loading in `ml_api_server.py`
3. Add model info to `modelInfo` in `ml-predictions.tsx`

### Customizing Features
1. Modify feature engineering in `ML_models_vimi.py`
2. Update preprocessing in `ml_api_server.py`
3. Ensure consistent feature order and scaling

## Technical Stack

- **Backend**: Python, Flask, scikit-learn, pandas, numpy
- **Frontend**: Next.js, React, TypeScript, Tailwind CSS
- **ML**: Naive Bayes, Neural Networks, SVM, Extra Trees
- **Data**: CSV dataset with fitness recommendations

## Performance Notes

- Models are loaded once when the API server starts
- Preprocessing objects are cached for consistent predictions
- API responses include predictions from all models simultaneously
- Frontend gracefully handles ML API unavailability

---

**Note**: This system provides fitness recommendations for educational purposes. Always consult healthcare professionals before starting any fitness program.
