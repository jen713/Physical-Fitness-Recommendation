@echo off
echo Setting up ML-powered Fitness Interface...

echo.
echo Step 1: Installing Python dependencies...
pip install -r requirements.txt

echo.
echo Step 2: Training ML models and saving them...
python ML_models_vimi.py

echo.
echo Step 3: Starting ML API server...
echo Please open a new command prompt and run: python ml_api_server.py
echo.

echo Step 4: Starting Next.js frontend...
echo Please open another command prompt and run: npm run dev
echo.

echo Setup complete! 
echo.
echo To run the full system:
echo 1. Start ML API server: python ml_api_server.py
echo 2. Start Next.js frontend: npm run dev
echo 3. Open http://localhost:3000 in your browser
echo.
pause
