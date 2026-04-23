@echo off
echo 🚀 Starting Music Genre Classifier...
start cmd /k "cd backend && call venv\Scripts\activate && python app.py"
timeout /t 5 >nul
start cmd /k "cd frontend && npm start"
