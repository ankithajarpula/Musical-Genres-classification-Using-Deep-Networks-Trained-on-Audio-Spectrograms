@echo off
echo Setting up backend environment...
python -m venv venv
call venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
echo ✅ Backend setup complete.
pause
