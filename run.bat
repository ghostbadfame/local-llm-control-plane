@echo off
echo =======================================================
echo Starting AI Agent Setup using Docker...
echo =======================================================

:: Check if .env exists, if not copy from .env.example
if not exist ".env" (
    echo Creating .env file from .env.example...
    copy .env.example .env
)

:: Run docker-compose
echo Building and starting containers...
docker-compose up --build -d

echo.
echo =======================================================
echo Services are starting in the background.
echo API will be available at: http://localhost:8000
echo ChromaDB will be available at: http://localhost:8001
echo Make sure your local Ollama is running on port 11434!
echo =======================================================
pause
