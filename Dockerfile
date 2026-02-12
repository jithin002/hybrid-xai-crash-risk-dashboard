FROM python:3.11-slim

WORKDIR /app

# copy project files
COPY . /app

# Avoid cache issues
RUN python -m pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8501

CMD ["streamlit", "run", "Hybrid_XAI_Crash_Risk_Dashboard3.py", "--server.port", "8501", "--server.address", "0.0.0.0"]
