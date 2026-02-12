FROM python:3.11-slim

WORKDIR /mlflow

RUN python -m pip install --upgrade pip
RUN pip install --no-cache-dir mlflow

# create directories used as volumes
RUN mkdir -p /mlflow/artifacts /mlflow/db

EXPOSE 5000

CMD ["mlflow", "server", "--backend-store-uri", "sqlite:///mlflow/db/mlflow.db", "--default-artifact-root", "/mlflow/artifacts", "--host", "0.0.0.0", "--port", "5000"]
