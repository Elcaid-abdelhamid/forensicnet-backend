FROM python:3.11-slim

WORKDIR /app

# Dépendances système minimales
RUN apt-get update && apt-get install -y --no-install-recommends \\
    libglib2.0-0 libsm6 libxrender1 libxext6 \\
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Dossier pour le modèle
RUN mkdir -p model

EXPOSE 5000

CMD gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 120 app:app
