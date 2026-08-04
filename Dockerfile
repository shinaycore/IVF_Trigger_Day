FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
COPY requirements-mlops.txt .

RUN pip install --no-cache-dir -r requirements.txt -r requirements-mlops.txt

COPY app ./app
COPY models ./models
COPY src ./src

EXPOSE 5000

CMD ["python", "app/app.py"]
