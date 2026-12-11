FROM python:3.11-slim

WORKDIR /app
COPY . /app

ENV PYTHONPATH=/app/src
EXPOSE 8080

CMD ["python3", "-m", "scfe_oil_yield.cli", "serve", "--host", "0.0.0.0", "--port", "8080"]
