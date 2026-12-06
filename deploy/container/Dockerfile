# Customer Churn with explainable AI (Streamlit) container image (Render, Google Cloud Run or Hugging Face Spaces).
# Build context is the repo root, staged by E:\Career\deploy\deploy_hf.py.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt streamlit

COPY --chown=user . .
RUN chown -R user /app

ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
USER user
EXPOSE 7860
# XSRF protection is off because Spaces embed the app in an iframe, where Streamlit uploads otherwise fail with 403.
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--server.enableXsrfProtection=false", "--browser.gatherUsageStats=false"]
