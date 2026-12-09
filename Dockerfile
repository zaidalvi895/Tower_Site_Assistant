# Alternative deployment (Hugging Face Spaces "Docker", Render, Railway, Cloud Run ...)
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=7860
EXPOSE 7860
# Provide GOOGLE_API_KEY as a platform secret / environment variable at runtime.
CMD streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0
