FROM python:3.11-slim

# Tesseract for the OCR path; the two lib* packages are what PyMuPDF and
# Pillow link against.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Scratch space for an upload between arriving and being extracted. It is
# not storage: on Cloud Run and Render the filesystem is ephemeral and not
# shared between instances, so nothing may be read back in a later request.
RUN mkdir -p /app/uploads

# Cloud Run and Render inject the port to listen on and ignore EXPOSE.
# Hard-coding 8000 meant the container listened on a port nothing routed
# to, and the deploy failed its health check with no useful message.
ENV PORT=8000
EXPOSE 8000

# Fail fast if the image is run without the settings it needs, rather than
# booting and 500ing on the first request.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",8000)}/health').read()" || exit 1

# `python init_db.py` used to run here on every container start. That is
# wrong on a platform that starts many containers: create_all races itself
# across instances, and it silently hides the fact that schema changes are
# a deploy step rather than a boot step. Run the migrations in
# backend/scripts/ as part of deploying instead.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
