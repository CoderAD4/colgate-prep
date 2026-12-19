FROM python:3.12-slim

WORKDIR /app

# Install dependencies first: this layer is cached and only rebuilt when requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then copy the code (changes often, so it goes last).
COPY elasticity_job.py .

# Data is NOT baked into the image: it is mounted at run time (-v) at /data, results go to /output.
ENTRYPOINT ["python", "elasticity_job.py"]
