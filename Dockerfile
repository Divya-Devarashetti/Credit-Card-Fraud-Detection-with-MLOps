<<<<<<< HEAD

FROM python:3.12-slim

# Working directory inside Docker
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install libraries
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY src/ src/
COPY api/ api/
COPY artifacts/ artifacts/

# Create data directory
RUN mkdir -p data

# Expose FastAPI port
EXPOSE 8000

# Start application
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
=======

FROM python:3.12-slim

# Working directory inside Docker
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install libraries
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY src/ src/
COPY api/ api/
COPY artifacts/ artifacts/

# Create data directory
RUN mkdir -p data

# Expose FastAPI port
EXPOSE 8000

# Start application
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
>>>>>>> 96ef494f2432c26bf134ab2ca70762d83982a1d4
