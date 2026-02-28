# Use the official Python slim image as base
FROM python:3.12-slim

# Set the working directory inside the container
WORKDIR /app

# Copy requirements first (Docker caches this layer — faster rebuilds)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the source code into the container
COPY src/ ./src/
COPY data/ ./data/

# Expose the Streamlit port
EXPOSE 8501

# Default command (overridden by docker-compose)
CMD ["streamlit", "run", "src/04_dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]