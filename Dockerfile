# Use multi-stage build to reduce size
FROM python:3.10-slim as builder

# Install build dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install packages
COPY requirements.txt .
RUN pip install --no-cache-dir --user --upgrade pip && \
    pip install --no-cache-dir --user torch==2.4.1 --extra-index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir --user boto3 numpy sagemaker

# Final stage - minimal runtime
FROM python:3.10-slim

# Copy only the installed packages from builder
COPY --from=builder /root/.local /root/.local

# Make sure scripts in .local are usable
ENV PATH=/root/.local/bin:$PATH

# Set environment variables for better compatibility
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /opt/program

# Copy training script to the expected location for SageMaker
COPY train.py .

# Make the script executable (SageMaker requirement)
RUN chmod +x train.py

# Default command for SageMaker training
ENTRYPOINT ["python", "train.py"]
