# AutoPilotX Docker Image with ROCm support
FROM rocm/pytorch:rocm6.1_ubuntu22.04_py3.10_pytorch_2.1

# Set environment
ENV PYTHONUNBUFFERED=1
ENV AUTOPILOTX_HOME=/app
ENV ROCM_HOME=/opt/rocm

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Install package
RUN pip install -e .

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/v1/health || exit 1

# Expose ports
EXPOSE 8000 9090

# Default command
CMD ["autopilotx", "serve", "--model", "/models/default"]
