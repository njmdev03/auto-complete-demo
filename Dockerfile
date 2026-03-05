# --- Frontend Build Stage ---
FROM node:20-alpine AS build-stage
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# --- Backend / Final Stage ---
FROM python:3.11-slim AS final-stage

# Argument for specifying PyTorch index URL (CPU vs CUDA)
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY backend/requirements.txt ./
# Use --extra-index-url so we can still find fastapi, uvicorn, etc on PyPI
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url ${PYTORCH_INDEX_URL}

# Copy backend code
COPY backend/ ./

# Copy frontend build to a folder named 'static'
# The backend is configured to serve this folder if it exists
COPY --from=build-stage /app/frontend/dist ./static

# Ensure the models directory exists (it will be overriden by the volume)
RUN mkdir -p models

# Expose the FastAPI port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
