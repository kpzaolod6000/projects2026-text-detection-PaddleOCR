FROM paddlepaddle/paddle:3.3.0-gpu-cuda12.6-cudnn9.5

WORKDIR /app

# System libs required by opencv
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install PaddleOCR and dependencies
RUN pip install --no-cache-dir \
    paddleocr \
    paddlenlp \
    opencv-python-headless \
    Pillow

# Copy project files into container
COPY . .

CMD ["sleep", "infinity"]
