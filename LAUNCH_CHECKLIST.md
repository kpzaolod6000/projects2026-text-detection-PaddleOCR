# PaddleOCR — Launch Checklist

## Prerequisites
- [ ] Docker installed (`docker --version`)
- [ ] Docker Compose installed (`docker compose version`)
- [ ] NVIDIA Container Toolkit installed (`nvidia-ctk --version`)
- [ ] GPU visible to Docker (`docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi`)
- [ ] Sufficient disk space (image ~6 GB with CUDA)

---

## 1. Build the image

```bash
docker compose build
```

Expected: build completes without errors, image tagged `text-detection-fua-paddleocr-paddleocr`.

---

## 2. Start the container

```bash
docker compose up -d
```

Expected: container `paddleocr_app` is running.

---

## 3. Verify the container is up

```bash
docker compose ps
```

Expected: `paddleocr_app` shows **running**.

---

## 4. Enter the container

```bash
docker compose exec paddleocr bash
```

---

## 5. Verify GPU is visible inside the container

```bash
nvidia-smi
python -c "import paddle; print(paddle.device.get_all_custom_device_type()); print(paddle.is_compiled_with_cuda())"
```

Expected: `nvidia-smi` shows the RTX 4050, `paddle.is_compiled_with_cuda()` returns `True`.

---

## 6. Test PaddleOCR with GPU inside the container

```python
from paddleocr import PaddleOCR
ocr = PaddleOCR(use_angle_cls=True, lang='en', use_gpu=True)
result = ocr.ocr('/app/data/input/test.jpg', cls=True)
print(result)
```

Expected: list of detected text boxes with confidence scores, inference runs on GPU.

---

## 7. Stop the container

```bash
docker compose down
```

---

## Notes

| Item | Value |
|------|-------|
| Base image | `paddlepaddle/paddle:3.3.0-gpu-cuda12.6-cudnn9.5` |
| GPU | NVIDIA RTX 4050 Laptop (CUDA 12.6, compute 8.9) |
| PaddleOCR version | latest from PyPI |
| Input folder | `./data/input/` |
| Output folder | `./data/output/` |
| Container name | `paddleocr_app` |
