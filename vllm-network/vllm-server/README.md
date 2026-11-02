# vLLM Shared Server — Architecture

## Folder structure

```
your-workspace/
│
├── vllm-server/              ← START THIS FIRST, leave it running always
│   └── docker-compose.yml
│
├── glm-ocr-local/            ← GLM-OCR project (connects to vllm-server)
│   ├── docker-compose.yml
│   ├── config.yaml
│   ├── example.py
│   ├── images/
│   └── output/
│
└── my-other-project/         ← Any other project (also connects to vllm-server)
    ├── docker-compose.yml
    └── app.py
```

## How the network works

```
┌─────────────────────────────────────────────────┐
│              Docker network: vllm-network        │
│                                                  │
│  ┌─────────────────┐     ┌────────────────────┐  │
│  │  vllm-server    │     │  glm-ocr-client    │  │
│  │  port 8080      │◄────│  (example.py)      │  │
│  │  RTX 3060 GPU   │     └────────────────────┘  │
│  └────────┬────────┘                             │
│           │              ┌────────────────────┐  │
│           └──────────────│  my-other-project  │  │
│                          │  (app.py)          │  │
│                          └────────────────────┘  │
└─────────────────────────────────────────────────┘
         │
         │ also accessible from host at:
         ▼
    http://localhost:8080
```

## Step-by-step usage

### 1. Start the vLLM server (once, stays running)
```bash
cd vllm-server
docker compose up -d
# First run: downloads the model (~2 GB), takes a few minutes.
# Subsequent runs: loads from cache in ~30 seconds.

# Check it's healthy:
docker logs vllm-server -f
curl http://localhost:8080/health
```

### 2. Run the GLM-OCR project
```bash
cp your-image.png glm-ocr-local/images/
cd glm-ocr-local
docker compose up
# Results appear in glm-ocr-local/output/
```

### 3. Run any other project
```bash
cd my-other-project
docker compose up
```

### 4. Add a NEW project in 3 steps
Any new project only needs:
1. Add `networks: vllm-network: external: true` to its `docker-compose.yml`
2. Connect to `http://vllm-server:8080` — it uses the OpenAI-compatible API
3. Done. No GPU config needed in the new project.

## Useful commands

```bash
# Check vllm-server is running
docker ps | grep vllm-server

# See which models are loaded
curl http://localhost:8080/v1/models

# Restart the server (e.g. to load a different model)
cd vllm-server && docker compose restart

# Stop the server completely
cd vllm-server && docker compose down

# Check GPU usage
nvidia-smi
```

## Loading a DIFFERENT model

Edit `vllm-server/docker-compose.yml` and change the `--model` flag:

```yaml
command: >
  --model mistralai/Mistral-7B-Instruct-v0.3   # ← change this
  --served-model-name mistral
  --port 8080
  --dtype float16
  --gpu-memory-utilization 0.85
  --max-model-len 4096
```

Then restart: `docker compose restart`

Note: your RTX 3060 has 6 GB VRAM. Models up to ~4B parameters in float16
fit comfortably. For larger models, use quantization (add `--quantization awq`).