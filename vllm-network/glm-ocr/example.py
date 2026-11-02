# example.py
# Uses the OpenAI-compatible vLLM API directly to send images/PDFs
# to the local vllm-server and saves OCR results as Markdown files.

import os
import json
import time
import base64
from pathlib import Path

from openai import OpenAI

# ─── Configuration ───────────────────────────────────────────────────────────

VLLM_HOST = os.getenv("VLLM_HOST", "vllm-server")
VLLM_PORT = os.getenv("VLLM_PORT", "8080")
MODEL_NAME = os.getenv("MODEL_NAME", "glm-ocr")

IMAGES_DIR = "images"
OUTPUT_DIR = "output"

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp")

# ─── Setup ───────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

client = OpenAI(
    base_url=f"http://{VLLM_HOST}:{VLLM_PORT}/v1",
    api_key="not-needed",  # vLLM doesn't require an API key by default
)

# ─── Discover input files ────────────────────────────────────────────────────

image_files = [
    f for f in os.listdir(IMAGES_DIR)
    if f.lower().endswith(SUPPORTED_EXTENSIONS)
]

if not image_files:
    print("No images found in the 'images/' folder.")
    print(f"Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}")
    print("Copy an image there and run again.")
    exit(0)

print(f"\n{'='*60}")
print(f"  GLM-OCR via vLLM — RTX 3060")
print(f"{'='*60}")
print(f"  Found {len(image_files)} file(s): {image_files}")
print(f"  Server : {VLLM_HOST}:{VLLM_PORT}")
print(f"  Model  : {MODEL_NAME}")
print(f"  Output : {OUTPUT_DIR}/")
print(f"{'='*60}\n")

# ─── Helper: encode image to base64 data URL ─────────────────────────────────

def encode_image(image_path: str) -> str:
    ext = Path(image_path).suffix.lower().lstrip(".")
    mime = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "bmp": "image/bmp",
        "tiff": "image/tiff",
        "webp": "image/webp",
    }.get(ext, "image/jpeg")
    with open(image_path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{data}"

# ─── Main OCR loop ───────────────────────────────────────────────────────────

for index, filename in enumerate(image_files, start=1):
    input_path = os.path.join(IMAGES_DIR, filename)

    print(f"[{index}/{len(image_files)}] Processing: {filename}")

    start_time = time.time()

    try:
        image_data_url = encode_image(input_path)

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": image_data_url},
                        },
                        {
                            "type": "text",
                            "text": "Please perform OCR on this image and return the result in Markdown format.",
                        },
                    ],
                }
            ],
            temperature=0,
            max_tokens=1024,
        )

        elapsed = time.time() - start_time
        print(f"   Done in {elapsed:.2f}s")

        markdown_output = response.choices[0].message.content or ""

        # ── Save Markdown result ─────────────────────────────────────────────
        output_path = os.path.join(OUTPUT_DIR, filename + ".md")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(f"# OCR Result: {filename}\n\n")
            f.write(markdown_output)
        print(f"   Saved to: {output_path}")

        # ── Print preview ────────────────────────────────────────────────────
        preview = markdown_output[:400].strip()
        print(f"   Preview:\n")
        for line in preview.split("\n")[:8]:
            print(f"      {line}")
        print()

        # ── Save usage info ──────────────────────────────────────────────────
        if response.usage:
            usage_info = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
                "elapsed_seconds": round(elapsed, 2),
            }
            json_path = os.path.join(OUTPUT_DIR, filename + ".usage.json")
            with open(json_path, "w", encoding="utf-8") as jf:
                json.dump(usage_info, jf, indent=2)
            print(f"   Usage saved to: {json_path}")

    except ConnectionError as e:
        print(f"   Connection error: {e}")
        print(f"      Is vllm-server running? Check: docker compose logs vllm-server")

    except FileNotFoundError as e:
        print(f"   File not found: {e}")

    except Exception as e:
        print(f"   Error processing '{filename}': {type(e).__name__}: {e}")

    print()

# ─── Summary ─────────────────────────────────────────────────────────────────

print(f"{'='*60}")
print(f"  All done! Results saved in: ./{OUTPUT_DIR}/")
print(f"  Files processed: {len(image_files)}")
print(f"{'='*60}\n")
