# Visual Automation Inference API

A modular, remote inference API and local browser demo for authorized visual-automation testing. The inference service analyzes images and returns structured detections; it never performs browser actions from API requests. Use only with images and applications you own or are authorized to test. CAPTCHA solving, challenge clicking, and anti-bot circumvention are explicitly out of scope.

## Architecture

```text
Remote client -- image + instruction --> FastAPI
                                          |-- Pillow image validation
                                          |-- optional PaddleOCR
                                          |-- optional Grounding DINO or Qwen-VL
                                          `-- typed detections and image coordinates

Playwright browser --> local /demo page only
```

The base API does not download model weights. OCR and vision packages are optional and loaded lazily once on first use. A model identifier is configured by the server operator; it is never accepted from a client request. If the optional backend is absent or not configured, the endpoint responds with a structured `503` error.

## Prerequisites and installation

Python 3.11 or newer, `pip`, and `venv` are required. The core dependencies are pinned in `requirements.txt`. The commands below use the project directory.

### Windows PowerShell

```powershell
cd C:\Projects\cAPTCHA\visual-automation
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

If Python 3.11 is not installed, substitute an installed compatible version (the project was tested with Python 3.13).

### Linux

```bash
cd /path/to/cAPTCHA/visual-automation
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## Configuration

Edit `.env` (ignored by Git). Important settings:

| Variable | Purpose |
|---|---|
| `APP_HOST`, `APP_PORT` | Bind address and port; default is loopback-only `127.0.0.1:8000`. |
| `API_KEYS` | Comma-separated server secrets. Required for clients connecting from non-loopback addresses. |
| `MAX_REQUEST_BYTES`, `MAX_IMAGE_PIXELS` | Multipart request and decoded image limits. |
| `RATE_LIMIT_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS` | In-memory per-client request limit. |
| `REQUEST_TIMEOUT_SECONDS` | Inference timeout. |
| `OCR_CONFIDENCE_THRESHOLD` | Minimum OCR region confidence. |
| `VISION_BACKEND` | `grounding-dino`, `qwen2.5-vl`, or `qwen3-vl`. |
| `GROUNDING_DINO_MODEL_ID` | Operator-selected Grounding DINO Hugging Face model ID or local model directory. |
| `QWEN_MODEL_ID` | Operator-selected Qwen model ID or local model directory. |
| `AI_API_BASE_URL`, `AI_API_KEY` | Remote client settings. |

Use long, unique API secrets. Do not expose this service directly to the public internet. For remote use, bind to `0.0.0.0` only on a trusted LAN/VPN, configure `API_KEYS`, restrict inbound firewall access to trusted clients, and use HTTPS or a protected tunnel when image contents are sensitive. On Windows, create an inbound firewall rule scoped to the private network profile and trusted client IPs; do not enable a public-profile rule. For example, from an elevated PowerShell prompt, replace the example subnet with the trusted client LAN:

```powershell
New-NetFirewallRule -DisplayName "Visual Automation API (Private LAN)" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8000 -Profile Private -RemoteAddress 192.168.1.0/24
```

## Start the API

PowerShell:

```powershell
.\.venv\Scripts\python.exe -m app.server
```

Linux:

```bash
python -m app.server
```

The server reads `APP_HOST` and `APP_PORT` from `.env` (defaults are `127.0.0.1` and `8000`). For private LAN/VPN access set `APP_HOST=0.0.0.0`, configure a non-empty `API_KEYS`, and restart.

Check the health endpoint:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

```bash
curl http://127.0.0.1:8000/health
```

Interactive API documentation: <http://127.0.0.1:8000/docs>.

## Endpoints

| Method and path | Description |
|---|---|
| `GET /health` | API status, loaded inference engines, and version. |
| `GET /v1/models` | Configured backend, loaded engines, model identifiers, and capabilities. |
| `POST /v1/ocr` | Multipart `image` upload; returns text, pixel-space regions, and confidence. |
| `POST /v1/analyze` | Multipart `image`, `instruction`, optional `request_id`, and optional `include_ocr`. |
| `GET /demo` | Isolated local demo page for the allowlisted Playwright demonstration. |

Protected `/v1` routes accept the `X-API-Key` header. Loopback access is allowed without a key for local development; non-loopback requests require a configured key. Supported input image formats are JPEG, PNG, and WebP. The service validates image content, dimensions, and size; an extension or MIME type alone is not trusted.

Example request (local development):

```bash
curl -X POST http://127.0.0.1:8000/v1/analyze \
  -F "instruction=blue square" \
  -F "request_id=demo-001" \
  -F "image=@samples/target_scene.png;type=image/png"
```

Generate the PNG test scene (the source SVG and expected-answer JSON are also included):

```powershell
python samples\create_sample.py
```

```bash
python samples/create_sample.py
```

Example response:

```json
{
  "request_id": "demo-001",
  "instruction": "blue square",
  "status": "completed",
  "detections": [
    {
      "label": "blue square",
      "confidence": 0.92,
      "bbox": {
        "x1": 180,
        "y1": 90,
        "x2": 300,
        "y2": 210,
        "coordinate_space": "image_pixels"
      },
      "normalized_bbox": {
        "x1": 0.375,
        "y1": 0.3,
        "x2": 0.625,
        "y2": 0.7,
        "coordinate_space": "normalized_image"
      },
      "description_verified": true
    }
  ],
  "ocr": null,
  "image_width": 480,
  "image_height": 300,
  "model_name": "configured-model-id"
}
```

Coordinates are returned in original-image pixels and normalized image coordinates, not browser viewport coordinates. Convert them using measured viewport and screenshot dimensions; prefer stable DOM locators in the controlled demo.

## Remote client

Set `AI_API_BASE_URL` and `AI_API_KEY` in the environment or pass command-line arguments. The client does not install or load server models.

PowerShell:

```powershell
$env:AI_API_BASE_URL = "http://192.168.1.10:8000"
$env:AI_API_KEY = "your-configured-secret"
python client.py --image .\samples\target_scene.png --instruction "blue square"
```

Linux:

```bash
export AI_API_BASE_URL="http://192.168.1.10:8000"
export AI_API_KEY="your-configured-secret"
python client.py --image samples/target_scene.png --instruction "blue square"
```

Optional arguments: `--api-url`, `--api-key`, and `--timeout`.

## Optional inference engines

Core install has no model runtime. Pick one inference backend and configure its ID before requesting analysis. Model weights may require several GB of RAM/VRAM; use a small model and CPU inference for machines without a compatible GPU. The server does not download arbitrary models named by requests.

### PaddleOCR

Install `requirements-vision.txt` and a PaddlePaddle wheel compatible with the host OS and Python version, following the official PaddlePaddle installation selector: <https://www.paddlepaddle.org.cn/install/quick>. PaddlePaddle wheels and GPU support vary by Python version and CUDA version. PaddleOCR initialization and inference failures are logged and surfaced as `503` errors.

### Grounding DINO

Install PyTorch for the target CPU/CUDA environment using <https://pytorch.org/get-started/locally/> and `requirements-vision.txt`. Select an operator-approved compatible Grounding DINO model, then set for example:

```dotenv
VISION_BACKEND=grounding-dino
GROUNDING_DINO_MODEL_ID=IDEA-Research/grounding-dino-tiny
```

The Transformers backend uses PyTorch CUDA when available and otherwise runs on CPU. Model download happens only when first used and only for this server-configured ID. A local model directory can also be configured; `/v1/models` intentionally reports a generic label instead of exposing local paths.

### Qwen2.5-VL or Qwen3-VL

Install compatible PyTorch and Transformers dependencies from `requirements-vision.txt`, then choose an operator-approved model:

```dotenv
VISION_BACKEND=qwen2.5-vl
QWEN_MODEL_ID=Qwen/Qwen2.5-VL-3B-Instruct
```

or use `VISION_BACKEND=qwen3-vl` with a compatible Qwen3-VL model ID. The adapter requests JSON detections, validates normalized coordinates and confidence, and marks descriptions as model-generated (`description_verified: false`). If the model does not provide valid structured boxes, the request fails instead of treating free-form output as actionable detections. GPU memory requirements depend on the chosen model; quantization/device-specific installs are intentionally left to the operator.

## Local demo and Playwright

The local demo is served at `http://127.0.0.1:8000/demo`. Its known task is selecting the blue square. The `BrowserService` only navigates to this fixed local page and accepts the allowlisted `blue-square` target; it rejects external origins and arbitrary target IDs. No API endpoint can trigger browser actions.

Optional Playwright setup:

```powershell
pip install -r requirements-demo.txt
python -m playwright install chromium
```

```bash
pip install -r requirements-demo.txt
python -m playwright install chromium
```

Run the browser integration test after starting dependencies:

```bash
python -m pytest -q tests/test_browser_integration.py
```

The SVG scene and its expected answer are in `samples/target_scene.svg` and `samples/ground_truth.json`. Convert the SVG to PNG with an image editor or a local SVG renderer before uploading; API input deliberately excludes SVG.

## Docker

Create `.env` first, then:

```bash
docker compose up --build
```

The container exposes port 8000. This image contains only core dependencies; install model runtimes and weights separately when required. For GPU deployment, use a CUDA-compatible host/runtime and a compatible PyTorch container or build configuration.

## Tests

Run the unit and API suite:

```bash
python -m pytest -q
```

The core tests mock model inference and do not download model weights. The optional Playwright integration test skips when the Playwright package or Chromium binary is unavailable. Actual model integration and accuracy/latency measurements require installing model runtimes and weights. Ground-truth labels are provided for the synthetic scene.

## Troubleshooting

- `503` from `/v1/ocr`: install compatible PaddleOCR and PaddlePaddle packages.
- `503` from `/v1/analyze`: set the chosen model ID and install its optional runtime; inspect server logs for initialization details.
- `401` on a remote request: check `API_KEYS` on the server and send the matching `X-API-Key`.
- `503` remote authentication configuration error: set `API_KEYS`; no remote access is allowed without it.
- `413`: reduce upload/request size or adjust configured limits deliberately.
- GPU not used: confirm the installed PyTorch build supports the host CUDA driver; fallback is CPU.
- Playwright cannot launch: run `python -m playwright install chromium`.
