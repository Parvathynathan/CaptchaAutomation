# Visual Automation Inference API

A modular, remote inference API and local browser demo for authorized visual-automation testing. The inference service analyzes images and returns structured detections; it never performs browser actions from API requests. Use only with images and applications you own or are authorized to test. CAPTCHA solving, challenge clicking, and anti-bot circumvention are explicitly out of scope.

## Architecture
![Uploading image.png…]()



```text
Remote client -- image + instruction --> FastAPI
                                          |-- Pillow image validation
                                          |-- optional PaddleOCR
                                          |-- optional Grounding DINO or Qwen-VL
                                          `-- typed detections and image coordinates

Playwright browser --> local image preview only (no external navigation)
```

The base API does not download model weights. OCR and vision packages are optional and loaded lazily once on first use. A model identifier is configured by the server operator; it is never accepted from a client request. If the optional backend is absent or not configured, the endpoint responds with a structured `503` error.

## Start from scratch (Windows)

Follow these steps on a new Windows laptop. You only need to do **Steps 1–5 once**. For daily use, start the API and UI as described in **Step 6**.

### 1. Install the prerequisites

Install **Python 3.11 (64-bit)** and **Git**. During Python setup, enable **Add Python to PATH**. Then open PowerShell and check that Python is available:

```powershell
py -3.11 --version
git --version
```

### 2. Download the project

```powershell
git clone https://github.com/Parvathynathan/CaptchaAutomation.git
cd CaptchaAutomation
```

If you already downloaded the project, open PowerShell in its folder instead.

### 3. Create the Python environment and install packages

Run these commands from the project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The `.venv` keeps this project's Python packages separate from other projects on the laptop.

### 4. Install object-detection packages

For the simplest setup, use CPU inference:

```powershell
.\.venv\Scripts\python.exe -m pip install torch
.\.venv\Scripts\python.exe -m pip install -r requirements-vision.txt
```

If the laptop has an NVIDIA GPU and you want to use it, install the matching PyTorch CUDA version from <https://pytorch.org/get-started/locally/> **instead of** the `pip install torch` command above. Then install `requirements-vision.txt` as shown.

### 5. Configure the model

Create your local settings file:

```powershell
Copy-Item .env.example .env
notepad .env
```

In Notepad, set these values (leave the other settings as they are), save, and close:

```dotenv
VISION_BACKEND=grounding-dino
GROUNDING_DINO_MODEL_ID=IDEA-Research/grounding-dino-tiny
REQUEST_TIMEOUT_SECONDS=300
GROUNDING_DINO_BOX_THRESHOLD=0.1
VISION_CONFIDENCE_THRESHOLD=0.12
```

The two threshold values are starting settings used for the project's bicycle example, not universal accuracy settings. Lower thresholds can also allow more false positives, so check the returned boxes on your own images and adjust if needed. The model files download automatically the first time you analyze an image. Keep the laptop connected to the internet; the initial download and CPU inference may take a while.

### 6. Start the project

Open **two PowerShell windows** in the project folder. You do not need to activate `.venv`; use its Python executable directly.

In **PowerShell window 1**, start the API and leave it running:

```powershell
.\.venv\Scripts\python.exe -m app.server
```

In **PowerShell window 2**, start the coordinate UI:

```powershell
.\.venv\Scripts\python.exe coordinate_ui.py
```

Choose an image with **Browse...**, enter an instruction such as `a bicycle with handlebars and two wheels`, then click **Analyze image**. Select a result and press **Start Playwright: visit all coordinates** to open the local preview. It moves the browser pointer through the listed coordinates in order, with a 3-second pause between positions. It does not click or visit external websites.

To open the UI with a sample image already selected, use:

```powershell
.\.venv\Scripts\python.exe coordinate_ui.py --image samples\evaluation_scene.png --instruction "a bicycle with handlebars and two wheels"
```

For the Playwright browser preview, install its optional package and Chromium once:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe -m playwright install chromium
```

### Troubleshooting

- **`py` is not recognized:** install Python 3.11 and enable **Add Python to PATH**, then reopen PowerShell.
- **Port 8000 is already in use:** another server is running. Stop it with `Ctrl+C` in its PowerShell window before starting this API.
- **Vision backend unavailable:** check that Step 4 completed and `GROUNDING_DINO_MODEL_ID` is set in `.env`.
- **Playwright cannot launch Chromium:** run the two optional Playwright install commands above.
- **Slow first request or timeout:** allow the model download to finish. `REQUEST_TIMEOUT_SECONDS=300` in `.env` gives it more time.

Local `.env` settings, virtual environments, model files, and uploaded images are not included in Git. For another laptop, repeat these steps and copy any private test images separately.

### Linux

```bash
cd /path/to/CaptchaAutomation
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
| `VISION_CONFIDENCE_THRESHOLD` | Application-level minimum detection score, in the inclusive range `[0, 1]`. |
| `GROUNDING_DINO_BOX_THRESHOLD` | Grounding DINO pipeline box cutoff, in `[0, 1]`; Transformers applies this before the application-level confidence filter. |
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
  -F "instruction=blue rectangle" \
  -F "request_id=demo-001" \
  -F "image=@samples/evaluation_scene.png;type=image/png"
```

Generate the PNG test scene (the source SVG and expected-answer JSON are also included):

```powershell
python samples\create_sample.py --output samples\evaluation_scene.png
```

```bash
python samples/create_sample.py --output samples/evaluation_scene.png
```

Example response:

```json
{
  "request_id": "demo-001",
  "instruction": "blue rectangle",
  "status": "completed",
  "detections": [
    {
      "label": "blue rectangle",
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
      "description_verified": false
    }
  ],
  "diagnostics": {
    "inference_duration_ms": 15687.0,
    "model_candidate_count": 1,
    "returned_detection_count": 1,
    "box_threshold": 0.1,
    "confidence_threshold": 0.5,
    "candidates": [
      {
        "label": "blue rectangle",
        "confidence": 0.92,
        "bbox": {
          "x1": 180,
          "y1": 90,
          "x2": 300,
          "y2": 210,
          "coordinate_space": "image_pixels"
        }
      }
    ]
  },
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
python client.py --image .\samples\evaluation_scene.png --instruction "blue rectangle"
```

Linux:

```bash
export AI_API_BASE_URL="http://192.168.1.10:8000"
export AI_API_KEY="your-configured-secret"
python client.py --image samples/evaluation_scene.png --instruction "blue rectangle"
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

Grounding DINO scores are model scores, not calibrated probabilities. The Transformers zero-shot-object-detection pipeline exposes one post-processing `threshold` for box scores; it does not expose a separate text threshold. The app passes `GROUNDING_DINO_BOX_THRESHOLD` to that pipeline and then applies `VISION_CONFIDENCE_THRESHOLD` to its returned candidates. The response's `diagnostics.candidates` contains valid, clipped candidates that passed the pipeline box cutoff, including candidates filtered out by the application confidence cutoff. Malformed or zero-area candidates are logged and excluded. `description_verified` is false: a text-conditioned model score is not independent verification. No extra NMS is applied; overlapping boxes are retained for downstream inspection.

Use the labeled evaluation helper to compare threshold pairs on the same JSON manifest and images:

```powershell
python -m samples.evaluate_detections --box-thresholds 0.05 0.1 0.25 --confidence-thresholds 0.2 0.3 0.5
```

```bash
python -m samples.evaluate_detections --box-thresholds 0.05 0.1 0.25 --confidence-thresholds 0.2 0.3 0.5
```

The manifest can be a list of samples or an object containing `samples`. Each sample has an image path relative to the manifest, an `instruction`, and a `ground_truth` list of `{ "label": "...", "bbox": [x1, y1, x2, y2] }` entries in original-image pixels. The shipped synthetic fixture is a one-object smoke test, not a representative validation set; do not treat its metrics as a general accuracy claim or tune and report on the same data as a final evaluation. The helper reports precision, recall, F1, AP at IoU 0.5, mAP over IoU 0.50:0.05:0.95, and false-positive/false-negative boxes. Its matching is class-aware and one-to-one, so duplicate overlapping predictions count as false positives.

For the included bicycle/car collage, `samples/bicycle_ground_truth.json` contains manually labeled boxes for the five visible bicycles. In a one-image prompt/threshold check, the prompt `a bicycle with handlebars and two wheels`, `GROUNDING_DINO_BOX_THRESHOLD=0.1`, and `VISION_CONFIDENCE_THRESHOLD=0.12` matched those five boxes at IoU 0.5 with no false positives. This is a fixture-specific result, not a general accuracy guarantee. Re-run the evaluator and use a separate held-out set before treating it as a production threshold.

To try that exact fixture through the API, use this prompt and image:

```powershell
curl.exe -X POST http://127.0.0.1:8000/v1/analyze `
  -F "instruction=a bicycle with handlebars and two wheels" `
  -F "request_id=bicycle-check" `
  -F "image=@samples/evaluation_scene.png;type=image/png"
```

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

The synthetic scene source is `samples/target_scene.svg`; `samples/ground_truth.json` evaluates the PNG generated separately as `samples/evaluation_scene.png`. API uploads deliberately exclude SVG. Use `--output` with the sample generator when you want to avoid replacing an existing `target_scene.png`.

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
