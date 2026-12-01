# Smart Waste Classification System

Real-time **Wet and Dry Waste Classification System** powered by a **Raspberry Pi 4 Model B**, **7Semi MLX90640** (32 × 24) thermal camera, **Flask + Server-Sent Events (SSE)**, **Chart.js**, **SQLite**, and a plug-and-play **scikit-learn / Joblib** inference pipeline.

---

## 1. Project Overview

This application continuously reads raw thermal frames from an MLX90640 infrared array, displays a live interpolated thermal heatmap with a central Specimen ROI overlay on a clean industrial web dashboard, and classifies observed waste as **WET** or **DRY** once a trained model is placed at `models/waste_classifier.pkl` (or fallback `models/testmodel.pkl`).

Key capabilities:
- Single-owner MLX90640 I2C camera service (`busio.I2C(board.SCL, board.SDA, frequency=400000)`) with automatic error recovery and clean shutdown.
- Live 32 × 24 thermal visualization with dynamic temperature scale, central 12 × 16 ROI bounding-box overlay, min/max/avg telemetry, and client-side smooth interpolation (never fed to the ML model).
- Shared central ROI preprocessing (`rows 6:18, cols 8:24` -> `(1, 192)` `float32` row-major) across dataset auditing, training, and live inference.
- Graceful `Model not loaded – camera monitoring available.` mode when no model is present (no fake predictions or synthetic confidence scores).
- Automatic SQLite persistence, live statistics, Chart.js visualizations, and paginated history table.
- Offline-ready dashboard (Chart.js bundled locally under `static/assets/`).

---

## 2. Hardware Requirements & Wiring

- **Controller:** Raspberry Pi 4 Model B
- **Thermal Sensor:** 7Semi MLX90640 Far-Infrared Thermal Camera
  - Resolution: `32 × 24` pixels (`768` readings/frame)
  - Field of View: `110° (H) × 75° (V)`
  - Interface: I2C (default address `0x33`)

### I2C Wiring (Raspberry Pi 4 → MLX90640)

| MLX90640 Pin | Raspberry Pi 4 Pin | GPIO |
| --- | --- | --- |
| VCC / 3V3 | Pin 1 (3.3V) | — |
| GND | Pin 6 (GND) | — |
| SDA | Pin 3 | GPIO 2 (SDA1) |
| SCL | Pin 5 | GPIO 3 (SCL1) |

> Ensure I2C is enabled via `sudo raspi-config` → *Interface Options* → *I2C*.

---

## 3. Software Requirements & Installation

Target directory on Raspberry Pi:

```bash
cd "/home/user/Dry And Wet Waste Classifier"
```

### Existing Virtual Environment

Activate your existing Python 3.13 virtual environment (which already contains Adafruit Blinka, Adafruit CircuitPython MLX90640, and NumPy):

```bash
source venv/bin/activate
```

### Install Remaining Application Dependencies

Install only the web/ML dependencies without altering your working Adafruit hardware libraries:

```bash
pip install -r requirements.txt
```

---

## 4. Camera Verification

Before launching the dashboard, you can verify I2C detection and MLX90640 readings:

```bash
i2cdetect -y 1
```

Expected address: `33`.

Quick Python check inside `venv`:

```bash
python -c "import board, adafruit_mlx90640; mlx = adafruit_mlx90640.MLX90640(board.I2C()); buf = [0.0]*768; mlx.getFrame(buf); print(f'Min={min(buf):.2f}C Max={max(buf):.2f}C Avg={sum(buf)/768:.2f}C')"
```

---

## 5. Running the Dashboard

Make `run.sh` executable once:

```bash
chmod +x run.sh
```

Start the system:

```bash
./run.sh
```

Access the dashboard:
- **On the Raspberry Pi:** `http://localhost:5000`
- **From another device on the same LAN:** `http://<RASPBERRY_PI_IP>:5000` (find IP with `hostname -I`).

> The server binds to `0.0.0.0:5000` for local network access. Do not expose port `5000` directly to the public internet without a reverse proxy and authentication.

---

## 6. Model Training, Dataset Audit & Input Contract

This repository ignores trained `.pkl` binaries in Git (`.gitignore`).

To audit a dataset and train a Random Forest model on central ROI features:

```bash
python audit_dataset.py --data-dir dataset
python train_model.py --data-dir dataset
```

This generates:
- `models/waste_classifier.pkl` (primary model, also supports `models/testmodel.pkl` as fallback)
- `models/model_metadata.json`
- Validation metrics and confusion matrix in `experiments/training/`

### Fixed Central ROI Input Contract

- **Shape:** `(n_samples, 192)` (`(1, 192)` per frame)
- **Source:** Central `12 × 16` ROI (`rows 6:18, cols 8:24`) extracted from raw `24 × 32` Celsius matrix in **row-major (`C`) order**
- **Dtype:** `numpy.float32`
- **Classes:** `0` (`"dry"`) and `1` (`"wet"`) — both numeric `0/1` and string `"dry"/"wet"` labels supported
- **Preprocessing:** Shared `extract_roi_features()` in `inference/preprocessing.py`

See [models/README.md](models/README.md) for complete training & export instructions.

---

## 7. System Architecture

```text
MLX90640 I2C ──▶ CameraService (single thread, 2 Hz) ──▶ ThermalProcessor (24x32 float32)
                                                               │
                 ┌─────────────────────────────────────────────┴───────────────────────┐
                 ▼                                                                     ▼
           EventBus (SSE)                                                      PredictionService
                 │                                                         (loads waste_classifier.pkl
                 ▼                                                          or fallback testmodel.pkl)
      Dashboard (Canvas + ROI + Chart.js) ◀── REST API + /api/stream ◀──── SQLite (database/predictions.db)
```

### API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Web dashboard |
| `GET` | `/api/status` | Application, host, camera, and model status |
| `GET` | `/api/thermal` | Latest 24×32 thermal matrix & min/max/avg temperatures |
| `GET` | `/api/prediction` | Latest genuine model prediction (or `WAITING`) |
| `GET` | `/api/statistics` | Total, wet, dry counts and percentages |
| `GET` | `/api/history` | Paginated prediction history (`limit`, `offset`) |
| `GET` | `/api/charts` | Chart.js-ready distribution and trend series |
| `POST` | `/api/history/clear` | Clears history (requires JSON `{"confirmed": true}`) |
| `GET` | `/api/stream` | Server-Sent Events stream for live updates |

---

## 8. Running Tests

Software tests use a dedicated mock camera (`tests/mock_camera.py`) and never require physical MLX90640 hardware:

```bash
pytest -v
```

---

## 9. Optional Auto-Start on Boot (systemd)

To configure automatic startup on Raspberry Pi reboot (not enabled by default):

1. Create `/etc/systemd/system/waste-classifier.service`:

```ini
[Unit]
Description=Smart Waste Classification System (MLX90640)
After=network.target

[Service]
Type=simple
User=divyanshu
WorkingDirectory=/home/user/Dry And Wet Waste Classifier
ExecStart=/home/user/Dry And Wet Waste Classifier/run.sh
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

2. Reload, enable, and start only when ready:

```bash
sudo systemctl daemon-reload
sudo systemctl enable waste-classifier.service
sudo systemctl start waste-classifier.service
sudo systemctl status waste-classifier.service
```

---

## 10. Troubleshooting

- **Camera shows Disconnected / I2C errors:** Check `i2cdetect -y 1`, inspect 3.3V/SDA/SCL wiring, and check `logs/app.log`.
- **Dashboard shows `Model not loaded`:** Confirm `models/waste_classifier.pkl` or `models/testmodel.pkl` exists and restart the application.
- **Dashboard shows `MODEL ERROR`:** Verify your model accepts 192 central ROI features (`(1, 192) float32`), outputs `0`/`1` or `"dry"`/`"wet"` labels, and was saved with a compatible `scikit-learn` / `joblib` version.
- **Port 5000 already in use:** Run with `PORT=5001 ./run.sh`.
