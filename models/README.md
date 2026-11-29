# ML Model Integration Guide (`models/`)

Do **not** place dummy or placeholder models in this directory. When no model is present, the application continues streaming live thermal data and displays `MODEL NOT INSTALLED` on the dashboard.

## 1. Expected Model Filename & Location

Place your trained model file at this exact path:

```text
models/testmodel.pkl
```

## 2. Expected Model Format

- Serialized with **Joblib** (`joblib.dump(model, "models/testmodel.pkl")`).
- Must be a scikit-learn `Pipeline` or estimator (or compatible Python object) serialized in a Python / scikit-learn version compatible with the Raspberry Pi virtual environment.

## 3. Fixed Input Contract

The inference pipeline passes raw Celsius readings directly to the model with **zero** ad-hoc scaling or normalization in application code:

- **Input source:** Original raw MLX90640 thermal matrix (never the smoothed/interpolated visualization canvas).
- **Frame dimensions:** `24 × 32` (`height × width`)
- **Flattened input shape:** `(n_samples, 768)` — single-frame inference passes `(1, 768)`
- **Data type:** `numpy.float32`
- **Feature ordering:** Row-major (`C` order), i.e., `thermal_matrix.reshape((1, 768), order="C")`. Index `r * 32 + c` corresponds to row `r` (`0..23`), column `c` (`0..31`).
- **Units:** Raw temperature in degrees Celsius (°C).

> **Important:** Any scaling, normalization (`StandardScaler`, `MinMaxScaler`, per-frame centering), or feature engineering required by your classifier **must be embedded inside your serialized scikit-learn `Pipeline`** so that `pipeline.predict(raw_768_float32)` works directly on raw Celsius readings.

Example training export pattern:

```python
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# X_train: numpy array of shape (n_samples, 768), dtype=np.float32, row-major
# y_train: array of string labels, e.g. ["dry", "wet", ...]
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
])
pipeline.fit(X_train, y_train)
joblib.dump(pipeline, "models/testmodel.pkl")
```

## 4. Expected Class Labels

- Supported class labels: `"dry"` and `"wet"` (case-insensitive: `"DRY"`, `"WET"`, `"Dry"`, `"Wet"` are all accepted).
- The model **must** expose explicit string labels (`"dry"` / `"wet"`) rather than ambiguous integer indices (`0` / `1`) so the class mapping can never be silently reversed.

## 5. Required & Optional Model Methods

- **Required:** `predict(X)` returning an iterable containing `"dry"` or `"wet"` (case-insensitive).
- **Optional:** `predict_proba(X)` alongside `classes_` to display confidence percentages on the dashboard. If `predict_proba` is unavailable, the dashboard displays `"Confidence unavailable"`.

## 6. How to Install and Activate Your Model

1. Train and export your compatible model using Joblib.
2. Copy the file to `models/testmodel.pkl` inside the project directory.
3. Restart the application (`./run.sh` or `systemctl restart waste-classifier` if using systemd).
4. The dashboard will automatically detect `models/testmodel.pkl`, display **MODEL READY**, and begin real-time WET/DRY classification.
