# ML Model Integration Guide (`models/`)

Do **not** place dummy or placeholder models in this directory. When no model is present, the application continues streaming live thermal data and displays `Model not loaded – camera monitoring available.` on the dashboard.

## 1. Expected Model Filenames & Resolution Order

The loader resolves models automatically in the following order:

1. **Primary model:** `models/waste_classifier.pkl` (output of `python train_model.py`)
2. **Fallback model:** `models/testmodel.pkl`
3. **Optional metadata:** `models/model_metadata.json`

## 2. Expected Model Format

- Serialized with **Joblib** (`joblib.dump(model, "models/waste_classifier.pkl")`).
- Must be a scikit-learn estimator or `Pipeline` (such as `RandomForestClassifier`) serialized in a `scikit-learn` / `joblib` version compatible with the Raspberry Pi virtual environment.
- Must expose `predict(X)` and (recommended for confidence percentages) `predict_proba(X)` alongside `classes_`.

## 3. Fixed Central ROI Input Contract

Both training (`train_model.py`) and live inference (`inference/preprocessing.py`) extract the **exact same central Region of Interest (ROI)** from raw MLX90640 Celsius frames using `extract_roi_features()`:

- **Input source:** Raw MLX90640 `24 × 32` Celsius matrix (never the smoothed/interpolated visualization canvas).
- **Default ROI window (central 50%):** rows `6:18`, columns `8:24` (configurable via `config.py`).
- **ROI matrix shape:** `12 × 16` (`height × width`)
- **Flattened input shape:** `(n_samples, 192)` — single-frame inference passes `(1, 192)`
- **Data type:** `numpy.float32`
- **Feature ordering:** Row-major (`C` order), i.e., `thermal_matrix[6:18, 8:24].reshape((1, 192), order="C")`.
- **Units:** Raw temperature in degrees Celsius (°C).

> **Important:** Any scaling, normalization, or feature transform not included in `extract_roi_features()` must be embedded inside a serialized scikit-learn `Pipeline`. Models expecting `14` or `768` features are rejected with a clear diagnostic error while camera streaming continues.

Example training using the built-in pipeline:

```bash
python audit_dataset.py --data-dir dataset
python train_model.py --data-dir dataset
```

Or custom Joblib export pattern:

```python
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from inference.preprocessing import extract_roi_features

# frames_768: shape (n_samples, 768) or (n_samples, 24, 32), raw Celsius
X_train = np.asarray([extract_roi_features(f) for f in frames_768], dtype=np.float32)
# y_train: 0 = dry, 1 = wet (or string labels "dry" / "wet")
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
)
clf.fit(X_train, y_train)
joblib.dump(clf, "models/waste_classifier.pkl")
```

## 4. Expected Class Labels

- Supported numeric target convention: **`0` = DRY**, **`1` = WET**
- Supported string labels (case-insensitive): **`"dry"`**, **`"wet"`** (`"DRY"`, `"WET"`, `"Dry"`, `"Wet"` are all accepted).
- Confidence alignment always matches against `estimator.classes_` so DRY/WET probabilities cannot be inverted.

## 5. How to Install and Activate Your Model

1. Audit your dataset with `python audit_dataset.py --data-dir dataset`.
2. Train and export your model using `python train_model.py --data-dir dataset` (creates `models/waste_classifier.pkl` and `models/model_metadata.json`), or place a compatible 192-feature model at `models/waste_classifier.pkl` or `models/testmodel.pkl`.
3. Restart the application (`./run.sh` or `systemctl restart waste-classifier` if using systemd).
4. The dashboard will automatically detect the model, validate `n_features_in_ == 192` and `classes_`, display **READY**, and begin real-time WET/DRY classification.
