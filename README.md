# IoT Anomaly Detection Service

DLBDSMTP01 – Project: From Model to Production (Task 1).

A local Python prototype that detects unusual temperature, humidity and sound measurements in a simulated wind-turbine component factory. The service returns an item-level anomaly score through a REST API.

This repository contains the submission snapshot of the tested project (development revision `e953417078d04f6b00335ca7d78bea8a8eaf69b9`). The development history is retained separately.

## Architecture

```mermaid
flowchart TD
    A["Sensor simulator"] --> B["Five readings per item"]
    B -->|"JSON / HTTP"| C["Flask POST /predict"]
    C --> D["Validation and three sensor means"]
    D --> E["Isolation Forest"]
    E --> F["Anomaly score and classification"]
    G["500 normal simulated items"] --> H["Model training"]
    H --> I["artifacts/model.pkl"]
    I -->|"Loaded at startup"| E
```

The simulator and API run as separate local processes. One prediction request is sent after five readings for the same item are collected. The model uses the mean temperature (°C), relative humidity (%) and sound level (dB). Training and evaluation are separate from prediction requests.

## Setup

Requirements: Python 3.12 and Git. The project was tested on Windows with Python 3.12.10, scikit-learn 1.8.0 and Flask 3.1.3.

Run the following commands in PowerShell:

```powershell
git clone https://github.com/janbothner/iot-anomaly-service-submission.git
cd iot-anomaly-service-submission
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 1. Train and evaluate the model

```powershell
.\.venv\Scripts\python.exe train_model.py
```

The script generates 500 normal training items and a separate set of 200 test items. It trains an Isolation Forest with 100 estimators, contamination of 0.05 and random state 42. The generated model is saved to `artifacts/model.pkl`. No external dataset is needed.

Only load model files created by the trusted training script. Python pickle files from unknown sources can execute code.

### 2. Start the API

```powershell
.\.venv\Scripts\python.exe app.py
```

The Flask service listens at `http://127.0.0.1:5000`. Keep this terminal open.

### 3. Send a sample prediction request

Open a second PowerShell window in the repository directory:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/predict" -Method Post -ContentType "application/json" -Body (Get-Content .\examples\sample_request.json -Raw)
```

The request contains a `readings` array with exactly five measurements for the same item. Each measurement requires a non-empty `item_id` and finite numeric values for `temperature_c`, `humidity_pct` and `sound_db`.

Example response from the verified local run:

```json
{
  "item_id": "ITEM-00001",
  "anomaly_score": -0.203766,
  "is_anomaly": false
}
```

A positive anomaly score indicates an anomaly; zero or a negative score indicates normal behaviour (classification uses the unrounded score). The score is the negative of scikit-learn's decision function, not a probability that a component is defective. Invalid input returns HTTP 400.

### 4. Run the simulated stream

With the API still running, execute:

```powershell
.\.venv\Scripts\python.exe simulate_stream.py --items 4 --interval 0.1 --anomaly-rate 0.5 --api-url http://127.0.0.1:5000/predict
```

The simulator produces 20 sensor readings and sends four prediction requests. Omit `--items 4` for continuous operation. Stop the simulator or server with Ctrl+C. Without `--api-url`, the simulator only prints sensor readings.

### 5. Check service availability and logs

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:5000/health"
```

A running service returns `{"status": "ok"}`. Each successful prediction is logged with its item ID, classification, score and processing duration in milliseconds. This is a basic availability check, not a measure of model quality.

### 6. Run automated tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite covers feature extraction, training data, model scoring, API validation, monitoring, stream requests and integration of the model with the API. The tests train their own models and do not require a running server.

## Evaluation results

The following results were observed on Windows on 4 November 2026 using the simulated dataset and model settings above.

| Metric | Result |
| --- | ---: |
| Normal training items | 500 |
| Separate test items | 200 |
| Simulated anomalies in the test set | 43 |
| Precision | 0.878 |
| Recall | 0.837 |
| F1-score | 0.857 |
| True negatives | 152 |
| False positives | 5 |
| False negatives | 7 |
| True positives | 36 |
| Automated tests passed | 18/18 |

The verified four-item live HTTP run returned four HTTP 200 responses:

| Item | Anomaly score | Classification |
| --- | ---: | --- |
| ITEM-00001 | -0.132408 | Normal |
| ITEM-00002 | -0.196165 | Normal |
| ITEM-00003 | -0.162919 | Normal |
| ITEM-00004 | 0.058324 | Anomaly |

These results describe a controlled synthetic simulation, not performance on real factory data.

## Project structure

```text
app.py                       Flask prediction and health endpoints
features.py                  Item-level feature extraction
simulate_stream.py           Sensor simulation and HTTP client
train_model.py               Model training, evaluation and persistence
requirements.txt             Python dependencies
examples/sample_request.json Sample request
tests/                       Unit and integration tests
```

## Limitations

This is a local proof of concept, not an industrial deployment. Mean features can hide short disturbances. The synchronous HTTP stream has no queue or retry mechanism; a failed prediction request stops the simulator. The service has no authentication, long-term monitoring, automatic retraining or validated scalability. Flask's development server is not intended for production use. Retraining and restarting the service are manual steps.

The virtual environment and generated model are excluded from Git. The two direct dependencies are pinned; transitive dependency versions may vary across installations.

## References

- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *2008 Eighth IEEE International Conference on Data Mining* (pp. 413–422). IEEE. https://doi.org/10.1109/ICDM.2008.17
- scikit-learn developers. (n.d.). *IsolationForest*. https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.IsolationForest.html
- Pallets. (n.d.). *Development server*. https://flask.palletsprojects.com/en/stable/server/
