# Vial Classification MLOps Pipeline

An end-to-end MLOps pipeline for classifying pharmaceutical glass vials as **good** or **defective**. The project takes the original notebook-based workflow and structures it into a reproducible Python package with automated testing, model training, experiment tracking, artifact validation, containerisation and cloud deployment.

The pipeline uses a PyTorch convolutional neural network (CNN), MLflow for experiment tracking and model packaging, DVC for data management, Dagger for pipeline orchestration, GitHub Actions for CI/CD, and Azure Container Apps for model serving.

## Project overview

The objective is to build and maintain a repeatable machine learning workflow that covers the lifecycle from raw image data to a deployed inference API.

The model performs binary image classification:

| Class | Label |
|---|---:|
| Good vial | `0` |
| Defective vial | `1` |

The pipeline is designed to:

1. Retrieve versioned data using DVC.
2. Run automated tests.
3. Train and evaluate the CNN.
4. Track experiments and export the model with MLflow.
5. Generate model, evaluation and monitoring artifacts.
6. Validate the exported model and run inference on held-out test images.
7. Build and publish a container image.
8. Deploy the image to Azure Container Apps.
9. Expose prediction, health and drift-monitoring endpoints.

## Architecture

The project separates model development, pipeline orchestration, validation and model serving.

At a high level, GitHub Actions invokes the Dagger pipeline. Dagger creates an isolated Python environment, retrieves the required data, runs tests, trains the model and exports the resulting artifacts. The GitHub workflow verifies and uploads the artifacts, runs validation, and builds the serving image.

On successful pushes to `main`, the serving image is published to GitHub Container Registry (GHCR) and deployed to Azure Container Apps. The deployment workflow then checks the health endpoint.

## Technology stack

| Component | Technology | Purpose |
|---|---|---|
| Model development | Python, PyTorch, torchvision | CNN training and image inference |
| Data processing | NumPy, pandas, Pillow, scikit-learn | Image processing and evaluation |
| Data versioning | DVC | Versioned dataset metadata and remote data retrieval |
| Experiment tracking | MLflow | Parameters, metrics, model logging and model export |
| Project packaging | Flit Core | Python package build configuration |
| Code quality | Ruff | Linting and import sorting |
| Testing | pytest | Unit, integration and artifact tests |
| Pipeline orchestration | Dagger (Go) | Reproducible containerised MLOps pipeline |
| CI/CD | GitHub Actions | Automated testing, training, validation and deployment |
| Containerisation | Docker | Model-serving image |
| Image registry | GitHub Container Registry | Stores versioned serving images |
| Cloud deployment | Azure Container Apps | Hosts the inference API |
| API framework | FastAPI, Uvicorn | HTTP inference and monitoring endpoints |

## Repository structure

```text
itu-mlops-project/
│
├── .github/
│   ├── actions/
│   │   └── model-validator/
│   │       ├── action.yml
│   │       └── requirements.txt
│   └── workflows/
│       └── mlops.yml
│
├── dagger/
│   ├── main.go
│   ├── go.mod
│   └── go.sum
│
├── data/
│   ├── images/
│   │   └── metadata.csv.dvc
│   └── test/
│       └── metadata.csv.dvc
│
├── docker/
│   ├── Dockerfile.model-serve
│   └── requirements.txt
│
├── docs/
│   ├── project-architecture.png
│   ├── diagrams.excalidraw
│   ├── training-deploy.png
│   ├── training-deploy.excalidraw
│   ├── pharmaceutical-vial-dataset.md
│   └── stage3-handover.md
│
├── infra/
│   └── azure/
│       └── app.yaml
│
├── notebooks/
│   ├── 01_training.ipynb
│   ├── 02_deployment.ipynb
│   └── requirements.txt
│
├── tests/
│   ├── test_api.py
│   ├── test_data.py
│   ├── test_integration.py
│   ├── test_predict.py
│   ├── test_training_artifacts.py
│   └── validate_model.py
│
├── vial_classifier/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── features.py
│   ├── modeling/
│   │   ├── __init__.py
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── predict.py
│   │   └── deployment.py
│   └── serving/
│       ├── __init__.py
│       ├── api.py
│       └── drift.py
│
├── .dvc/
├── .dvcignore
├── .gitignore
├── .python-version
├── dagger.json
├── pyproject.toml
├── requirements-dev.txt
└── README.md
```

### Main components

**`vial_classifier/`**

Contains the application code, organised into reusable modules rather than keeping the entire implementation in notebooks.

- `config.py`: Central configuration for paths, model parameters, data splits, MLflow and API settings.
- `dataset.py`: Dataset loading and data handling.
- `features.py`: Image feature and statistics processing.
- `modeling/model.py`: CNN architecture.
- `modeling/train.py`: Training, evaluation and MLflow integration.
- `modeling/predict.py`: MLflow Python model wrapper, image preprocessing, prediction and inference logging.
- `modeling/deployment.py`: Model export and deployment-related artifact generation.
- `serving/api.py`: FastAPI application and HTTP endpoints.
- `serving/drift.py`: Drift calculations using inference logs and baseline statistics.

**`notebooks/`**

Contains the original training and deployment notebooks supplied for the project. The reusable application logic has been moved into the Python package.

**`dagger/`**

Contains the Go implementation of the pipeline. It defines the container environment and the steps for testing, training, exporting, validating, building and publishing the model-serving image.

**`.github/workflows/`**

Contains the GitHub Actions workflow that orchestrates the MLOps pipeline and deployment.

**`tests/`**

Contains automated tests for data handling, prediction, API behaviour, integration and generated training artifacts. `validate_model.py` performs additional validation of the exported model.

**`docker/` and `infra/azure/`**

Contain the serving Dockerfile, runtime dependencies and Azure Container Apps deployment specification.

## Data management

The project uses DVC to manage dataset references and retrieve the data required by the training pipeline.

Dataset metadata is represented by DVC pointer files in the repository:

- `data/images/metadata.csv.dvc`
- `data/test/metadata.csv.dvc`

The image data itself is retrieved from the configured object store during pipeline execution using `dvc pull`. This keeps the dataset separate from ordinary source-code version control while allowing the project to use versioned data references.

The training configuration defines a 70% training, 15% validation and 15% test split. The model uses 64 × 64 RGB image inputs.

The test dataset is kept separate from the training and validation data and is used for final evaluation and exported-model inference validation.

## Model development and experiment tracking

The classification model is a PyTorch CNN implemented in `vial_classifier/modeling/model.py`.

The training process is implemented in `vial_classifier/modeling/train.py`. It uses the project configuration for the number of epochs, batch size, learning rate, random seed, early stopping and classification threshold.

MLflow is used to record experiments and manage model outputs. The training workflow logs relevant parameters, evaluation metrics and model artifacts. The resulting model is exported as an MLflow PyFunc model so it can be loaded consistently by the serving application.

The pipeline produces both a native PyTorch checkpoint and an MLflow model directory.

## Generated model artifacts

The training and deployment pipeline generates the following outputs:

| Artifact | Description |
|---|---|
| `vial_cnn_model.pth` | PyTorch model checkpoint |
| `model_results.json` | Model evaluation metrics |
| `class_names.json` | Mapping between class IDs and class names |
| `image_statistics.json` | Image statistics used by the pipeline |
| `drift_baseline_stats.json` | Reference statistics for monitoring |
| `models/model/MLmodel` | MLflow model configuration |
| `models/model/python_model.pkl` | Serialized MLflow Python model |
| `models/model/requirements.txt` | Model runtime dependencies |
| `models/model/conda.yaml` | Conda environment specification |
| `models/model/python_env.yaml` | Python environment metadata |
| `models/model/version.json` | Exported model version metadata |

The drift baseline contains reference statistics for image characteristics, class distribution, prediction distribution, confidence and learned feature embeddings. These statistics are used by the serving application's drift-monitoring functionality.

## Model validation

The project uses a dedicated validation process adapted to the exported PyTorch and MLflow model formats.

Validation is implemented in `tests/validate_model.py` and is also exposed through the local composite GitHub Action in `.github/actions/model-validator/`.

The validation process checks:

1. **Artifact integrity:** required checkpoint, metrics, metadata and MLflow files exist and are non-empty.
2. **Checkpoint restoration:** the PyTorch checkpoint can be loaded and the expected CNN architecture can be reconstructed.
3. **Model output:** the restored model produces finite outputs with the expected shape.
4. **Evaluation metrics:** saved accuracy, F1-score, precision, recall and ROC-AUC values are valid.
5. **Drift baseline structure:** the required monitoring sections and 128-dimensional embedding statistics are present.
6. **Exported-model inference:** the MLflow model can process held-out test images and return valid predictions and confidence values.

The validation script also reports held-out accuracy, balanced accuracy, macro F1-score, confusion matrix and classification report.

Technical validation and model performance are reported separately. The current validator does not impose a minimum performance threshold, so a technically valid model can still produce a warning if it predicts only one class.

## Dagger pipeline

The Dagger workflow is implemented in Go in `dagger/main.go`.

It provides the following main operations:

| Operation | Purpose |
|---|---|
| `base` | Creates the Python 3.13 container environment and installs dependencies |
| `train-and-export` | Retrieves data, runs the required tests, trains the CNN and exports the MLflow model and associated artifacts |
| `collect-artifacts` | Collects training artifacts, the MLflow model and held-out test data |
| `validate-model` | Runs the model validation process in the Dagger container |
| `build-model-image` | Builds the Docker serving image using the exported model and drift baseline |
| `publish-model-image` | Publishes the image to GHCR with a commit-specific tag and optional `latest` tag |

The training and export operation has a focused responsibility: it handles the data preparation, testing, model training and export stages. Validation, container image building and publishing are separate operations.

The main pipeline follows this sequence:

```text
Source code
    |
    v
Dagger Python container
    |
    v
DVC pull
    |
    v
Run pytest
    |
    v
Train CNN
    |
    v
Export MLflow model
    |
    v
Collect artifacts and held-out test data
    |
    v
Validate model
    |
    v
Build serving image
    |
    v
Publish image to GHCR
```

The pipeline can be invoked locally or from GitHub Actions. Dagger provides a consistent containerised execution environment in both cases.

### Running Dagger locally

The Dagger CLI and Docker-compatible container runtime must be installed.

From the repository root, run the training and export operation:

```bash
dagger call train-and-export
```

To collect and export generated artifacts locally:

```bash
dagger call collect-artifacts \
  --source=. \
  export --path=./output
```

To build the serving image locally:

```bash
dagger call build-model-image \
  --source=. \
  --generated=./output sync
```

To run the exported model validation:

```bash
dagger call validate-model \
  --source=. \
  --generated=./output \
  --test-data=./output/test-data
```

## GitHub Actions automation

The GitHub Actions workflow is defined in `.github/workflows/mlops.yml`.

It is triggered by:

- Pushes to `main`.
- Pull requests targeting `main`.
- Manual execution through `workflow_dispatch`.

The workflow orchestrates the Dagger pipeline and handles the resulting artifacts and deployment.

The main stages are:

1. Check out the repository.
2. Invoke the Dagger training and export operation.
3. Verify that the expected artifacts have been generated.
4. Upload the exported MLflow model using `actions/upload-artifact`.
5. Upload the training artifacts.
6. Run Dagger model validation.
7. Run the adapted CNN model validator action.
8. Build the serving image for pull requests.
9. Publish the serving image to GHCR on pushes to `main`.
10. Authenticate with Azure and update the Azure Container App.
11. Check the deployed application's health endpoint.

Pull requests run the testing, training, export, validation and serving-image build stages without publishing or deploying a production image.

Pushes to `main` additionally publish a commit-specific image and deploy it to Azure Container Apps.

The image tag includes the Git commit SHA to make deployments traceable to the source revision that produced them.

### GitHub Actions artifacts

The workflow uploads two artifacts:

- `model`: the exported MLflow model directory.
- `training-artifacts`: the generated training and monitoring files.

The model artifact is then used by the project's adapted validation action. This allows the exported model to be checked independently of the training process.

## Model serving and deployment

The serving application is packaged using `docker/Dockerfile.model-serve`.

The image contains:

- The Python serving dependencies.
- The `vial_classifier` application package.
- The exported MLflow model.
- The drift baseline statistics.

The container starts the FastAPI application using Uvicorn on port `5001`.

The deployment specification is located at `infra/azure/app.yaml`. It configures Azure Container Apps with external HTTPS ingress, health probes and container resource settings.

The GitHub Actions workflow publishes the serving image to GHCR and updates the Azure Container App on pushes to `main`.

### Hosted API

The deployed service is available at:

[**https://mlops-itu-jtk.lemonbeach-ed2a2538.norwayeast.azurecontainerapps.io/**](https://mlops-itu-jtk.lemonbeach-ed2a2538.norwayeast.azurecontainerapps.io/)

The main endpoints are:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Checks API and MLflow scoring-server health |
| `/invocations` | POST | Accepts image payloads for model inference |
| `/infer` | POST | Provides the project's direct inference endpoint |
| `/drift` | GET | Returns drift-monitoring results |
| `/version` | GET | Returns model version metadata |
| `/` | GET | Returns service information and endpoint summaries |

The health endpoint returns `{"status": "ok"}` when the API and underlying MLflow scoring server are healthy. During startup, it can return a loading response until the scoring server becomes available.

The inference endpoint accepts image data and returns the model's predictions, confidence values and number of processed samples. Inference requests are logged for subsequent monitoring.

### Drift monitoring

The drift-monitoring component is implemented in `vial_classifier/serving/drift.py`.

It compares recent inference data against the reference statistics generated during training. The system uses the stored inference records and the drift baseline to calculate monitoring results over a configurable time window.

This supports monitoring of changes in:

- Image statistics.
- Prediction distribution.
- Model confidence.
- Learned feature embeddings.

The `/drift` endpoint exposes the resulting model and data drift information.

The monitoring design uses a default seven-day window and configurable statistical thresholds defined in `vial_classifier/config.py`.

## Local development

### Requirements

- Python 3.13
- Git
- DVC
- Dagger
- Docker-compatible container runtime

For deployment and image publishing, access to the relevant GitHub and Azure resources is also required.

### 1. Clone the repository

```bash
git clone https://github.com/0neal264/itu-mlops-project.git
cd itu-mlops-project
```

### 2. Create a Python environment

```bash
python3.13 -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

For training and data processing:

```bash
pip install -r notebooks/requirements.txt
```

For the serving and pipeline environment:

```bash
pip install -r docker/requirements.txt
pip install -r requirements-dev.txt
```

### 4. Configure data access

DVC must be configured to access the project's remote object store. Ensure the appropriate credentials and remote configuration are available before retrieving the dataset.

Retrieve the data:

```bash
dvc pull
```

The raw dataset is not stored as ordinary source files in Git. Its metadata and DVC references are tracked in the repository.

### 5. Run the automated tests

```bash
python -m pytest -v tests
```

### 6. Run model training and export

```bash
dagger call train-and-export
```

The generated files are written to the configured artifact and model directories.

### 7. Validate the model

```bash
python tests/validate_model.py
```

For the complete reproducible pipeline, use the Dagger operations documented above. They run the data retrieval, tests, training, export and validation steps inside the configured container environment.

## Configuration

Project-wide settings are maintained in `vial_classifier/config.py`.

This includes:

- Project and data paths.
- Image input size and normalisation.
- Training and evaluation parameters.
- Class names and classification threshold.
- Train, validation and test proportions.
- MLflow tracking configuration.
- Artifact and model export paths.
- API and scoring-server ports.
- Drift-monitoring settings.

Packaging and code-quality settings are maintained in `pyproject.toml`.

## Reproducibility and version control

Git tracks the source code, configuration, documentation, tests, Dagger implementation and GitHub workflow.

DVC manages references to the dataset and enables retrieval from remote object storage.

MLflow records training experiments and stores model information.

Generated artifacts are exported by the pipeline and uploaded to GitHub Actions as workflow artifacts. Serving images are versioned using the source commit SHA when published to GHCR.

The repository retains its Git history so that changes to the codebase and project development can be inspected.

## Deployment setup

The Azure deployment requires:

- An Azure Container Apps environment.
- A resource group and subscription.
- A GHCR image containing the serving application.
- GitHub Actions secrets configured for Azure authentication.

The workflow uses the `AZURE_CREDENTIALS` repository secret for Azure login. The Azure resource group and Container App name are configured in the workflow.

The initial infrastructure is described in `infra/azure/app.yaml`. Additional setup notes are available in `az_setup.md`.

The GHCR package must be accessible to Azure Container Apps, either through public package visibility or an appropriately configured registry authentication setup.

## Limitations and future improvements

The current implementation provides an automated training, validation, packaging, deployment and monitoring workflow. There are several areas that could be extended:

- Introduce explicit minimum model-performance thresholds into the validation gate.
- Persist inference logs and monitoring history outside the container filesystem.
- Add automated alerts when drift exceeds configured thresholds.
- Extend deployment checks with prediction-level smoke tests.
- Improve monitoring dashboards and historical comparisons.
- Add more extensive automated tests for edge cases and malformed image payloads.

These are potential improvements rather than claims about functionality currently implemented.

## Team

**Group members**

- Laura Tiago
- Nicolai Alonso
- O’Neal Okutu
- Aryan Anvekar

## Repository

Source code and full Git history:

[https://github.com/0neal264/itu-mlops-project](https://github.com/0neal264/itu-mlops-project)
