# FastAPI Iris ML API

## Project Purpose and Features

This project demonstrates a simple Machine Learning (ML) API built with FastAPI, serving predictions from an Iris classification model. The model is trained using scikit-learn and persisted using `joblib`. This project showcases best practices for MLOps and API development, including:

- **ML Model Training:** A logistic regression model trained on the classic Iris dataset.
- **Model Persistence:** Trained model saved using `joblib` for efficient loading.
- **FastAPI Integration:** A robust and high-performance API built with FastAPI for serving model predictions.
- **Structured Project Layout:** Organized codebase for clarity and maintainability.
- **Containerization Readiness:** Designed with deployment in mind (though Dockerfile is not included in this version, the structure supports it).

## Installation and Setup

To set up and run this project locally, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/fastAPI-iris-ml-api.git
    cd fastAPI-iris-ml-api
    ```

2.  **Create and activate a virtual environment:**
    It's highly recommended to use a virtual environment to manage dependencies.
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage Instructions

### 1. Train the ML Model

First, you need to train the Iris classification model. This script will train the model and save it to the `models/` directory.

```bash
python src/iris_ml_analysis.py
```

### 2. Run the FastAPI Application

Once the model is trained, you can start the FastAPI application:

```bash
uvicorn src.main:app --reload
```

The API will be accessible at `http://127.0.0.1:8000`.

### 3. Test the API

You can access the interactive API documentation (Swagger UI) at `http://127.0.0.1:8000/docs`.

To make a prediction, send a POST request to the `/predict` endpoint with the Iris features.

**Example using `curl`:**

```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

**Example Response:**

```json
{"prediction": 0, "class_name": "setosa"}
```

## Onboarding Guidance for New Developers

Welcome to the project! Here's how to get started and contribute:

-   **Project Structure:**
    -   `src/`: Contains all source code, including the ML training script (`iris_ml_analysis.py`) and the FastAPI application (`main.py`).
    -   `models/`: Stores the trained machine learning models (e.g., `logreg.joblib`).
    -   `.venv/`: The Python virtual environment for managing dependencies.
    -   `README.md`: This file, providing an overview and instructions.
    -   `requirements.txt`: Lists all Python dependencies.

-   **Key Files:**
    -   `src/iris_ml_analysis.py`: Script for training and saving the Iris classification model.
    -   `src/main.py`: The main FastAPI application, defining API endpoints and loading the model.

-   **Development Workflow:**
    1.  Ensure your virtual environment is activated (`source .venv/bin/activate`).
    2.  Run `python src/iris_ml_analysis.py` to train the model.
    3.  Run `uvicorn src.main:app --reload` to start the API server.
    4.  Make changes, test them, and ensure all tests pass (if tests were implemented).

## Technical Stack and Architecture Overview

### Tech Stack

-   **Python:** Core programming language.
-   **FastAPI:** High-performance web framework for building APIs.
-   **Scikit-learn:** Machine learning library for model training.
-   **Joblib:** Library for persisting Python objects (models).
-   **Uvicorn:** ASGI server for running FastAPI applications.
-   **Virtual Environments:** For dependency management.

### Architecture

The project follows a simple, yet effective, architecture for serving ML models:

1.  **Model Training (`src/iris_ml_analysis.py`):**
    -   Loads the Iris dataset.
    -   Trains a Logistic Regression model.
    -   Saves the trained model to `models/logreg.joblib`.

2.  **FastAPI Application (`src/main.py`):**
    -   Loads the pre-trained `logreg.joblib` model at startup.
    -   Defines a `/predict` endpoint that accepts Iris features as input.
    -   Uses the loaded model to make predictions.
    -   Returns the prediction and corresponding class name.

This separation of concerns allows for independent development and deployment of the model training pipeline and the serving API.

## Highlights of Your Expertise

This project demonstrates my proficiency in:

-   **Machine Learning Engineering:** End-to-end model training, persistence, and integration into a production-ready API.
-   **API Development:** Building efficient and well-documented RESTful APIs using FastAPI.
-   **Python Development:** Writing clean, modular, and maintainable Python code.
-   **MLOps Principles:** Understanding of model lifecycle, environment management (virtual environments), and structured project layout for deployability.
-   **Problem Solving:** Successfully setting up a development environment and resolving dependency issues.

## Future Improvements

-   **Dockerization:** Add a `Dockerfile` for easy containerization and deployment.
-   **CI/CD Pipeline:** Implement a CI/CD pipeline for automated testing and deployment.
-   **Model Versioning:** Integrate with MLflow or DVC for model versioning and experiment tracking.
-   **Data Validation:** Implement Pydantic models for input validation at the API level.
-   **Error Handling:** More comprehensive error handling and logging.
-   **Asynchronous Operations:** Explore asynchronous model loading or prediction if performance becomes a bottleneck.
-   **Unit and Integration Tests:** Add tests for the model training and API endpoints.