# AI-Powered Sign Language Translation with Context Awareness

An HCI & Computer Graphics end-semester project that translates recognized sign language gestures into text using computer vision and adds context to build meaningful sentences. The application supports webcam input, sentence construction, and text-to-speech output.

**Pipeline:** Webcam → MediaPipe Vision → Sign Recognition → Context Engine → GUI → Speech Output

## Features

- Real-time webcam input and hand/pose landmark detection.
- Recognition of 20 sign classes.
- Context-aware sentence construction.
- Undo, Clear, Finish, and History controls.
- Text-to-speech output.
- Browser-based graphical interface.

## Requirements

- Python 3.11 recommended.
- Webcam.
- Windows, macOS, or Linux (Windows recommended for the team's tested setup).
- Git.

## Installation

### 1. Clone the repository

```bash
git clone -b dev https://github.com/rabiausmanshk/sign-language-translator.git
cd sign-language-translator
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For additional model-development tools, install:

```bash
pip install -r requirements-ml.txt
```

## Model Setup (Required for Real-Time Recognition)

The trained classifier and its metadata are not included in the Git repository.

Obtain these two files from the project team:

- `best_model.joblib`
- `model_metadata.json`

Place them in this exact directory:

```text
outputs/
└── baseline_experiment/
    ├── best_model.joblib
    └── model_metadata.json
```

Create the directory if it does not exist.

**Important:** The application cannot perform real-time sign recognition without both files. The model must match the project's vocabulary and feature format.

## Run the Application

From the project root, activate your virtual environment and run:

```bash
uvicorn app.main:app --reload
```

Open the following address in your browser:

http://127.0.0.1:8000

Allow webcam access when prompted.

## Run Tests

Run the context engine tests:

```bash
python -m pytest context/tests/test_acceptance.py -v
```

Run the application tests:

```bash
python -m pytest app/tests -v
```

The project team verified **75 passing tests** across these two test suites.

## Project Structure

```text
sign-language-translator/
├── app/          # FastAPI backend and web interface
├── common/       # Shared vocabulary and contracts
├── context/      # Context-aware sentence construction
├── vision/       # Landmark extraction and recognition
├── data/         # Dataset directories (not committed)
├── outputs/      # Model and experiment outputs (not committed)
├── scripts/      # Dataset preparation utilities
├── docs/         # Project documentation
├── requirements.txt
└── requirements-ml.txt
```

## Important Notes and Limitations

- The current recognition model supports 20 sign classes.
- Recognition confidence and accuracy can vary depending on signing speed, hand visibility, camera positioning, and lighting.
- The system is a semester-project prototype, not a production-ready sign language interpreter.
- Dataset files, personal recordings, model artifacts, and environment files are excluded from Git.

## Team Workflow

- Do not push directly to `main`.
- Work on feature branches and submit Pull Requests into `dev`.
- Request at least one reviewer.
- Coordinate before editing shared files.
- Never commit datasets, personal recordings, virtual environments, or `.env` files.

---

**HCI & Computer Graphics — End-Semester Project**