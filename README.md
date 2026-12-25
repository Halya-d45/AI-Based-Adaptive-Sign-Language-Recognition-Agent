# AI-Based Adaptive Sign Language Recognition Agent

A college mini-project that recognizes **Indian Sign Language (ISL)** alphabet gestures (**A–Z**) from a webcam feed and converts them into **text and speech**.

## Dataset

The existing dataset is stored locally in `dataset/` and contains approximately **26,003 JPG images** organized across:

```text
dataset/
├── Letters/
├── Training/       # A/ to Z/
├── Testing/        # A/ to Z/
└── Validation/     # A/ to Z/
```

## Technology Stack

- **Language:** Python 3.12
- **Computer Vision & Landmarks:** OpenCV, MediaPipe
- **Data Processing & Visualization:** NumPy, Pandas, Matplotlib
- **Machine Learning:** Scikit-learn
- **Web Stack (Planned):** Flask (backend), React (frontend)

## Project Structure

```text
AI_Sign_Language_Agent/
├── dataset/                    # Existing ISL dataset (preserved as-is)
├── src/
│   ├── data/                   # Dataset loading and inspection utilities
│   ├── preprocessing/          # Landmark/feature preprocessing
│   ├── detection/              # Real-time webcam & hand landmark detection
│   ├── models/                 # Model definition, training, and evaluation
│   ├── agent/                  # Adaptive recognition, text & speech logic
│   └── utils/                  # Shared helper functions
├── outputs/
│   ├── landmarks/              # Extracted hand landmark datasets
│   ├── trained_models/         # Saved trained models
│   └── reports/                # Evaluation metrics, plots, and reports
├── notebooks/                  # Exploratory notebooks
├── tests/                      # Unit and integration tests
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
└── .gitignore                  # Git exclusion rules
```

## Getting Started

1. Create and activate a virtual environment (Python 3.12):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

## Status

Initial project scaffolding complete. Dataset loading, preprocessing, landmark extraction, and model training will be added in subsequent steps.
