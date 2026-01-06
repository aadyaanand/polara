# POLARA-Q: Quantum-Enhanced Breast Cancer Detection

## Scientific Problem

Early-stage breast cancer detection remains a critical challenge in oncology. Current diagnostic methods often rely on invasive procedures (biopsies) or imaging techniques that may not detect early-stage malignancies. This project investigates whether quantum machine learning can improve the accuracy of early-stage breast cancer detection using noninvasive blood-based biomarkers.

### Research Question

Can quantum-enhanced machine learning models outperform classical machine learning approaches in classifying breast cancer vs. healthy samples using gene expression and microRNA (miRNA) data from peripheral blood?

## Datasets

This project uses publicly available, de-identified gene expression datasets from the Gene Expression Omnibus (GEO):

- **GSE27562**: Gene expression profiles from blood samples
- **GSE15852**: Microarray data for breast cancer classification
- **GSE31192**: Additional validation dataset

All datasets are:
- Publicly available and de-identified
- Tabular format (samples × features)
- Binary classification task (breast cancer vs. healthy)
- High-dimensional (hundreds to thousands of features)
- Small-to-moderate sample size (typical for biomedical datasets)

## Methodology

### Classical vs. Quantum Comparison

The project implements a hybrid classical–quantum machine learning pipeline that:

1. **Preprocesses** raw gene expression and miRNA data
2. **Trains classical models** (e.g., XGBoost, Random Forest, SVM) as baselines
3. **Trains quantum-enhanced models** using quantum kernels or variational quantum circuits
4. **Compares performance** using identical datasets and evaluation metrics

### Classical Models

- XGBoost
- Random Forest
- Support Vector Machine (SVM)
- Logistic Regression

### Quantum Models

- Quantum kernel methods (Qiskit/PennyLane)
- Variational Quantum Classifiers (VQC)
- Quantum feature maps (ZZFeatureMap, etc.)

**Note**: Quantum models will be run on simulators due to computational constraints.

## Evaluation Metrics

All models are evaluated using:

- **Area Under the ROC Curve (AUC-ROC)**: Primary metric for binary classification
- **Accuracy**: Overall classification accuracy
- **Precision**: Positive predictive value
- **Recall (Sensitivity)**: True positive rate
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification breakdown

Models are compared using:
- Cross-validation (k-fold)
- Train/test splits with stratification
- Statistical significance testing (if applicable)

## Project Structure

```
POLARA-Q/
│
├── data/
│   ├── raw/          # Original GEO datasets
│   └── cleaned/      # Preprocessed data ready for modeling
│
├── src/
│   ├── preprocessing.py      # Data cleaning and feature engineering
│   ├── classical_model.py    # Classical ML model implementations
│   ├── quantum_model.py      # Quantum ML model implementations
│   └── evaluation.py         # Evaluation metrics and comparison
│
├── notebooks/
│   └── exploratory_analysis.ipynb  # Data exploration and visualization
│
├── app/
│   └── app.py        # Deployment interface (optional)
│
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

## Installation

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Data Preprocessing
```python
from src.preprocessing import preprocess_geo_data
# Process raw GEO datasets
```

### Classical Model Training
```python
from src.classical_model import train_xgboost
# Train classical baseline models
```

### Quantum Model Training
```python
from src.quantum_model import train_quantum_classifier
# Train quantum-enhanced models
```

### Evaluation
```python
from src.evaluation import compare_models
# Compare classical vs. quantum performance
```

## Research Goals

1. **Scientific**: Determine if quantum ML provides advantages for high-dimensional biomedical classification
2. **Technical**: Build a reproducible research pipeline for quantum-classical ML comparison
3. **Practical**: Contribute to early cancer detection methodology

## Constraints & Limitations

- All work is computational only (no wet lab experiments)
- Quantum models run on simulators (no quantum hardware access)
- Dataset size is limited by available GEO data
- High-dimensional, small-sample regime typical of biomedical data

## Future Work

- Integration with real quantum hardware (IBM Quantum, etc.)
- Additional feature engineering techniques
- Ensemble methods combining classical and quantum models
- Extension to multi-class classification

## License

Research project - see LICENSE file for details.

## Contact

For questions or collaborations, please open an issue or contact the research team.
