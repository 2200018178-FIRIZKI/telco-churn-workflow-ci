# Telco Customer Churn Prediction - Workflow CI/CD

[![Deploy and Train](https://github.com/2200018178-FIRIZKI/telco-churn-workflow-ci/actions/workflows/deploy.yml/badge.svg)](https://github.com/2200018178-FIRIZKI/telco-churn-workflow-ci/actions/workflows/deploy.yml)

## 📋 Project Overview

This repository contains a complete MLOps pipeline for predicting customer churn in the telecommunications industry. The project implements automated CI/CD workflows, comprehensive model training, and evaluation pipelines.

**Author:** SHAH FIRIZKI AZMI  
**Repository:** [telco-churn-workflow-ci](https://github.com/2200018178-FIRIZKI/telco-churn-workflow-ci)  
**Purpose:** SMSML Submission - Kriteria 3 (Public GitHub Repository)

## 🎯 Features

- ✅ **Automated Data Preprocessing** - Clean and prepare raw telco data
- ✅ **Model Training Pipeline** - Multiple ML algorithms with hyperparameter tuning
- ✅ **Comprehensive Evaluation** - Detailed performance metrics and visualizations
- ✅ **MLflow Integration** - Experiment tracking and model versioning
- ✅ **CI/CD Workflows** - Automated testing and deployment
- ✅ **Docker Support** - Containerized deployment
- ✅ **Public Repository** - Open source accessibility

## 🏗️ Repository Structure

```
telco-churn-workflow-ci/
├── .workflow/
│   └── deploy.yml              # GitHub Actions CI/CD pipeline
├── MLProject/
│   └── MLproject               # MLflow project configuration
├── data/
│   ├── raw/                    # Raw dataset storage
│   └── preprocessed/           # Processed datasets
├── models/                     # Trained model artifacts
├── preprocessing/              # Preprocessing artifacts
├── evaluation/                 # Evaluation results
├── train.py                    # Model training script
├── preprocess.py               # Data preprocessing script
├── evaluate.py                 # Model evaluation script
├── conda.yaml                  # Conda environment specification
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

## 🚀 Quick Start

### 1. Clone Repository

```bash
git clone https://github.com/2200018178-FIRIZKI/telco-churn-workflow-ci.git
cd telco-churn-workflow-ci
```

### 2. Setup Environment

```bash
# Using conda (recommended)
conda env create -f conda.yaml
conda activate telco-churn-env

# Or using pip
pip install -r requirements.txt
```

### 3. Run MLflow Project

```bash
# Full pipeline
mlflow run . -P data_path=data/WA_Fn-UseC_-Telco-Customer-Churn.csv

# Individual components
mlflow run . -e preprocessing
mlflow run . -e main
mlflow run . -e evaluate
```

### 4. Manual Execution

```bash
# Step 1: Preprocess data
python preprocess.py --input-path data/WA_Fn-UseC_-Telco-Customer-Churn.csv

# Step 2: Train model
python train.py --data-path data/preprocessed/telco_churn_preprocessing.csv

# Step 3: Evaluate model
python evaluate.py --model-path models/model.pkl
```

## 📊 Dataset Information

**Dataset:** Telco Customer Churn  
**Source:** IBM Watson Analytics  
**Size:** ~7,000 customers  
**Features:** 20 features including customer demographics, services, and account information  
**Target:** Binary classification (Churn: Yes/No)

### Preprocessing Steps

1. ✅ Remove customerID column (not predictive)
2. ✅ Convert TotalCharges to integer type
3. ✅ Handle missing values and data inconsistencies
4. ✅ Encode categorical features using LabelEncoder
5. ✅ Scale numerical features using StandardScaler
6. ✅ Ensure exact template compliance

## 🤖 Model Training

### Supported Models

- **RandomForest** (Default) - Ensemble learning with decision trees
- **XGBoost** - Gradient boosting framework
- **LightGBM** - Fast gradient boosting

### Training Parameters

```python
{
    "model_type": "RandomForest",
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42,
    "test_size": 0.2
}
```

### MLflow Tracking

- **Experiment Name:** telco-churn-workflow-ci
- **Metrics:** Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Artifacts:** Model files, preprocessing artifacts, evaluation results
- **Parameters:** All hyperparameters and configuration settings

## 📈 Model Performance

Latest model performance metrics:

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.7999 |
| Precision | 0.6575 |
| Recall    | 0.5134 |
| F1-Score  | 0.5766 |
| ROC-AUC   | 0.7084 |

## 🔄 CI/CD Pipeline

### GitHub Actions Workflow

The repository includes automated CI/CD pipeline (`.workflow/deploy.yml`) that:

1. **Testing Phase:**
   - Tests multiple Python versions (3.8, 3.9, 3.10)
   - Runs preprocessing validation
   - Executes model training
   - Performs model evaluation

2. **Deployment Phase:**
   - Deploys successful models to MLflow
   - Updates model registry
   - Sends deployment notifications

### Workflow Triggers

- **Push to main/develop branches**
- **Pull requests to main**
- **Manual workflow dispatch**

## 📁 Output Artifacts

### Preprocessing Artifacts
- `preprocessing/label_encoders.pkl` - Categorical feature encoders
- `preprocessing/scaler.pkl` - Feature scaling transformer
- `preprocessing/feature_names.pkl` - Feature name mapping
- `preprocessing/preprocessing_config.pkl` - Complete configuration

### Model Artifacts
- `models/model.pkl` - Trained model file
- `models/scaler.pkl` - Copy of feature scaler
- `models/metrics.json` - Training metrics

### Evaluation Artifacts
- `evaluation/evaluation_metrics.json` - Comprehensive metrics
- `evaluation/evaluation_report.txt` - Detailed performance report
- `evaluation/evaluation_dashboard.png` - Visual performance dashboard

## 🛠️ Development

### Adding New Models

1. Modify `train.py` to include new model type
2. Update `conda.yaml` with new dependencies
3. Add model-specific parameters to `MLproject`
4. Test with `mlflow run` command

### Extending Pipeline

1. Create new entry points in `MLproject`
2. Implement corresponding Python scripts
3. Update CI/CD workflow if needed
4. Document changes in README

## 📋 Requirements

### System Requirements
- Python 3.8+
- MLflow 2.19.0+
- 4GB+ RAM for training
- 1GB+ disk space for artifacts

### Python Dependencies
```
mlflow==2.19.0
scikit-learn==1.3.0
pandas==2.0.3
numpy==1.24.3
matplotlib==3.7.1
seaborn==0.12.2
joblib==1.3.1
dagshub==0.3.20
```

## 🔗 Related Links

- **MLflow Tracking UI:** http://localhost:5000
- **DagsHub Repository:** https://dagshub.com/2200018178-FIRIZKI/telco-churn-advanced
- **GitHub Actions:** https://github.com/2200018178-FIRIZKI/telco-churn-workflow-ci/actions

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📞 Contact

**SHAH FIRIZKI AZMI**  
- GitHub: [@2200018178-FIRIZKI](https://github.com/2200018178-FIRIZKI)
- Email: 2200018178@webmail.uad.ac.id

## 🏆 SMSML Compliance

This repository fulfills **Kriteria 3** requirements:

✅ **Public GitHub Repository** - Accessible to public  
✅ **Proper Structure** - .workflow and MLProject folders  
✅ **Complete Documentation** - Comprehensive README  
✅ **CI/CD Pipeline** - Automated workflows  
✅ **MLflow Integration** - Project configuration  
✅ **Reproducible Setup** - Environment files  

---

*Last Updated: September 18, 2025*