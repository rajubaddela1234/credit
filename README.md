# 💳 Credit Card Fraud Detection — End-to-End ML Project with AWS CI/CD

An end-to-end Machine Learning project for detecting credit card fraud, built with the same architecture as the Student Performance project, adapted for a binary classification problem on the classic Kaggle Credit Card Fraud dataset.

---

## 📁 Project Structure

```
creditcard-fraud-detection/
├── .github/
│   └── workflows/
│       └── main.yaml          # GitHub Actions CI/CD pipeline
├── artifacts/                 # Saved model, preprocessor, train/test CSVs
├── notebook/
│   └── data/
│       └── creditcard.csv     # Raw dataset
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   ├── pipeline/
│   │   └── predict_pipeline.py
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
├── templates/
│   ├── index.html
│   └── home.html
├── app.py                     # Flask application
├── Dockerfile
├── requirements.txt
├── setup.py
└── README.md
```

---

## 🔬 Dataset

The dataset contains **284,807 credit card transactions** made by European cardholders in September 2013.

- Features `V1` through `V28`: PCA-transformed components (anonymized)
- `Time`: Seconds elapsed since the first transaction
- `Amount`: Transaction amount
- `Class`: `1` = Fraud, `0` = Legitimate  
- **Class imbalance**: only ~0.17% of transactions are fraudulent → handled with **SMOTE**

---

## 🤖 ML Pipeline

| Step | Detail |
|------|--------|
| **Data Ingestion** | Reads CSV, stratified train/test split (80/20) |
| **Data Transformation** | StandardScaler on Time & Amount + V1-V28; SMOTE oversampling on training set |
| **Model Training** | GridSearchCV over 7 classifiers; selects best by F1-score |
| **Prediction** | Flask web app with form input → live prediction |

### Models evaluated
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBClassifier
- AdaBoost Classifier
- KNeighbors Classifier

---

## 🚀 Running Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Place creditcard.csv in notebook/data/
# Then train the model:
python src/components/data_ingestion.py

# Start the Flask app
python app.py
# Visit http://localhost:8080
```

---

## 🐳 Docker

```bash
docker build -t creditcard-fraud-detection .
docker run -p 8080:8080 creditcard-fraud-detection
```

---

## ☁️ AWS CI/CD Pipeline

### GitHub Actions workflow (`.github/workflows/main.yaml`):
1. **CI** — Lint & test on every push to `main`
2. **CD (Build)** — Build Docker image and push to Amazon ECR
3. **CD (Deploy)** — Pull from ECR and run on self-hosted EC2 runner

### AWS Setup

#### EC2 Docker Setup
```bash
sudo apt-get update -y
sudo apt-get upgrade -y
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker ubuntu
newgrp docker
```

#### GitHub Secrets Required
| Secret | Value |
|--------|-------|
| `AWS_ACCESS_KEY_ID` | Your IAM user key |
| `AWS_SECRET_ACCESS_KEY` | Your IAM user secret |
| `AWS_REGION` | e.g. `us-east-1` |
| `AWS_ECR_LOGIN_URI` | e.g. `123456789.dkr.ecr.us-east-1.amazonaws.com` |
| `ECR_REPOSITORY_NAME` | e.g. `creditcard-fraud-detection` |

---

## 📊 Results

After training, the best model is saved to `artifacts/model.pkl`. Evaluation metrics (F1, ROC-AUC, confusion matrix) are logged to `logs/`.
