import os
import sys
from dataclasses import dataclass
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, roc_auc_score
)

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object, evaluate_models


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Split training and test input data")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            models = {
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "Decision Tree": DecisionTreeClassifier(),
                "Random Forest": RandomForestClassifier(),
                "Gradient Boosting": GradientBoostingClassifier(),
                "XGBClassifier": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
                "AdaBoost Classifier": AdaBoostClassifier(),
                "KNeighbors Classifier": KNeighborsClassifier(),
            }

            params = {
                "Logistic Regression": {
                    'C': [0.01, 0.1, 1, 10],
                },
                "Decision Tree": {
                    'criterion': ['gini', 'entropy'],
                    'max_depth': [None, 5, 10],
                },
                "Random Forest": {
                    'n_estimators': [64, 128, 256],
                    'max_depth': [None, 10, 20],
                },
                "Gradient Boosting": {
                    'learning_rate': [0.05, 0.1],
                    'n_estimators': [64, 128],
                    'subsample': [0.8, 0.9],
                },
                "XGBClassifier": {
                    'learning_rate': [0.05, 0.1],
                    'n_estimators': [64, 128],
                },
                "AdaBoost Classifier": {
                    'learning_rate': [0.1, 0.5, 1.0],
                    'n_estimators': [32, 64, 128],
                },
                "KNeighbors Classifier": {
                    'n_neighbors': [3, 5, 7],
                    'weights': ['uniform', 'distance'],
                },
            }

            model_report: dict = evaluate_models(
                X_train=X_train, y_train=y_train,
                X_test=X_test, y_test=y_test,
                models=models, param=params
            )

            # Get best model score (F1)
            best_model_score = max(sorted(model_report.values()))

            # Get best model name
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            best_model = models[best_model_name]

            if best_model_score < 0.5:
                raise CustomException("No best model found with acceptable F1 score")

            logging.info(f"Best model: {best_model_name} with F1={best_model_score:.4f}")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            predicted = best_model.predict(X_test)
            f1 = f1_score(y_test, predicted)
            roc_auc = roc_auc_score(y_test, best_model.predict_proba(X_test)[:, 1])

            logging.info(f"\n{classification_report(y_test, predicted)}")
            logging.info(f"Confusion Matrix:\n{confusion_matrix(y_test, predicted)}")
            logging.info(f"ROC-AUC Score: {roc_auc:.4f}")

            return {
                "best_model": best_model_name,
                "f1_score": round(f1, 4),
                "roc_auc_score": round(roc_auc, 4),
            }

        except Exception as e:
            raise CustomException(e, sys)
