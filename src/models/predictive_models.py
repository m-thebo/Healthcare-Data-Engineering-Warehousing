"""
Predictive Models for Doctor Performance and Hospital Operations
Implements Logistic Regression, XGBoost, and other ML models
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, accuracy_score
)
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import sys
import warnings

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.config import *


class DoctorPerformancePredictor:
    """Predict doctor performance and treatment outcomes"""

    def __init__(self, data_dir=PROCESSED_DATA_DIR):
        self.data_dir = data_dir
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.feature_importance = {}

    def load_and_prepare_data(self):
        """Load and prepare data for modeling"""
        print("Loading data for modeling...")

        # Load star schema
        self.dim_doctor = pd.read_csv(os.path.join(self.data_dir, 'dim_doctor.csv'))
        self.dim_patient = pd.read_csv(os.path.join(self.data_dir, 'dim_patient.csv'))
        self.dim_appointment = pd.read_csv(os.path.join(self.data_dir, 'dim_appointment.csv'))
        self.dim_treatment = pd.read_csv(os.path.join(self.data_dir, 'dim_treatment.csv'))
        self.dim_feedback = pd.read_csv(os.path.join(self.data_dir, 'dim_feedback.csv'))
        self.fact = pd.read_csv(os.path.join(self.data_dir, 'fact_doctor_performance.csv'))

        # Create modeling dataset
        df = self.fact.copy()

        # Merge with dimensions
        df = df.merge(
            self.dim_doctor[['doctor_id', 'specialty', 'years_experience']],
            on='doctor_id', how='left'
        )
        df = df.merge(
            self.dim_patient[['patient_id', 'age', 'gender']],
            on='patient_id', how='left'
        )
        df = df.merge(
            self.dim_appointment[['appointment_id', 'diagnosis', 'status']],
            on='appointment_id', how='left'
        )

        # Filter only completed appointments
        df = df[df['status'] == 'Completed'].copy()

        # Parse dates
        df['date_id'] = pd.to_datetime(df['date_id'])
        df['day_of_week'] = df['date_id'].dt.dayofweek
        df['month'] = df['date_id'].dt.month
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

        self.modeling_df = df
        print(f"[OK] Prepared {len(df)} records for modeling")
        return df

    def prepare_features_target(self, target_column, feature_columns):
        """Prepare features and target for modeling"""
        df = self.modeling_df.copy()

        # Drop rows with missing target
        df = df.dropna(subset=[target_column])

        # Separate features and target
        y = df[target_column]
        X = df[feature_columns].copy()

        # Handle missing values in features
        for col in X.columns:
            if X[col].dtype in ['float64', 'int64']:
                X[col].fillna(X[col].median(), inplace=True)
            else:
                X[col].fillna(X[col].mode()[0] if len(X[col].mode()) > 0 else 'Unknown', inplace=True)

        # Encode categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.encoders[f'{target_column}_{col}'] = le

        return X, y

    def train_treatment_success_model(self):
        """Model 1: Predict treatment success"""
        print("\n" + "="*60)
        print("MODEL 1: TREATMENT SUCCESS PREDICTION")
        print("="*60)

        feature_columns = [
            'wait_time_minutes', 'appointment_duration_minutes',
            'specialty', 'years_experience', 'age', 'gender',
            'diagnosis', 'day_of_week', 'month', 'is_weekend'
        ]

        X, y = self.prepare_features_target('treatment_success', feature_columns)

        # Convert to binary (1 for success, 0 for failure)
        y = y.fillna(0).astype(int)

        print(f"\nDataset: {len(X)} samples")
        print(f"Success rate: {y.mean():.2%}")
        print(f"Features: {len(feature_columns)}")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers['treatment_success'] = scaler

        # Train Logistic Regression
        print("\nTraining Logistic Regression...")
        lr_model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000, class_weight='balanced')
        lr_model.fit(X_train_scaled, y_train)

        # Predictions
        y_pred_lr = lr_model.predict(X_test_scaled)
        y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

        # Evaluation
        print("\nLogistic Regression Results:")
        print(f"Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")
        print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba_lr):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred_lr))

        # Train XGBoost
        print("\nTraining XGBoost...")
        xgb_model = xgb.XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            use_label_encoder=False
        )
        xgb_model.fit(X_train, y_train)

        # Predictions
        y_pred_xgb = xgb_model.predict(X_test)
        y_pred_proba_xgb = xgb_model.predict_proba(X_test)[:, 1]

        # Evaluation
        print("\nXGBoost Results:")
        print(f"Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")
        print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba_xgb):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred_xgb))

        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': xgb_model.feature_importances_
        }).sort_values('importance', ascending=False)
        print("\nTop 10 Important Features:")
        print(feature_importance.head(10))

        # Save models
        self.models['treatment_success_lr'] = lr_model
        self.models['treatment_success_xgb'] = xgb_model
        self.feature_importance['treatment_success'] = feature_importance

        # Plot ROC curve
        self._plot_roc_curve(y_test, y_pred_proba_lr, y_pred_proba_xgb,
                            'treatment_success_roc_curve.png')

        return {
            'lr_model': lr_model,
            'xgb_model': xgb_model,
            'lr_auc': roc_auc_score(y_test, y_pred_proba_lr),
            'xgb_auc': roc_auc_score(y_test, y_pred_proba_xgb),
            'feature_importance': feature_importance
        }

    def train_high_satisfaction_model(self):
        """Model 2: Predict high patient satisfaction (>= 4.0)"""
        print("\n" + "="*60)
        print("MODEL 2: HIGH SATISFACTION PREDICTION")
        print("="*60)

        # Create binary target
        df = self.modeling_df.copy()
        df = df.dropna(subset=['satisfaction_score'])
        df['high_satisfaction'] = (df['satisfaction_score'] >= 4.0).astype(int)

        feature_columns = [
            'wait_time_minutes', 'appointment_duration_minutes',
            'specialty', 'years_experience', 'treatment_success',
            'has_complications', 'age', 'diagnosis'
        ]

        # Prepare data
        X = df[feature_columns].copy()
        y = df['high_satisfaction']

        # Handle missing values
        for col in X.columns:
            if X[col].dtype in ['float64', 'int64']:
                X[col].fillna(X[col].median(), inplace=True)
            else:
                X[col].fillna(X[col].mode()[0] if len(X[col].mode()) > 0 else 'Unknown', inplace=True)

        # Encode categorical
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

        print(f"\nDataset: {len(X)} samples")
        print(f"High satisfaction rate: {y.mean():.2%}")

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )

        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Train XGBoost
        print("\nTraining XGBoost...")
        xgb_model = xgb.XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            use_label_encoder=False,
            scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1])  # Handle imbalance
        )
        xgb_model.fit(X_train, y_train)

        # Predictions
        y_pred = xgb_model.predict(X_test)
        y_pred_proba = xgb_model.predict_proba(X_test)[:, 1]

        # Evaluation
        print("\nXGBoost Results:")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        # Save model
        self.models['high_satisfaction_xgb'] = xgb_model

        return {
            'model': xgb_model,
            'auc': roc_auc_score(y_test, y_pred_proba)
        }

    def train_doctor_performance_classifier(self):
        """Model 3: Classify doctors as high/low performers"""
        print("\n" + "="*60)
        print("MODEL 3: DOCTOR PERFORMANCE CLASSIFICATION")
        print("="*60)

        df = self.modeling_df.copy()

        # Calculate doctor-level metrics
        doctor_metrics = df.groupby('doctor_id').agg({
            'treatment_success': lambda x: x.fillna(0).mean(),
            'satisfaction_score': lambda x: x.dropna().mean(),
            'wait_time_minutes': 'mean',
            'has_complications': lambda x: x.fillna(0).mean(),
            'appointment_id': 'count'
        }).reset_index()

        doctor_metrics.columns = [
            'doctor_id', 'success_rate', 'avg_satisfaction', 'avg_wait_time',
            'complication_rate', 'num_appointments'
        ]

        # Filter doctors with minimum appointments
        doctor_metrics = doctor_metrics[doctor_metrics['num_appointments'] >= 30]

        # Add doctor features
        doctor_metrics = doctor_metrics.merge(
            self.dim_doctor[['doctor_id', 'specialty', 'years_experience']],
            on='doctor_id', how='left'
        )

        # Create composite performance score
        doctor_metrics['performance_score'] = (
            0.30 * doctor_metrics['success_rate'] +
            0.30 * (doctor_metrics['avg_satisfaction'] / 5.0) +
            0.25 * (1 - doctor_metrics['avg_wait_time'] / doctor_metrics['avg_wait_time'].max()) +
            0.15 * (1 - doctor_metrics['complication_rate'])
        )

        # Binary classification: top 40% vs bottom 40%
        threshold_high = doctor_metrics['performance_score'].quantile(0.60)
        threshold_low = doctor_metrics['performance_score'].quantile(0.40)

        doctor_metrics['performance_class'] = 0  # Medium
        doctor_metrics.loc[doctor_metrics['performance_score'] >= threshold_high, 'performance_class'] = 1  # High
        doctor_metrics.loc[doctor_metrics['performance_score'] <= threshold_low, 'performance_class'] = -1  # Low

        # Binary: High vs Not High
        df_binary = doctor_metrics[doctor_metrics['performance_class'] != 0].copy()
        df_binary['is_high_performer'] = (df_binary['performance_class'] == 1).astype(int)

        print(f"\nDataset: {len(df_binary)} doctors")
        print(f"High performers: {df_binary['is_high_performer'].sum()}")

        # Features
        feature_columns = [
            'success_rate', 'avg_satisfaction', 'avg_wait_time',
            'complication_rate', 'num_appointments', 'years_experience', 'specialty'
        ]

        X = df_binary[feature_columns].copy()
        y = df_binary['is_high_performer']

        # Encode specialty
        le = LabelEncoder()
        X['specialty'] = le.fit_transform(X['specialty'].astype(str))

        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )

        # Train XGBoost
        xgb_model = xgb.XGBClassifier(random_state=RANDOM_STATE, eval_metric='logloss')
        xgb_model.fit(X_train, y_train)

        # Predictions
        y_pred = xgb_model.predict(X_test)
        y_pred_proba = xgb_model.predict_proba(X_test)[:, 1]

        # Evaluation
        print("\nResults:")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(f"ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': xgb_model.feature_importances_
        }).sort_values('importance', ascending=False)
        print("\nFeature Importance:")
        print(feature_importance)

        self.models['doctor_performance_xgb'] = xgb_model

        return {
            'model': xgb_model,
            'auc': roc_auc_score(y_test, y_pred_proba)
        }

    def _plot_roc_curve(self, y_test, y_proba_lr, y_proba_xgb, filename):
        """Plot ROC curves for comparison"""
        plt.figure(figsize=(10, 6))

        # Logistic Regression ROC
        fpr_lr, tpr_lr, _ = roc_curve(y_test, y_proba_lr)
        auc_lr = roc_auc_score(y_test, y_proba_lr)
        plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {auc_lr:.3f})', linewidth=2)

        # XGBoost ROC
        fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_proba_xgb)
        auc_xgb = roc_auc_score(y_test, y_proba_xgb)
        plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {auc_xgb:.3f})', linewidth=2)

        # Diagonal
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')

        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        os.makedirs(REPORTS_DIR, exist_ok=True)
        plt.savefig(os.path.join(REPORTS_DIR, filename), dpi=300, bbox_inches='tight')
        plt.close()

    def save_models(self):
        """Save all trained models"""
        print("\nSaving models...")
        os.makedirs(MODELS_DIR, exist_ok=True)

        for model_name, model in self.models.items():
            filepath = os.path.join(MODELS_DIR, f'{model_name}.pkl')
            joblib.dump(model, filepath)
            print(f"[OK] Saved {model_name}")

        for scaler_name, scaler in self.scalers.items():
            filepath = os.path.join(MODELS_DIR, f'scaler_{scaler_name}.pkl')
            joblib.dump(scaler, filepath)

        print(f"[OK] All models saved to {MODELS_DIR}")

    def run_all_models(self):
        """Train all predictive models"""
        print("\n" + "="*60)
        print("TRAINING ALL PREDICTIVE MODELS")
        print("="*60)

        self.load_and_prepare_data()

        results = {}
        results['treatment_success'] = self.train_treatment_success_model()
        results['high_satisfaction'] = self.train_high_satisfaction_model()
        results['doctor_performance'] = self.train_doctor_performance_classifier()

        self.save_models()

        print("\n" + "="*60)
        print("MODEL TRAINING SUMMARY")
        print("="*60)
        print(f"\n1. Treatment Success Prediction:")
        print(f"   - Logistic Regression AUC: {results['treatment_success']['lr_auc']:.4f}")
        print(f"   - XGBoost AUC: {results['treatment_success']['xgb_auc']:.4f}")
        print(f"\n2. High Satisfaction Prediction:")
        print(f"   - XGBoost AUC: {results['high_satisfaction']['auc']:.4f}")
        print(f"\n3. Doctor Performance Classification:")
        print(f"   - XGBoost AUC: {results['doctor_performance']['auc']:.4f}")

        return results


if __name__ == "__main__":
    predictor = DoctorPerformancePredictor()
    results = predictor.run_all_models()
    print("\n[OK] All models trained successfully!")
