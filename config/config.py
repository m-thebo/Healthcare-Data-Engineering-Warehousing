"""
Configuration file for Hospital Data Engineering Pipeline
"""
import os
from datetime import datetime, timedelta

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
MODELS_DIR = os.path.join(DATA_DIR, 'models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

# Data generation parameters
NUM_DOCTORS = 50
NUM_PATIENTS = 1000
NUM_APPOINTMENTS = 5000
NUM_ADMISSIONS = 800
NUM_TREATMENTS = 3000
NUM_FEEDBACKS = 2500

# Date range for data generation
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2024, 12, 31)

# Medical specialties
SPECIALTIES = [
    'Cardiology', 'Neurology', 'Orthopedics', 'Pediatrics',
    'Dermatology', 'Psychiatry', 'General Surgery', 'Internal Medicine',
    'Emergency Medicine', 'Radiology'
]

# Data quality thresholds
DQ_COMPLETENESS_THRESHOLD = 0.95
DQ_UNIQUENESS_THRESHOLD = 0.99
DQ_VALIDITY_THRESHOLD = 0.98

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Performance thresholds
GOOD_PERFORMANCE_THRESHOLD = 0.7
WAIT_TIME_THRESHOLD_MINS = 30
READMISSION_THRESHOLD_DAYS = 30
