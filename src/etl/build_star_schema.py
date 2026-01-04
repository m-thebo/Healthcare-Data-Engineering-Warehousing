"""
ETL Pipeline: Build Star Schema (Dimensional Model)
Creates dimension and fact tables from OLTP data
"""
import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.config import *


class StarSchemaBuilder:
    """Build dimensional model (star schema) from OLTP data"""

    def __init__(self, data_dir=RAW_DATA_DIR):
        self.data_dir = data_dir
        self.dim_doctor = None
        self.dim_patient = None
        self.dim_appointment = None
        self.dim_admission = None
        self.dim_treatment = None
        self.dim_feedback = None
        self.dim_date = None
        self.fact_doctor_performance = None

    def load_oltp_data(self):
        """Load OLTP source data"""
        print("Loading OLTP data...")

        self.doctors = pd.read_csv(os.path.join(self.data_dir, 'doctors.csv'))
        self.patients = pd.read_csv(os.path.join(self.data_dir, 'patients.csv'))
        self.appointments = pd.read_csv(os.path.join(self.data_dir, 'appointments.csv'))
        self.admissions = pd.read_csv(os.path.join(self.data_dir, 'admissions.csv'))
        self.treatments = pd.read_csv(os.path.join(self.data_dir, 'treatments.csv'))
        self.feedbacks = pd.read_csv(os.path.join(self.data_dir, 'feedbacks.csv'))

        print(f"[OK] Loaded {len(self.doctors)} doctors")
        print(f"[OK] Loaded {len(self.patients)} patients")
        print(f"[OK] Loaded {len(self.appointments)} appointments")
        print(f"[OK] Loaded {len(self.admissions)} admissions")
        print(f"[OK] Loaded {len(self.treatments)} treatments")
        print(f"[OK] Loaded {len(self.feedbacks)} feedbacks")

    def build_dim_doctor(self):
        """Build Doctor Dimension Table"""
        print("\nBuilding Dim_Doctor...")

        self.dim_doctor = self.doctors[[
            'doctor_id', 'first_name', 'last_name', 'specialty',
            'license_number', 'contact_number', 'years_experience', 'email'
        ]].copy()

        # Create full name
        self.dim_doctor['full_name'] = (
            self.dim_doctor['first_name'] + ' ' + self.dim_doctor['last_name']
        )

        # Experience category
        self.dim_doctor['experience_level'] = pd.cut(
            self.dim_doctor['years_experience'],
            bins=[0, 5, 10, 20, 50],
            labels=['Junior', 'Mid-Level', 'Senior', 'Expert']
        )

        print(f"[OK] Created Dim_Doctor: {len(self.dim_doctor)} records")
        return self.dim_doctor

    def build_dim_patient(self):
        """Build Patient Dimension Table"""
        print("Building Dim_Patient...")

        self.dim_patient = self.patients.copy()

        # Calculate age
        self.dim_patient['date_of_birth'] = pd.to_datetime(self.dim_patient['date_of_birth'])
        today = pd.Timestamp.now()
        self.dim_patient['age'] = (
            (today - self.dim_patient['date_of_birth']).dt.days // 365
        )

        # Age group
        self.dim_patient['age_group'] = pd.cut(
            self.dim_patient['age'],
            bins=[0, 18, 35, 50, 65, 120],
            labels=['Child', 'Young Adult', 'Adult', 'Senior', 'Elderly']
        )

        # Full name
        self.dim_patient['full_name'] = (
            self.dim_patient['first_name'] + ' ' + self.dim_patient['last_name']
        )

        print(f"[OK] Created Dim_Patient: {len(self.dim_patient)} records")
        return self.dim_patient

    def build_dim_appointment(self):
        """Build Appointment Dimension Table"""
        print("Building Dim_Appointment...")

        self.dim_appointment = self.appointments[[
            'appointment_id', 'appointment_date', 'start_time', 'end_time',
            'wait_time_minutes', 'duration_minutes', 'status', 'diagnosis'
        ]].copy()

        # Parse dates
        self.dim_appointment['appointment_date'] = pd.to_datetime(
            self.dim_appointment['appointment_date']
        )

        # Wait time category
        self.dim_appointment['wait_time_category'] = pd.cut(
            self.dim_appointment['wait_time_minutes'],
            bins=[0, 15, 30, 60, 1000],
            labels=['Excellent', 'Good', 'Fair', 'Poor']
        )

        # Is late
        self.dim_appointment['is_late'] = (
            self.dim_appointment['wait_time_minutes'] > WAIT_TIME_THRESHOLD_MINS
        )

        print(f"[OK] Created Dim_Appointment: {len(self.dim_appointment)} records")
        return self.dim_appointment

    def build_dim_admission(self):
        """Build Admission Dimension Table"""
        print("Building Dim_Admission...")

        self.dim_admission = self.admissions.copy()

        # Parse dates
        self.dim_admission['admission_date'] = pd.to_datetime(
            self.dim_admission['admission_date']
        )
        self.dim_admission['discharge_date'] = pd.to_datetime(
            self.dim_admission['discharge_date'], errors='coerce'
        )

        # Length of stay category
        self.dim_admission['los_category'] = pd.cut(
            self.dim_admission['length_of_stay_days'],
            bins=[0, 3, 7, 14, 1000],
            labels=['Short', 'Medium', 'Long', 'Extended']
        )

        print(f"[OK] Created Dim_Admission: {len(self.dim_admission)} records")
        return self.dim_admission

    def build_dim_treatment(self):
        """Build Treatment Dimension Table"""
        print("Building Dim_Treatment...")

        self.dim_treatment = self.treatments.copy()

        # Parse dates
        self.dim_treatment['treatment_date'] = pd.to_datetime(
            self.dim_treatment['treatment_date']
        )

        # Recovery category
        self.dim_treatment['recovery_category'] = pd.cut(
            self.dim_treatment['recovery_time_days'].fillna(999),
            bins=[0, 7, 30, 90, 1000],
            labels=['Quick', 'Normal', 'Slow', 'Very Slow']
        )

        # Cost category
        self.dim_treatment['cost_category'] = pd.cut(
            self.dim_treatment['cost'],
            bins=[0, 500, 1000, 2500, 10000],
            labels=['Low', 'Medium', 'High', 'Very High']
        )

        print(f"[OK] Created Dim_Treatment: {len(self.dim_treatment)} records")
        return self.dim_treatment

    def build_dim_feedback(self):
        """Build Feedback Dimension Table"""
        print("Building Dim_Feedback...")

        self.dim_feedback = self.feedbacks.copy()

        # Parse dates
        self.dim_feedback['feedback_date'] = pd.to_datetime(
            self.dim_feedback['feedback_date']
        )

        # Satisfaction category
        self.dim_feedback['satisfaction_category'] = pd.cut(
            self.dim_feedback['satisfaction_score'],
            bins=[0, 2, 3, 4, 5],
            labels=['Poor', 'Fair', 'Good', 'Excellent']
        )

        print(f"[OK] Created Dim_Feedback: {len(self.dim_feedback)} records")
        return self.dim_feedback

    def build_dim_date(self):
        """Build Date Dimension Table"""
        print("Building Dim_Date...")

        # Generate date range
        dates = pd.date_range(start=START_DATE, end=END_DATE, freq='D')

        date_dim = pd.DataFrame({'date': dates})
        date_dim['date_id'] = range(1, len(date_dim) + 1)
        date_dim['year'] = date_dim['date'].dt.year
        date_dim['quarter'] = date_dim['date'].dt.quarter
        date_dim['month'] = date_dim['date'].dt.month
        date_dim['month_name'] = date_dim['date'].dt.month_name()
        date_dim['week'] = date_dim['date'].dt.isocalendar().week
        date_dim['day'] = date_dim['date'].dt.day
        date_dim['day_of_week'] = date_dim['date'].dt.dayofweek
        date_dim['day_name'] = date_dim['date'].dt.day_name()
        date_dim['is_weekend'] = date_dim['day_of_week'].isin([5, 6])
        date_dim['is_month_start'] = date_dim['date'].dt.is_month_start
        date_dim['is_month_end'] = date_dim['date'].dt.is_month_end

        self.dim_date = date_dim
        print(f"[OK] Created Dim_Date: {len(self.dim_date)} records")
        return self.dim_date

    def build_fact_doctor_performance(self):
        """Build Fact Table: Doctor Performance Metrics"""
        print("\nBuilding Fact_DoctorPerformance...")

        # Start with appointments as the grain
        fact = self.appointments.copy()

        # Add treatment data
        fact = fact.merge(
            self.treatments[['appointment_id', 'treatment_id', 'treatment_success',
                           'recovery_time_days', 'complications', 'cost']],
            on='appointment_id',
            how='left'
        )

        # Add feedback data
        fact = fact.merge(
            self.feedbacks[['appointment_id', 'feedback_id', 'satisfaction_score',
                          'would_recommend']],
            on='appointment_id',
            how='left'
        )

        # Select and rename columns for fact table
        fact_columns = {
            'appointment_id': 'appointment_id',
            'patient_id': 'patient_id',
            'doctor_id': 'doctor_id',
            'treatment_id': 'treatment_id',
            'feedback_id': 'feedback_id',
            'appointment_date': 'date_id',  # Will be mapped to date dimension
            'wait_time_minutes': 'wait_time_minutes',
            'duration_minutes': 'appointment_duration_minutes',
            'treatment_success': 'treatment_success',
            'recovery_time_days': 'recovery_time_days',
            'complications': 'has_complications',
            'cost': 'treatment_cost',
            'satisfaction_score': 'satisfaction_score',
            'would_recommend': 'would_recommend'
        }

        self.fact_doctor_performance = fact[list(fact_columns.keys())].rename(
            columns=fact_columns
        )

        # Convert date to date_id (join with dim_date)
        self.fact_doctor_performance['date_id'] = pd.to_datetime(
            self.fact_doctor_performance['date_id']
        )

        # Add calculated measures
        self.fact_doctor_performance['is_completed'] = (
            fact['status'] == 'Completed'
        ).astype(int)

        self.fact_doctor_performance['is_no_show'] = (
            fact['status'] == 'No-Show'
        ).astype(int)

        self.fact_doctor_performance['is_cancelled'] = (
            fact['status'] == 'Cancelled'
        ).astype(int)

        self.fact_doctor_performance['exceeded_wait_threshold'] = (
            self.fact_doctor_performance['wait_time_minutes'] > WAIT_TIME_THRESHOLD_MINS
        ).astype(int)

        # Add fact_id
        self.fact_doctor_performance.insert(
            0, 'fact_id', range(1, len(self.fact_doctor_performance) + 1)
        )

        print(f"[OK] Created Fact_DoctorPerformance: {len(self.fact_doctor_performance)} records")
        print(f"  - Measures: wait_time, duration, satisfaction_score, treatment_cost, recovery_time")
        print(f"  - Flags: treatment_success, complications, would_recommend, is_completed")

        return self.fact_doctor_performance

    def build_all(self):
        """Build complete star schema"""
        print("\n" + "="*60)
        print("BUILDING STAR SCHEMA")
        print("="*60 + "\n")

        self.load_oltp_data()

        # Build dimensions
        self.build_dim_doctor()
        self.build_dim_patient()
        self.build_dim_appointment()
        self.build_dim_admission()
        self.build_dim_treatment()
        self.build_dim_feedback()
        self.build_dim_date()

        # Build fact table
        self.build_fact_doctor_performance()

        print("\n" + "="*60)
        print("STAR SCHEMA BUILD COMPLETE")
        print("="*60)

        return {
            'dimensions': {
                'dim_doctor': self.dim_doctor,
                'dim_patient': self.dim_patient,
                'dim_appointment': self.dim_appointment,
                'dim_admission': self.dim_admission,
                'dim_treatment': self.dim_treatment,
                'dim_feedback': self.dim_feedback,
                'dim_date': self.dim_date
            },
            'facts': {
                'fact_doctor_performance': self.fact_doctor_performance
            }
        }

    def save_to_csv(self, output_dir=PROCESSED_DATA_DIR):
        """Save star schema to CSV files"""
        print(f"\nSaving star schema to {output_dir}...")

        os.makedirs(output_dir, exist_ok=True)

        # Save dimensions
        self.dim_doctor.to_csv(os.path.join(output_dir, 'dim_doctor.csv'), index=False)
        self.dim_patient.to_csv(os.path.join(output_dir, 'dim_patient.csv'), index=False)
        self.dim_appointment.to_csv(os.path.join(output_dir, 'dim_appointment.csv'), index=False)
        self.dim_admission.to_csv(os.path.join(output_dir, 'dim_admission.csv'), index=False)
        self.dim_treatment.to_csv(os.path.join(output_dir, 'dim_treatment.csv'), index=False)
        self.dim_feedback.to_csv(os.path.join(output_dir, 'dim_feedback.csv'), index=False)
        self.dim_date.to_csv(os.path.join(output_dir, 'dim_date.csv'), index=False)

        # Save fact table
        self.fact_doctor_performance.to_csv(
            os.path.join(output_dir, 'fact_doctor_performance.csv'), index=False
        )

        print("[OK] Star schema saved successfully!")


if __name__ == "__main__":
    builder = StarSchemaBuilder()
    builder.build_all()
    builder.save_to_csv()
    print("\n[OK] ETL Pipeline completed!")
