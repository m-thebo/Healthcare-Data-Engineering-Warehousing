"""
Generate realistic dummy data for Hospital Management System
"""
import pandas as pd
import numpy as np
from faker import Faker
from datetime import datetime, timedelta
import random
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.config import *

fake = Faker()
Faker.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)


class HospitalDataGenerator:
    """Generate realistic hospital management data"""

    def __init__(self):
        self.doctors = None
        self.patients = None
        self.appointments = None
        self.admissions = None
        self.treatments = None
        self.feedbacks = None

    def generate_doctors(self):
        """Generate doctor data"""
        print("Generating doctors data...")

        doctors = []
        for i in range(NUM_DOCTORS):
            doctor = {
                'doctor_id': i + 1,
                'first_name': fake.first_name(),
                'last_name': fake.last_name(),
                'specialty': random.choice(SPECIALTIES),
                'license_number': f"LIC{fake.random_number(digits=8, fix_len=True)}",
                'contact_number': fake.phone_number()[:15],
                'years_experience': random.randint(1, 35),
                'email': fake.email()
            }
            doctors.append(doctor)

        self.doctors = pd.DataFrame(doctors)
        return self.doctors

    def generate_patients(self):
        """Generate patient data"""
        print("Generating patients data...")

        patients = []
        for i in range(NUM_PATIENTS):
            birth_date = fake.date_of_birth(minimum_age=0, maximum_age=90)
            patient = {
                'patient_id': i + 1,
                'first_name': fake.first_name(),
                'last_name': fake.last_name(),
                'date_of_birth': birth_date,
                'gender': random.choice(['Male', 'Female', 'Other']),
                'address': fake.address().replace('\n', ', ')[:100],
                'contact_number': fake.phone_number()[:15],
                'email': fake.email(),
                'blood_group': random.choice(['A+', 'A-', 'B+', 'B-', 'O+', 'O-', 'AB+', 'AB-'])
            }
            patients.append(patient)

        self.patients = pd.DataFrame(patients)
        return self.patients

    def generate_appointments(self):
        """Generate appointment data"""
        print("Generating appointments data...")

        appointments = []
        for i in range(NUM_APPOINTMENTS):
            appointment_date = fake.date_time_between(start_date=START_DATE, end_date=END_DATE)
            start_time = appointment_date

            # Duration typically 15-60 minutes
            duration_minutes = random.choices([15, 30, 45, 60], weights=[0.2, 0.5, 0.2, 0.1])[0]
            end_time = start_time + timedelta(minutes=duration_minutes)

            # Wait time: typically 5-60 minutes, some outliers
            wait_time = int(np.random.gamma(2, 10))  # Gamma distribution for realistic wait times
            wait_time = min(wait_time, 120)  # Cap at 2 hours

            appointment = {
                'appointment_id': i + 1,
                'patient_id': random.randint(1, NUM_PATIENTS),
                'doctor_id': random.randint(1, NUM_DOCTORS),
                'appointment_date': appointment_date.date(),
                'start_time': start_time.time(),
                'end_time': end_time.time(),
                'wait_time_minutes': wait_time,
                'duration_minutes': duration_minutes,
                'status': random.choices(
                    ['Completed', 'Cancelled', 'No-Show', 'Rescheduled'],
                    weights=[0.80, 0.10, 0.05, 0.05]
                )[0],
                'diagnosis': random.choice([
                    'Hypertension', 'Diabetes', 'Common Cold', 'Migraine',
                    'Anxiety', 'Back Pain', 'Asthma', 'Arthritis',
                    'Skin Infection', 'Gastritis', 'Annual Checkup', 'Follow-up'
                ])
            }
            appointments.append(appointment)

        self.appointments = pd.DataFrame(appointments)
        return self.appointments

    def generate_admissions(self):
        """Generate admission data"""
        print("Generating admissions data...")

        admissions = []
        for i in range(NUM_ADMISSIONS):
            admission_date = fake.date_time_between(start_date=START_DATE, end_date=END_DATE)

            # Length of stay: typically 1-14 days
            los_days = int(np.random.gamma(2, 2)) + 1
            los_days = min(los_days, 30)  # Cap at 30 days

            discharge_date = admission_date + timedelta(days=los_days)

            # Is this a readmission? (10% chance)
            is_readmission = random.random() < 0.10

            admission = {
                'admission_id': i + 1,
                'patient_id': random.randint(1, NUM_PATIENTS),
                'room_id': f"R{random.randint(100, 599)}",
                'admission_date': admission_date.date(),
                'discharge_date': discharge_date.date() if discharge_date <= END_DATE else None,
                'length_of_stay_days': los_days if discharge_date <= END_DATE else None,
                'reason_for_admission': random.choice([
                    'Surgery', 'Emergency', 'Observation', 'Treatment',
                    'Cardiac Event', 'Trauma', 'Infection', 'Maternity'
                ]),
                'discharge_status': random.choices(
                    ['Recovered', 'Improved', 'Transferred', 'Against Medical Advice', 'Deceased'],
                    weights=[0.60, 0.25, 0.08, 0.05, 0.02]
                )[0] if discharge_date <= END_DATE else 'In Progress',
                'is_readmission': is_readmission
            }
            admissions.append(admission)

        self.admissions = pd.DataFrame(admissions)
        return self.admissions

    def generate_treatments(self):
        """Generate treatment data"""
        print("Generating treatments data...")

        # Get valid appointment IDs (only completed ones)
        valid_appointments = self.appointments[
            self.appointments['status'] == 'Completed'
        ]['appointment_id'].tolist()

        treatments = []
        for i in range(min(NUM_TREATMENTS, len(valid_appointments))):
            appointment_id = valid_appointments[i] if i < len(valid_appointments) else random.choice(valid_appointments)
            appointment_row = self.appointments[self.appointments['appointment_id'] == appointment_id].iloc[0]

            treatment_date = appointment_row['appointment_date']

            # Treatment success rate varies by complexity
            treatment_success = random.choices(
                [True, False],
                weights=[0.85, 0.15]  # 85% success rate
            )[0]

            # Recovery time in days
            if treatment_success:
                recovery_days = int(np.random.gamma(3, 3))
                recovery_days = min(recovery_days, 90)
            else:
                recovery_days = None

            treatment = {
                'treatment_id': i + 1,
                'appointment_id': appointment_id,
                'patient_id': appointment_row['patient_id'],
                'doctor_id': appointment_row['doctor_id'],
                'treatment_date': treatment_date,
                'treatment_type': random.choice([
                    'Medication', 'Surgery', 'Physical Therapy', 'Counseling',
                    'Diagnostic Test', 'Injection', 'IV Therapy', 'Monitoring'
                ]),
                'treatment_success': treatment_success,
                'recovery_time_days': recovery_days,
                'complications': random.choices(
                    [True, False],
                    weights=[0.10, 0.90]
                )[0],
                'cost': round(random.uniform(100, 5000), 2)
            }
            treatments.append(treatment)

        self.treatments = pd.DataFrame(treatments)
        return self.treatments

    def generate_feedbacks(self):
        """Generate patient feedback data"""
        print("Generating patient feedbacks data...")

        # Get completed appointments
        valid_appointments = self.appointments[
            self.appointments['status'] == 'Completed'
        ]['appointment_id'].tolist()

        feedbacks = []
        # Not all appointments get feedback (about 50%)
        num_feedbacks = min(NUM_FEEDBACKS, int(len(valid_appointments) * 0.5))
        sampled_appointments = random.sample(valid_appointments, num_feedbacks)

        for i, appointment_id in enumerate(sampled_appointments):
            appointment_row = self.appointments[self.appointments['appointment_id'] == appointment_id].iloc[0]

            # Satisfaction score influenced by wait time
            base_score = random.uniform(3.5, 5.0)
            if appointment_row['wait_time_minutes'] > 45:
                base_score -= random.uniform(0.5, 1.5)

            satisfaction_score = max(1.0, min(5.0, base_score))

            feedback_date = appointment_row['appointment_date'] + timedelta(days=random.randint(0, 7))

            feedback = {
                'feedback_id': i + 1,
                'appointment_id': appointment_id,
                'patient_id': appointment_row['patient_id'],
                'doctor_id': appointment_row['doctor_id'],
                'satisfaction_score': round(satisfaction_score, 2),
                'feedback_date': feedback_date,
                'would_recommend': satisfaction_score >= 4.0,
                'comments': random.choice([
                    'Excellent care', 'Very satisfied', 'Good experience',
                    'Long wait time', 'Could be better', 'Outstanding doctor',
                    'Professional service', 'Needs improvement', None, None
                ])
            }
            feedbacks.append(feedback)

        self.feedbacks = pd.DataFrame(feedbacks)
        return self.feedbacks

    def generate_all(self):
        """Generate all tables"""
        print("\n" + "="*60)
        print("GENERATING HOSPITAL DUMMY DATA")
        print("="*60 + "\n")

        self.generate_doctors()
        self.generate_patients()
        self.generate_appointments()
        self.generate_admissions()
        self.generate_treatments()
        self.generate_feedbacks()

        return {
            'doctors': self.doctors,
            'patients': self.patients,
            'appointments': self.appointments,
            'admissions': self.admissions,
            'treatments': self.treatments,
            'feedbacks': self.feedbacks
        }

    def save_to_csv(self, output_dir=RAW_DATA_DIR):
        """Save all generated data to CSV files"""
        print(f"\nSaving data to {output_dir}...")

        os.makedirs(output_dir, exist_ok=True)

        self.doctors.to_csv(os.path.join(output_dir, 'doctors.csv'), index=False)
        self.patients.to_csv(os.path.join(output_dir, 'patients.csv'), index=False)
        self.appointments.to_csv(os.path.join(output_dir, 'appointments.csv'), index=False)
        self.admissions.to_csv(os.path.join(output_dir, 'admissions.csv'), index=False)
        self.treatments.to_csv(os.path.join(output_dir, 'treatments.csv'), index=False)
        self.feedbacks.to_csv(os.path.join(output_dir, 'feedbacks.csv'), index=False)

        print("\n" + "="*60)
        print("DATA GENERATION SUMMARY")
        print("="*60)
        print(f"Doctors:      {len(self.doctors):,} records")
        print(f"Patients:     {len(self.patients):,} records")
        print(f"Appointments: {len(self.appointments):,} records")
        print(f"Admissions:   {len(self.admissions):,} records")
        print(f"Treatments:   {len(self.treatments):,} records")
        print(f"Feedbacks:    {len(self.feedbacks):,} records")
        print("="*60 + "\n")


if __name__ == "__main__":
    generator = HospitalDataGenerator()
    generator.generate_all()
    generator.save_to_csv()
    print("[OK] Data generation completed successfully!")
