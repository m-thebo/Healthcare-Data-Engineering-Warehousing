"""
Exploratory Data Analysis (EDA) and Statistical Analysis
Comprehensive analysis of hospital and doctor performance
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import sys
import warnings

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.config import *

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class HospitalEDA:
    """Comprehensive EDA for hospital data"""

    def __init__(self, data_dir=PROCESSED_DATA_DIR):
        self.data_dir = data_dir
        self.load_data()

    def load_data(self):
        """Load processed star schema data"""
        print("Loading star schema data...")

        self.dim_doctor = pd.read_csv(os.path.join(self.data_dir, 'dim_doctor.csv'))
        self.dim_patient = pd.read_csv(os.path.join(self.data_dir, 'dim_patient.csv'))
        self.dim_appointment = pd.read_csv(os.path.join(self.data_dir, 'dim_appointment.csv'))
        self.dim_treatment = pd.read_csv(os.path.join(self.data_dir, 'dim_treatment.csv'))
        self.dim_feedback = pd.read_csv(os.path.join(self.data_dir, 'dim_feedback.csv'))
        self.fact = pd.read_csv(os.path.join(self.data_dir, 'fact_doctor_performance.csv'))

        print(f"[OK] Loaded {len(self.fact)} fact records")

    def create_analytical_dataset(self):
        """Create denormalized dataset for analysis"""
        print("\nCreating analytical dataset...")

        # Merge fact with dimensions
        df = self.fact.copy()

        # Add doctor info
        df = df.merge(
            self.dim_doctor[['doctor_id', 'specialty', 'years_experience', 'experience_level']],
            on='doctor_id',
            how='left'
        )

        # Add patient info
        df = df.merge(
            self.dim_patient[['patient_id', 'age', 'age_group', 'gender']],
            on='patient_id',
            how='left'
        )

        # Add appointment info
        df = df.merge(
            self.dim_appointment[['appointment_id', 'diagnosis', 'status', 'is_late']],
            on='appointment_id',
            how='left'
        )

        # Parse dates
        df['date_id'] = pd.to_datetime(df['date_id'])
        df['year'] = df['date_id'].dt.year
        df['month'] = df['date_id'].dt.month
        df['quarter'] = df['date_id'].dt.quarter

        self.analytical_df = df
        print(f"[OK] Created analytical dataset: {df.shape}")
        return df

    def summary_statistics(self):
        """Generate comprehensive summary statistics"""
        print("\n" + "="*60)
        print("SUMMARY STATISTICS")
        print("="*60)

        df = self.analytical_df

        print("\n1. OVERALL METRICS")
        print("-" * 60)
        print(f"Total Appointments: {len(df):,}")
        print(f"Total Doctors: {df['doctor_id'].nunique():,}")
        print(f"Total Patients: {df['patient_id'].nunique():,}")
        print(f"Completion Rate: {df['is_completed'].mean():.2%}")

        print("\n2. WAIT TIME STATISTICS")
        print("-" * 60)
        print(f"Mean Wait Time: {df['wait_time_minutes'].mean():.1f} minutes")
        print(f"Median Wait Time: {df['wait_time_minutes'].median():.1f} minutes")
        print(f"Std Wait Time: {df['wait_time_minutes'].std():.1f} minutes")
        print(f"Exceeded Threshold Rate: {df['exceeded_wait_threshold'].mean():.2%}")

        print("\n3. APPOINTMENT DURATION")
        print("-" * 60)
        print(f"Mean Duration: {df['appointment_duration_minutes'].mean():.1f} minutes")
        print(f"Median Duration: {df['appointment_duration_minutes'].median():.1f} minutes")

        print("\n4. TREATMENT OUTCOMES")
        print("-" * 60)
        completed = df[df['is_completed'] == 1]
        if 'treatment_success' in completed.columns:
            success_rate = completed['treatment_success'].fillna(0).mean()
            print(f"Treatment Success Rate: {success_rate:.2%}")

            complication_rate = completed['has_complications'].fillna(0).mean()
            print(f"Complication Rate: {complication_rate:.2%}")

            mean_recovery = completed['recovery_time_days'].mean()
            print(f"Mean Recovery Time: {mean_recovery:.1f} days")

        print("\n5. PATIENT SATISFACTION")
        print("-" * 60)
        if 'satisfaction_score' in df.columns:
            mean_satisfaction = df['satisfaction_score'].dropna().mean()
            print(f"Mean Satisfaction Score: {mean_satisfaction:.2f}/5.0")

            recommend_rate = df['would_recommend'].fillna(0).mean()
            print(f"Would Recommend Rate: {recommend_rate:.2%}")

        print("\n6. COST ANALYSIS")
        print("-" * 60)
        if 'treatment_cost' in df.columns:
            mean_cost = df['treatment_cost'].dropna().mean()
            median_cost = df['treatment_cost'].dropna().median()
            print(f"Mean Treatment Cost: ${mean_cost:,.2f}")
            print(f"Median Treatment Cost: ${median_cost:,.2f}")

    def specialty_analysis(self):
        """Analyze performance by specialty"""
        print("\n" + "="*60)
        print("SPECIALTY ANALYSIS")
        print("="*60)

        df = self.analytical_df[self.analytical_df['is_completed'] == 1]

        specialty_metrics = df.groupby('specialty').agg({
            'appointment_id': 'count',
            'wait_time_minutes': 'mean',
            'appointment_duration_minutes': 'mean',
            'treatment_success': lambda x: x.fillna(0).mean(),
            'satisfaction_score': lambda x: x.dropna().mean(),
            'treatment_cost': lambda x: x.dropna().mean()
        }).round(2)

        specialty_metrics.columns = [
            'Total_Appointments', 'Avg_Wait_Time', 'Avg_Duration',
            'Success_Rate', 'Avg_Satisfaction', 'Avg_Cost'
        ]

        specialty_metrics = specialty_metrics.sort_values('Total_Appointments', ascending=False)

        print("\nTop Specialties by Volume:")
        print(specialty_metrics.head(10))

        return specialty_metrics

    def doctor_performance_ranking(self):
        """Rank doctors by composite performance score"""
        print("\n" + "="*60)
        print("DOCTOR PERFORMANCE RANKING")
        print("="*60)

        df = self.analytical_df[self.analytical_df['is_completed'] == 1]

        doctor_metrics = df.groupby('doctor_id').agg({
            'appointment_id': 'count',
            'wait_time_minutes': 'mean',
            'treatment_success': lambda x: x.fillna(0).mean(),
            'satisfaction_score': lambda x: x.dropna().mean(),
            'has_complications': lambda x: x.fillna(0).mean()
        }).round(4)

        doctor_metrics.columns = [
            'num_appointments', 'avg_wait_time', 'success_rate',
            'avg_satisfaction', 'complication_rate'
        ]

        # Filter doctors with minimum 20 appointments
        doctor_metrics = doctor_metrics[doctor_metrics['num_appointments'] >= 20]

        # Calculate composite performance score (0-100)
        # Higher is better
        doctor_metrics['wait_score'] = 100 * (1 - doctor_metrics['avg_wait_time'] / doctor_metrics['avg_wait_time'].max())
        doctor_metrics['success_score'] = 100 * doctor_metrics['success_rate']
        doctor_metrics['satisfaction_score_pct'] = 100 * (doctor_metrics['avg_satisfaction'] / 5.0)
        doctor_metrics['complication_score'] = 100 * (1 - doctor_metrics['complication_rate'])

        doctor_metrics['composite_score'] = (
            0.25 * doctor_metrics['wait_score'] +
            0.30 * doctor_metrics['success_score'] +
            0.30 * doctor_metrics['satisfaction_score_pct'] +
            0.15 * doctor_metrics['complication_score']
        ).round(2)

        doctor_metrics = doctor_metrics.sort_values('composite_score', ascending=False)

        # Add doctor info
        doctor_metrics = doctor_metrics.merge(
            self.dim_doctor[['doctor_id', 'first_name', 'last_name', 'specialty']],
            on='doctor_id',
            how='left'
        )

        print("\nTop 10 Performing Doctors:")
        print(doctor_metrics[['first_name', 'last_name', 'specialty', 'composite_score',
                             'num_appointments', 'avg_satisfaction']].head(10))

        print("\nBottom 10 Performing Doctors:")
        print(doctor_metrics[['first_name', 'last_name', 'specialty', 'composite_score',
                             'num_appointments', 'avg_satisfaction']].tail(10))

        return doctor_metrics

    def correlation_analysis(self):
        """Analyze correlations between variables"""
        print("\n" + "="*60)
        print("CORRELATION ANALYSIS")
        print("="*60)

        df = self.analytical_df[self.analytical_df['is_completed'] == 1]

        # Select numeric columns
        numeric_cols = [
            'wait_time_minutes', 'appointment_duration_minutes',
            'treatment_success', 'satisfaction_score', 'has_complications',
            'treatment_cost', 'recovery_time_days', 'years_experience'
        ]

        corr_data = df[numeric_cols].copy()

        # Calculate correlation matrix
        corr_matrix = corr_data.corr()

        print("\nKey Correlations with Satisfaction Score:")
        if 'satisfaction_score' in corr_matrix.columns:
            sat_corr = corr_matrix['satisfaction_score'].sort_values(ascending=False)
            print(sat_corr)

        return corr_matrix

    def statistical_tests(self):
        """Perform statistical hypothesis tests"""
        print("\n" + "="*60)
        print("STATISTICAL HYPOTHESIS TESTS")
        print("="*60)

        df = self.analytical_df[self.analytical_df['is_completed'] == 1]

        # Test 1: Does experience level affect treatment success?
        print("\n1. Experience Level vs Treatment Success")
        print("-" * 60)
        if 'experience_level' in df.columns and 'treatment_success' in df.columns:
            groups = []
            for level in df['experience_level'].dropna().unique():
                group_data = df[df['experience_level'] == level]['treatment_success'].dropna()
                groups.append(group_data)

            if len(groups) >= 2:
                f_stat, p_value = stats.f_oneway(*groups)
                print(f"ANOVA F-statistic: {f_stat:.4f}")
                print(f"P-value: {p_value:.6f}")
                print(f"Result: {'Significant' if p_value < 0.05 else 'Not significant'} at alpha=0.05")

        # Test 2: Does wait time affect satisfaction?
        print("\n2. Wait Time vs Satisfaction (Correlation Test)")
        print("-" * 60)
        if 'wait_time_minutes' in df.columns and 'satisfaction_score' in df.columns:
            wait_data = df[['wait_time_minutes', 'satisfaction_score']].dropna()
            if len(wait_data) > 0:
                corr, p_value = stats.pearsonr(
                    wait_data['wait_time_minutes'],
                    wait_data['satisfaction_score']
                )
                print(f"Pearson correlation: {corr:.4f}")
                print(f"P-value: {p_value:.6f}")
                print(f"Result: {'Significant' if p_value < 0.05 else 'Not significant'} correlation")

        # Test 3: Gender differences in treatment success
        print("\n3. Gender vs Treatment Success (Chi-square Test)")
        print("-" * 60)
        if 'gender' in df.columns and 'treatment_success' in df.columns:
            contingency = pd.crosstab(df['gender'], df['treatment_success'].fillna(0))
            chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
            print(f"Chi-square statistic: {chi2:.4f}")
            print(f"P-value: {p_value:.6f}")
            print(f"Result: {'Significant' if p_value < 0.05 else 'Not significant'} difference")

    def generate_visualizations(self):
        """Generate EDA visualizations"""
        print("\n" + "="*60)
        print("GENERATING VISUALIZATIONS")
        print("="*60)

        os.makedirs(REPORTS_DIR, exist_ok=True)
        df = self.analytical_df

        # 1. Wait time distribution
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.hist(df['wait_time_minutes'], bins=50, edgecolor='black', alpha=0.7)
        plt.xlabel('Wait Time (minutes)')
        plt.ylabel('Frequency')
        plt.title('Distribution of Wait Times')
        plt.axvline(WAIT_TIME_THRESHOLD_MINS, color='red', linestyle='--', label='Threshold')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.boxplot([df['wait_time_minutes']], labels=['Wait Time'])
        plt.ylabel('Minutes')
        plt.title('Wait Time Boxplot')
        plt.tight_layout()
        plt.savefig(os.path.join(REPORTS_DIR, 'wait_time_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()

        # 2. Satisfaction by specialty
        if 'satisfaction_score' in df.columns:
            plt.figure(figsize=(14, 6))
            specialty_sat = df.groupby('specialty')['satisfaction_score'].mean().sort_values()
            specialty_sat.plot(kind='barh', color='skyblue', edgecolor='black')
            plt.xlabel('Average Satisfaction Score')
            plt.title('Average Satisfaction Score by Specialty')
            plt.tight_layout()
            plt.savefig(os.path.join(REPORTS_DIR, 'satisfaction_by_specialty.png'), dpi=300, bbox_inches='tight')
            plt.close()

        # 3. Treatment success rate by specialty
        if 'treatment_success' in df.columns:
            plt.figure(figsize=(14, 6))
            specialty_success = df.groupby('specialty')['treatment_success'].mean().sort_values()
            specialty_success.plot(kind='barh', color='lightgreen', edgecolor='black')
            plt.xlabel('Treatment Success Rate')
            plt.title('Treatment Success Rate by Specialty')
            plt.tight_layout()
            plt.savefig(os.path.join(REPORTS_DIR, 'success_by_specialty.png'), dpi=300, bbox_inches='tight')
            plt.close()

        # 4. Correlation heatmap
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:10]
        plt.figure(figsize=(12, 10))
        sns.heatmap(df[numeric_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, linewidths=1)
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        plt.savefig(os.path.join(REPORTS_DIR, 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.close()

        print("[OK] Visualizations saved to", REPORTS_DIR)

    def run_complete_eda(self):
        """Run complete EDA pipeline"""
        print("\n" + "="*60)
        print("RUNNING COMPLETE EDA PIPELINE")
        print("="*60)

        self.create_analytical_dataset()
        self.summary_statistics()
        self.specialty_analysis()
        self.doctor_performance_ranking()
        self.correlation_analysis()
        self.statistical_tests()
        self.generate_visualizations()

        print("\n[OK] EDA completed successfully!")


if __name__ == "__main__":
    eda = HospitalEDA()
    eda.run_complete_eda()
