"""
Time Series Analysis for Hospital Operations
Analyze trends, seasonality, and forecasting
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from scipy import stats
import os
import sys
import warnings

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.config import *


class HospitalTimeSeriesAnalysis:
    """Time series analysis for hospital operations"""

    def __init__(self, data_dir=PROCESSED_DATA_DIR):
        self.data_dir = data_dir
        self.load_data()

    def load_data(self):
        """Load processed data"""
        print("Loading data for time series analysis...")

        self.dim_doctor = pd.read_csv(os.path.join(self.data_dir, 'dim_doctor.csv'))
        self.dim_appointment = pd.read_csv(os.path.join(self.data_dir, 'dim_appointment.csv'))
        self.fact = pd.read_csv(os.path.join(self.data_dir, 'fact_doctor_performance.csv'))

        # Parse dates
        self.fact['date'] = pd.to_datetime(self.fact['date_id'])
        self.dim_appointment['appointment_date'] = pd.to_datetime(
            self.dim_appointment['appointment_date']
        )

        print(f"[OK] Loaded {len(self.fact)} records")

    def analyze_appointment_volume_trends(self):
        """Analyze appointment volume over time"""
        print("\n" + "="*60)
        print("APPOINTMENT VOLUME TRENDS")
        print("="*60)

        # Daily appointment counts
        daily_counts = self.fact.groupby('date').size().reset_index(name='count')
        daily_counts = daily_counts.set_index('date').sort_index()

        # Weekly aggregation
        weekly_counts = daily_counts.resample('W').sum()

        # Monthly aggregation
        monthly_counts = daily_counts.resample('M').sum()

        print("\nMonthly Appointment Statistics:")
        print(monthly_counts.describe())

        # Trend analysis
        print("\nTrend Analysis:")
        print(f"Total appointments: {daily_counts['count'].sum():,}")
        print(f"Average daily appointments: {daily_counts['count'].mean():.1f}")
        print(f"Max daily appointments: {daily_counts['count'].max()}")
        print(f"Min daily appointments: {daily_counts['count'].min()}")

        # Growth rate
        first_month = monthly_counts.iloc[:3]['count'].mean()
        last_month = monthly_counts.iloc[-3:]['count'].mean()
        growth_rate = ((last_month - first_month) / first_month) * 100

        print(f"\nGrowth rate (first 3 months vs last 3 months): {growth_rate:.2f}%")

        # Plot trends
        self._plot_volume_trends(daily_counts, weekly_counts, monthly_counts)

        return {
            'daily': daily_counts,
            'weekly': weekly_counts,
            'monthly': monthly_counts
        }

    def analyze_seasonality(self):
        """Detect seasonal patterns"""
        print("\n" + "="*60)
        print("SEASONALITY ANALYSIS")
        print("="*60)

        # Daily counts
        daily_counts = self.fact.groupby('date').size()
        daily_counts = daily_counts.asfreq('D', fill_value=0)

        # Day of week analysis
        self.fact['day_of_week'] = pd.to_datetime(self.fact['date']).dt.day_name()
        dow_counts = self.fact.groupby('day_of_week').size()

        # Reorder days
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        dow_counts = dow_counts.reindex(day_order)

        print("\nAppointments by Day of Week:")
        print(dow_counts)

        # Month analysis
        self.fact['month'] = pd.to_datetime(self.fact['date']).dt.month
        month_counts = self.fact.groupby('month').size()

        print("\nAppointments by Month:")
        print(month_counts)

        # Seasonal decomposition (if enough data)
        if len(daily_counts) >= 30:
            try:
                decomposition = seasonal_decompose(
                    daily_counts.fillna(daily_counts.mean()),
                    model='additive',
                    period=7  # Weekly seasonality
                )

                print("\n[OK] Seasonal decomposition completed")
                self._plot_seasonal_decomposition(decomposition)

            except Exception as e:
                print(f"\nCould not perform seasonal decomposition: {e}")

        # Plot patterns
        self._plot_seasonality(dow_counts, month_counts)

        return {
            'day_of_week': dow_counts,
            'month': month_counts
        }

    def analyze_wait_time_trends(self):
        """Analyze wait time trends over time"""
        print("\n" + "="*60)
        print("WAIT TIME TRENDS")
        print("="*60)

        df = self.fact.merge(
            self.dim_appointment[['appointment_id', 'wait_time_minutes']],
            on='appointment_id',
            how='left'
        )

        # Monthly average wait times
        df['year_month'] = pd.to_datetime(df['date']).dt.to_period('M')
        monthly_wait = df.groupby('year_month')['wait_time_minutes'].agg(['mean', 'median', 'std'])

        print("\nMonthly Wait Time Statistics:")
        print(monthly_wait)

        # Trend test
        monthly_wait_values = monthly_wait['mean'].values
        if len(monthly_wait_values) >= 3:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                range(len(monthly_wait_values)), monthly_wait_values
            )
            print(f"\nTrend Analysis:")
            print(f"Slope: {slope:.4f} minutes/month")
            print(f"R-squared: {r_value**2:.4f}")
            print(f"P-value: {p_value:.6f}")
            trend = "increasing" if slope > 0 else "decreasing"
            print(f"Wait times are {trend} over time")

        # Plot
        self._plot_wait_time_trends(monthly_wait)

        return monthly_wait

    def analyze_satisfaction_trends(self):
        """Analyze patient satisfaction trends"""
        print("\n" + "="*60)
        print("SATISFACTION TRENDS")
        print("="*60)

        df = self.fact[self.fact['satisfaction_score'].notna()].copy()
        df['year_month'] = pd.to_datetime(df['date']).dt.to_period('M')

        monthly_satisfaction = df.groupby('year_month')['satisfaction_score'].agg([
            'mean', 'median', 'std', 'count'
        ])

        print("\nMonthly Satisfaction Statistics:")
        print(monthly_satisfaction)

        # Plot
        self._plot_satisfaction_trends(monthly_satisfaction)

        return monthly_satisfaction

    def analyze_specialty_trends(self):
        """Analyze trends by specialty"""
        print("\n" + "="*60)
        print("SPECIALTY TRENDS")
        print("="*60)

        df = self.fact.merge(
            self.dim_doctor[['doctor_id', 'specialty']],
            on='doctor_id',
            how='left'
        )

        df['year_month'] = pd.to_datetime(df['date']).dt.to_period('M')

        # Monthly counts by specialty
        specialty_trends = df.groupby(['year_month', 'specialty']).size().unstack(fill_value=0)

        print("\nTop 5 Specialties - Latest Month:")
        latest_month = specialty_trends.iloc[-1].sort_values(ascending=False)
        print(latest_month.head())

        # Plot
        self._plot_specialty_trends(specialty_trends)

        return specialty_trends

    def _plot_volume_trends(self, daily, weekly, monthly):
        """Plot appointment volume trends"""
        fig, axes = plt.subplots(3, 1, figsize=(14, 10))

        # Daily
        axes[0].plot(daily.index, daily['count'], alpha=0.5, label='Daily')
        axes[0].plot(daily.index, daily['count'].rolling(7).mean(), linewidth=2, label='7-day MA')
        axes[0].set_title('Daily Appointment Volume')
        axes[0].set_ylabel('Appointments')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Weekly
        axes[1].plot(weekly.index, weekly['count'], marker='o', linewidth=2, color='green')
        axes[1].set_title('Weekly Appointment Volume')
        axes[1].set_ylabel('Appointments')
        axes[1].grid(True, alpha=0.3)

        # Monthly
        axes[2].bar(range(len(monthly)), monthly['count'], color='skyblue', edgecolor='black')
        axes[2].set_title('Monthly Appointment Volume')
        axes[2].set_ylabel('Appointments')
        axes[2].set_xlabel('Month')
        axes[2].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        os.makedirs(REPORTS_DIR, exist_ok=True)
        plt.savefig(os.path.join(REPORTS_DIR, 'appointment_volume_trends.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_seasonality(self, dow_counts, month_counts):
        """Plot seasonal patterns"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Day of week
        dow_counts.plot(kind='bar', ax=axes[0], color='coral', edgecolor='black')
        axes[0].set_title('Appointments by Day of Week')
        axes[0].set_xlabel('Day')
        axes[0].set_ylabel('Total Appointments')
        axes[0].tick_params(axis='x', rotation=45)

        # Month
        month_counts.plot(kind='bar', ax=axes[1], color='lightblue', edgecolor='black')
        axes[1].set_title('Appointments by Month')
        axes[1].set_xlabel('Month')
        axes[1].set_ylabel('Total Appointments')

        plt.tight_layout()
        plt.savefig(os.path.join(REPORTS_DIR, 'seasonality_patterns.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_seasonal_decomposition(self, decomposition):
        """Plot seasonal decomposition"""
        fig, axes = plt.subplots(4, 1, figsize=(14, 10))

        decomposition.observed.plot(ax=axes[0])
        axes[0].set_ylabel('Observed')
        axes[0].set_title('Seasonal Decomposition')

        decomposition.trend.plot(ax=axes[1])
        axes[1].set_ylabel('Trend')

        decomposition.seasonal.plot(ax=axes[2])
        axes[2].set_ylabel('Seasonal')

        decomposition.resid.plot(ax=axes[3])
        axes[3].set_ylabel('Residual')

        plt.tight_layout()
        plt.savefig(os.path.join(REPORTS_DIR, 'seasonal_decomposition.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_wait_time_trends(self, monthly_wait):
        """Plot wait time trends"""
        fig, ax = plt.subplots(figsize=(12, 6))

        x = range(len(monthly_wait))
        ax.plot(x, monthly_wait['mean'], marker='o', label='Mean', linewidth=2)
        ax.plot(x, monthly_wait['median'], marker='s', label='Median', linewidth=2)
        ax.fill_between(x,
                        monthly_wait['mean'] - monthly_wait['std'],
                        monthly_wait['mean'] + monthly_wait['std'],
                        alpha=0.3, label='±1 Std Dev')

        ax.axhline(y=WAIT_TIME_THRESHOLD_MINS, color='red', linestyle='--',
                  label=f'Threshold ({WAIT_TIME_THRESHOLD_MINS} min)')

        ax.set_title('Wait Time Trends Over Time')
        ax.set_xlabel('Month')
        ax.set_ylabel('Wait Time (minutes)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(REPORTS_DIR, 'wait_time_trends.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_satisfaction_trends(self, monthly_satisfaction):
        """Plot satisfaction trends"""
        fig, ax = plt.subplots(figsize=(12, 6))

        x = range(len(monthly_satisfaction))
        ax.plot(x, monthly_satisfaction['mean'], marker='o', linewidth=2, color='green')
        ax.fill_between(x,
                        monthly_satisfaction['mean'] - monthly_satisfaction['std'],
                        monthly_satisfaction['mean'] + monthly_satisfaction['std'],
                        alpha=0.3, color='green')

        ax.set_title('Patient Satisfaction Trends Over Time')
        ax.set_xlabel('Month')
        ax.set_ylabel('Satisfaction Score (1-5)')
        ax.set_ylim([1, 5])
        ax.axhline(y=4.0, color='gold', linestyle='--', label='Good Threshold (4.0)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(REPORTS_DIR, 'satisfaction_trends.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_specialty_trends(self, specialty_trends):
        """Plot specialty trends"""
        # Top 5 specialties
        top_specialties = specialty_trends.sum().nlargest(5).index
        specialty_subset = specialty_trends[top_specialties]

        fig, ax = plt.subplots(figsize=(14, 6))

        for specialty in top_specialties:
            ax.plot(range(len(specialty_subset)), specialty_subset[specialty],
                   marker='o', label=specialty, linewidth=2)

        ax.set_title('Appointment Trends by Top 5 Specialties')
        ax.set_xlabel('Month')
        ax.set_ylabel('Number of Appointments')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(REPORTS_DIR, 'specialty_trends.png'),
                   dpi=300, bbox_inches='tight')
        plt.close()

    def run_complete_analysis(self):
        """Run complete time series analysis"""
        print("\n" + "="*60)
        print("RUNNING COMPLETE TIME SERIES ANALYSIS")
        print("="*60)

        self.analyze_appointment_volume_trends()
        self.analyze_seasonality()
        self.analyze_wait_time_trends()
        self.analyze_satisfaction_trends()
        self.analyze_specialty_trends()

        print("\n[OK] Time series analysis completed!")
        print(f"[OK] Visualizations saved to {REPORTS_DIR}")


if __name__ == "__main__":
    ts_analysis = HospitalTimeSeriesAnalysis()
    ts_analysis.run_complete_analysis()
