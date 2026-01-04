"""
Main Hospital Data Engineering Pipeline
End-to-end automated pipeline for hospital and doctor performance analysis
"""
import sys
import os
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_generation.generate_dummy_data import HospitalDataGenerator
from src.data_quality.data_validator import validate_hospital_data
from src.etl.build_star_schema import StarSchemaBuilder
from src.analysis.eda_analysis import HospitalEDA
from src.analysis.time_series_analysis import HospitalTimeSeriesAnalysis
from src.models.predictive_models import DoctorPerformancePredictor
from config.config import *


class HospitalDataPipeline:
    """Main orchestrator for the complete data engineering pipeline"""

    def __init__(self):
        self.start_time = None
        self.pipeline_status = {}

    def print_header(self, title):
        """Print formatted section header"""
        print("\n" + "="*70)
        print(f"  {title}")
        print("="*70 + "\n")

    def run_data_generation(self):
        """Step 1: Generate dummy hospital data"""
        self.print_header("STEP 1: DATA GENERATION")

        try:
            generator = HospitalDataGenerator()
            generator.generate_all()
            generator.save_to_csv()
            self.pipeline_status['data_generation'] = 'SUCCESS'
            print("[SUCCESS] Data generation completed")
            return True
        except Exception as e:
            print(f"[FAILED] Data generation failed: {e}")
            self.pipeline_status['data_generation'] = 'FAILED'
            return False

    def run_data_quality_validation(self):
        """Step 2: Validate data quality"""
        self.print_header("STEP 2: DATA QUALITY VALIDATION")

        try:
            validator, report = validate_hospital_data()
            self.pipeline_status['data_quality'] = 'SUCCESS'
            self.pipeline_status['dq_score'] = report['summary']['overall_quality_score']
            print(f"[SUCCESS] Data quality validation completed (Score: {report['summary']['overall_quality_score']:.2%})")
            return True
        except Exception as e:
            print(f"[FAILED] Data quality validation failed: {e}")
            self.pipeline_status['data_quality'] = 'FAILED'
            return False

    def run_etl_star_schema(self):
        """Step 3: Build dimensional model (Star Schema)"""
        self.print_header("STEP 3: ETL - BUILD STAR SCHEMA")

        try:
            builder = StarSchemaBuilder()
            builder.build_all()
            builder.save_to_csv()
            self.pipeline_status['etl'] = 'SUCCESS'
            print("[SUCCESS] Star schema build completed")
            return True
        except Exception as e:
            print(f"[FAILED] ETL failed: {e}")
            self.pipeline_status['etl'] = 'FAILED'
            return False

    def run_eda_analysis(self):
        """Step 4: Exploratory Data Analysis"""
        self.print_header("STEP 4: EXPLORATORY DATA ANALYSIS (EDA)")

        try:
            eda = HospitalEDA()
            eda.run_complete_eda()
            self.pipeline_status['eda'] = 'SUCCESS'
            print("[SUCCESS] EDA completed")
            return True
        except Exception as e:
            print(f"[FAILED] EDA failed: {e}")
            self.pipeline_status['eda'] = 'FAILED'
            return False

    def run_time_series_analysis(self):
        """Step 5: Time Series Analysis"""
        self.print_header("STEP 5: TIME SERIES ANALYSIS")

        try:
            ts_analysis = HospitalTimeSeriesAnalysis()
            ts_analysis.run_complete_analysis()
            self.pipeline_status['time_series'] = 'SUCCESS'
            print("[SUCCESS] Time series analysis completed")
            return True
        except Exception as e:
            print(f"[FAILED] Time series analysis failed: {e}")
            self.pipeline_status['time_series'] = 'FAILED'
            return False

    def run_predictive_models(self):
        """Step 6: Train predictive models"""
        self.print_header("STEP 6: PREDICTIVE MODELING (ML)")

        try:
            predictor = DoctorPerformancePredictor()
            results = predictor.run_all_models()
            self.pipeline_status['predictive_models'] = 'SUCCESS'
            self.pipeline_status['model_auc'] = results['treatment_success']['xgb_auc']
            print("[SUCCESS] Predictive modeling completed")
            return True
        except Exception as e:
            print(f"[FAILED] Predictive modeling failed: {e}")
            self.pipeline_status['predictive_models'] = 'FAILED'
            return False

    def generate_summary_report(self):
        """Generate final pipeline summary report"""
        self.print_header("PIPELINE EXECUTION SUMMARY")

        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()

        print(f"Start Time: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"End Time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total Duration: {duration:.2f} seconds ({duration/60:.2f} minutes)")
        print("\nPipeline Status:")
        print("-" * 70)

        for step, status in self.pipeline_status.items():
            if step in ['dq_score', 'model_auc']:
                continue
            symbol = "[OK]" if status == "SUCCESS" else "[X]"
            print(f"  {symbol} {step.replace('_', ' ').title()}: {status}")

        if 'dq_score' in self.pipeline_status:
            print(f"\nData Quality Score: {self.pipeline_status['dq_score']:.2%}")

        if 'model_auc' in self.pipeline_status:
            print(f"Best Model AUC: {self.pipeline_status['model_auc']:.4f}")

        # Count successes
        successes = sum(1 for s in self.pipeline_status.values() if s == 'SUCCESS')
        total_steps = len([s for s in self.pipeline_status.values() if s in ['SUCCESS', 'FAILED']])

        print(f"\nOverall Success Rate: {successes}/{total_steps} steps completed")

        # Output locations
        print("\n" + "="*70)
        print("OUTPUT LOCATIONS")
        print("="*70)
        print(f"Raw Data: {RAW_DATA_DIR}")
        print(f"Processed Data (Star Schema): {PROCESSED_DATA_DIR}")
        print(f"Trained Models: {MODELS_DIR}")
        print(f"Reports & Visualizations: {REPORTS_DIR}")

        print("\n" + "="*70)
        print("PIPELINE EXECUTION COMPLETE!")
        print("="*70 + "\n")

    def run_complete_pipeline(self):
        """Execute the complete end-to-end pipeline"""
        self.start_time = datetime.now()

        print("\n" + "="*70)
        print("  HOSPITAL DATA ENGINEERING PIPELINE")
        print("  End-to-End Analysis of Hospital & Doctor Performance")
        print("="*70)
        print(f"  Started at: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*70)

        # Execute pipeline steps
        steps = [
            ("Data Generation", self.run_data_generation),
            ("Data Quality Validation", self.run_data_quality_validation),
            ("ETL & Star Schema Build", self.run_etl_star_schema),
            ("Exploratory Data Analysis", self.run_eda_analysis),
            ("Time Series Analysis", self.run_time_series_analysis),
            ("Predictive Modeling", self.run_predictive_models)
        ]

        for step_name, step_func in steps:
            success = step_func()
            if not success:
                print(f"\n[WARNING] {step_name} failed, but continuing with pipeline...")

        # Generate summary
        self.generate_summary_report()


def main():
    """Main entry point"""
    pipeline = HospitalDataPipeline()
    pipeline.run_complete_pipeline()


if __name__ == "__main__":
    main()
