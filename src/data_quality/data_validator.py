"""
Data Quality Validation Framework
Implements automated data quality checks and monitoring
"""
import pandas as pd
import numpy as np
from datetime import datetime
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from config.config import *


class DataQualityValidator:
    """Comprehensive data quality validation"""

    def __init__(self):
        self.validation_results = {}
        self.issues = []

    def validate_completeness(self, df, table_name, threshold=DQ_COMPLETENESS_THRESHOLD):
        """Check for missing values"""
        print(f"\nValidating completeness for {table_name}...")

        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isnull().sum().sum()
        completeness = 1 - (missing_cells / total_cells)

        result = {
            'table': table_name,
            'check': 'completeness',
            'score': round(completeness, 4),
            'threshold': threshold,
            'passed': completeness >= threshold,
            'missing_values': int(missing_cells),
            'total_cells': int(total_cells)
        }

        # Column-level completeness
        column_completeness = {}
        for col in df.columns:
            col_complete = 1 - (df[col].isnull().sum() / len(df))
            column_completeness[col] = round(col_complete, 4)

            if col_complete < threshold:
                self.issues.append({
                    'table': table_name,
                    'column': col,
                    'issue': f'Low completeness: {col_complete:.2%}',
                    'severity': 'HIGH'
                })

        result['column_completeness'] = column_completeness

        self.validation_results[f'{table_name}_completeness'] = result
        return result

    def validate_uniqueness(self, df, table_name, key_column, threshold=DQ_UNIQUENESS_THRESHOLD):
        """Check for duplicate records"""
        print(f"Validating uniqueness for {table_name}.{key_column}...")

        if key_column not in df.columns:
            return {'error': f'Column {key_column} not found'}

        total_records = len(df)
        unique_records = df[key_column].nunique()
        duplicates = total_records - unique_records
        uniqueness = unique_records / total_records

        result = {
            'table': table_name,
            'check': 'uniqueness',
            'key_column': key_column,
            'score': round(uniqueness, 4),
            'threshold': threshold,
            'passed': uniqueness >= threshold,
            'duplicates': int(duplicates),
            'total_records': int(total_records)
        }

        if uniqueness < threshold:
            self.issues.append({
                'table': table_name,
                'column': key_column,
                'issue': f'Found {duplicates} duplicate records',
                'severity': 'CRITICAL'
            })

        self.validation_results[f'{table_name}_uniqueness'] = result
        return result

    def validate_referential_integrity(self, df_child, df_parent, child_table, parent_table,
                                       child_key, parent_key):
        """Check foreign key relationships"""
        print(f"Validating referential integrity: {child_table}.{child_key} -> {parent_table}.{parent_key}...")

        if child_key not in df_child.columns or parent_key not in df_parent.columns:
            return {'error': 'Key columns not found'}

        # Remove nulls for this check
        child_values = df_child[child_key].dropna()
        parent_values = set(df_parent[parent_key].dropna())

        orphaned_records = sum(~child_values.isin(parent_values))
        total_records = len(child_values)
        integrity = 1 - (orphaned_records / total_records) if total_records > 0 else 1

        result = {
            'child_table': child_table,
            'parent_table': parent_table,
            'check': 'referential_integrity',
            'score': round(integrity, 4),
            'passed': integrity >= 0.99,
            'orphaned_records': int(orphaned_records),
            'total_records': int(total_records)
        }

        if orphaned_records > 0:
            self.issues.append({
                'table': child_table,
                'column': child_key,
                'issue': f'Found {orphaned_records} orphaned records (no matching {parent_table})',
                'severity': 'HIGH'
            })

        self.validation_results[f'{child_table}_{parent_table}_integrity'] = result
        return result

    def validate_data_types(self, df, table_name, expected_types):
        """Validate data types match expectations"""
        print(f"Validating data types for {table_name}...")

        type_issues = []
        for col, expected_type in expected_types.items():
            if col in df.columns:
                actual_type = df[col].dtype
                if not self._check_type_compatibility(actual_type, expected_type):
                    type_issues.append({
                        'column': col,
                        'expected': expected_type,
                        'actual': str(actual_type)
                    })

        result = {
            'table': table_name,
            'check': 'data_types',
            'passed': len(type_issues) == 0,
            'issues': type_issues
        }

        for issue in type_issues:
            self.issues.append({
                'table': table_name,
                'column': issue['column'],
                'issue': f"Type mismatch: expected {issue['expected']}, got {issue['actual']}",
                'severity': 'MEDIUM'
            })

        self.validation_results[f'{table_name}_types'] = result
        return result

    def validate_value_ranges(self, df, table_name, range_checks):
        """Validate numeric ranges and categorical values"""
        print(f"Validating value ranges for {table_name}...")

        range_issues = []
        for col, check in range_checks.items():
            if col not in df.columns:
                continue

            if 'min' in check and 'max' in check:
                violations = df[(df[col] < check['min']) | (df[col] > check['max'])]
                if len(violations) > 0:
                    range_issues.append({
                        'column': col,
                        'issue': f"{len(violations)} values outside range [{check['min']}, {check['max']}]"
                    })

            if 'allowed_values' in check:
                violations = df[~df[col].isin(check['allowed_values'])]
                if len(violations) > 0:
                    range_issues.append({
                        'column': col,
                        'issue': f"{len(violations)} values not in allowed set"
                    })

        result = {
            'table': table_name,
            'check': 'value_ranges',
            'passed': len(range_issues) == 0,
            'issues': range_issues
        }

        for issue in range_issues:
            self.issues.append({
                'table': table_name,
                'column': issue['column'],
                'issue': issue['issue'],
                'severity': 'MEDIUM'
            })

        self.validation_results[f'{table_name}_ranges'] = result
        return result

    def validate_date_consistency(self, df, table_name, date_checks):
        """Validate date logic (e.g., end_date > start_date)"""
        print(f"Validating date consistency for {table_name}...")

        date_issues = []
        for check_name, check_config in date_checks.items():
            col1 = check_config['before']
            col2 = check_config['after']

            if col1 in df.columns and col2 in df.columns:
                # Convert to datetime if needed
                df_check = df[[col1, col2]].copy()
                df_check[col1] = pd.to_datetime(df_check[col1], errors='coerce')
                df_check[col2] = pd.to_datetime(df_check[col2], errors='coerce')

                violations = df_check[df_check[col1] > df_check[col2]]
                if len(violations) > 0:
                    date_issues.append({
                        'check': check_name,
                        'issue': f"{len(violations)} records where {col1} > {col2}"
                    })

        result = {
            'table': table_name,
            'check': 'date_consistency',
            'passed': len(date_issues) == 0,
            'issues': date_issues
        }

        for issue in date_issues:
            self.issues.append({
                'table': table_name,
                'issue': issue['issue'],
                'severity': 'HIGH'
            })

        self.validation_results[f'{table_name}_dates'] = result
        return result

    def _check_type_compatibility(self, actual, expected):
        """Check if actual type is compatible with expected"""
        type_map = {
            'int': ['int', 'int64', 'int32'],
            'float': ['float', 'float64', 'float32'],
            'string': ['object', 'string'],
            'datetime': ['datetime64'],
            'bool': ['bool']
        }

        actual_str = str(actual).lower()
        for expected_category in type_map.get(expected, [expected]):
            if expected_category in actual_str:
                return True
        return False

    def generate_report(self, output_file=None):
        """Generate comprehensive validation report"""
        print("\n" + "="*60)
        print("DATA QUALITY VALIDATION REPORT")
        print("="*60)

        passed_checks = sum(1 for r in self.validation_results.values()
                            if isinstance(r, dict) and r.get('passed', False))
        total_checks = len(self.validation_results)

        report = {
            'timestamp': datetime.now().isoformat(),
            'summary': {
                'total_checks': total_checks,
                'passed_checks': passed_checks,
                'failed_checks': total_checks - passed_checks,
                'overall_quality_score': round(passed_checks / total_checks, 4) if total_checks > 0 else 0
            },
            'detailed_results': self.validation_results,
            'issues': self.issues
        }

        print(f"\nTotal Checks: {total_checks}")
        print(f"Passed: {passed_checks}")
        print(f"Failed: {total_checks - passed_checks}")
        print(f"Overall Quality Score: {report['summary']['overall_quality_score']:.2%}")

        if self.issues:
            print(f"\n[WARNING] Found {len(self.issues)} issues:")
            for issue in self.issues[:10]:  # Show first 10
                print(f"  [{issue['severity']}] {issue['table']}: {issue['issue']}")

        if output_file:
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
            with open(output_file, 'w') as f:
                json.dump(report, f, indent=2)
            print(f"\n[SUCCESS] Report saved to {output_file}")

        return report


def validate_hospital_data(data_dir=RAW_DATA_DIR):
    """Main validation function for all hospital data"""
    print("\nLoading data from", data_dir)

    # Load data
    doctors = pd.read_csv(os.path.join(data_dir, 'doctors.csv'))
    patients = pd.read_csv(os.path.join(data_dir, 'patients.csv'))
    appointments = pd.read_csv(os.path.join(data_dir, 'appointments.csv'))
    admissions = pd.read_csv(os.path.join(data_dir, 'admissions.csv'))
    treatments = pd.read_csv(os.path.join(data_dir, 'treatments.csv'))
    feedbacks = pd.read_csv(os.path.join(data_dir, 'feedbacks.csv'))

    validator = DataQualityValidator()

    # Completeness checks
    validator.validate_completeness(doctors, 'doctors')
    validator.validate_completeness(patients, 'patients')
    validator.validate_completeness(appointments, 'appointments')
    validator.validate_completeness(admissions, 'admissions')
    validator.validate_completeness(treatments, 'treatments')
    validator.validate_completeness(feedbacks, 'feedbacks')

    # Uniqueness checks
    validator.validate_uniqueness(doctors, 'doctors', 'doctor_id')
    validator.validate_uniqueness(patients, 'patients', 'patient_id')
    validator.validate_uniqueness(appointments, 'appointments', 'appointment_id')
    validator.validate_uniqueness(admissions, 'admissions', 'admission_id')
    validator.validate_uniqueness(treatments, 'treatments', 'treatment_id')
    validator.validate_uniqueness(feedbacks, 'feedbacks', 'feedback_id')

    # Referential integrity
    validator.validate_referential_integrity(
        appointments, doctors, 'appointments', 'doctors', 'doctor_id', 'doctor_id'
    )
    validator.validate_referential_integrity(
        appointments, patients, 'appointments', 'patients', 'patient_id', 'patient_id'
    )
    validator.validate_referential_integrity(
        treatments, appointments, 'treatments', 'appointments', 'appointment_id', 'appointment_id'
    )
    validator.validate_referential_integrity(
        feedbacks, appointments, 'feedbacks', 'appointments', 'appointment_id', 'appointment_id'
    )

    # Value range checks
    validator.validate_value_ranges(feedbacks, 'feedbacks', {
        'satisfaction_score': {'min': 1, 'max': 5}
    })
    validator.validate_value_ranges(appointments, 'appointments', {
        'wait_time_minutes': {'min': 0, 'max': 500},
        'duration_minutes': {'min': 5, 'max': 300}
    })

    # Generate report
    report_file = os.path.join(REPORTS_DIR, f'data_quality_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
    report = validator.generate_report(report_file)

    return validator, report


if __name__ == "__main__":
    validator, report = validate_hospital_data()
    print("\n[SUCCESS] Data validation completed!")
