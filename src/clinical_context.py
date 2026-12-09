"""
Slow clinical context of the patients, from the original T1DiabetesGranada
files: Patient_info.csv, Biochemical_parameters.csv and Diagnostics.csv.

Lab tests only have the date of reception in the laboratory, so each result
is made available to the DT at a fixed time of that day (lab_result_time,
end of the day by default): a DT never sees a result before the end of the
day it was received. Diagnoses have no date and are known from the creation
of the DT.
"""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HBA1C = 'Glycated hemoglobin (Ac)'

# Table 5 of Rodriguez-Leon et al., Scientific Data 10, 916 (2023)
BIOCHEMICAL_UNITS = {
    'Potassium': 'mEq/L',
    'HDL cholesterol': 'mg/dL',
    'Gamma-glutamyl transferase (GGT)': 'U/L',
    'Creatinine': 'mg/dL',
    'Glucose': 'mg/dL',
    'Uric acid': 'mg/dL',
    'Triglycerides': 'mg/dL',
    'Alanine transaminase (GPT)': 'U/L',
    'Chlorine': 'mEq/L',
    'Thyrotropin (TSH)': 'μUI/mL',
    'Sodium': 'mEq/L',
    HBA1C: '%',
    'Total cholesterol': 'mg/dL',
    'Albumin (urine)': 'mg/dL',
    'Creatinine (urine)': 'mg/dL',
    'Insulin': 'μUI/mL',
    'IA ANTIBODIES': 'U/mL',
}

# The paper also uses these spellings (Tables 6 and 7)
NAME_ALIASES = {
    'Glycated hemoglobin (A1c)': HBA1C,
    'IA2 ANTIBODIES': 'IA ANTIBODIES',
}

LAB_COLUMNS = ['available_at', 'Reception_date', 'Name', 'Value', 'Unit', 'valid']
DIAGNOSIS_COLUMNS = ['Code', 'Description']


@dataclass(frozen=True)
class PatientContext:
    patient_id: str
    sex: str
    birth_year: int
    # Code, Description
    diagnoses: pd.DataFrame
    # available_at, Reception_date, Name, Value, Unit, valid (sorted by available_at)
    lab_tests: pd.DataFrame

    def age_at(self, time: pd.Timestamp) -> int:
        """Age in years, approximate: only the birth year is known."""
        return time.year - self.birth_year


@dataclass(frozen=True)
class ClinicalContext:
    patients: pd.DataFrame
    lab_tests: pd.DataFrame
    diagnoses: pd.DataFrame

    def for_patient(self, patient_id: str) -> PatientContext:
        info = self.patients.loc[patient_id]
        return PatientContext(
            patient_id=patient_id,
            sex=str(info['Sex']),
            birth_year=int(info['Birth_year']),
            diagnoses=self._rows(self.diagnoses, patient_id, DIAGNOSIS_COLUMNS),
            lab_tests=self._rows(self.lab_tests, patient_id, LAB_COLUMNS),
        )

    @staticmethod
    def _rows(frame: pd.DataFrame, patient_id: str, columns: list[str]) -> pd.DataFrame:
        return frame.loc[frame['Patient_ID'] == patient_id, columns].reset_index(drop=True)


def _normalise_lab_tests(labs: pd.DataFrame, lab_result_time: str) -> pd.DataFrame:
    labs = labs.copy()
    labs['Name'] = labs['Name'].replace(NAME_ALIASES)
    unknown = sorted(set(labs['Name']) - set(BIOCHEMICAL_UNITS))
    if unknown:
        raise ValueError(f'Unknown biochemical parameters: {", ".join(unknown)}')
    labs['Unit'] = labs['Name'].map(BIOCHEMICAL_UNITS)
    labs['Value'] = labs['Value'].astype(float)
    labs['valid'] = labs['Value'] >= 0
    labs['available_at'] = pd.to_datetime(labs['Reception_date']) + pd.Timedelta(lab_result_time)
    return labs.sort_values(['Patient_ID', 'available_at', 'Name'], kind='stable').reset_index(drop=True)


def load_clinical_context(original_dir: str | Path, lab_result_time: str = '23:59:59') -> ClinicalContext:
    original_dir = Path(original_dir)
    patients = pd.read_csv(original_dir / 'Patient_info.csv', dtype={'Patient_ID': str}).set_index('Patient_ID')
    labs = pd.read_csv(
        original_dir / 'Biochemical_parameters.csv',
        dtype={'Patient_ID': str, 'Reception_date': str, 'Name': str},
    )
    diagnoses = pd.read_csv(original_dir / 'Diagnostics.csv', dtype=str)
    return ClinicalContext(
        patients=patients,
        lab_tests=_normalise_lab_tests(labs, lab_result_time),
        diagnoses=diagnoses,
    )


def select_patients(
    context: ClinicalContext,
    min_days_with_measures: int = 0,
    require_lab_tests: bool = False,
    require_diagnoses: bool = False,
    require_hba1c: bool = False,
) -> list[str]:
    """Patients that satisfy every requirement, sorted by id."""
    info = context.patients
    selected = info['Number_of_days_with_measures'] >= min_days_with_measures
    if require_lab_tests:
        selected &= info['Number_of_biochemical_parameters'] > 0
    if require_diagnoses:
        selected &= info['Number_of_diagnostics'] > 0
    if require_hba1c:
        with_hba1c = set(context.lab_tests.loc[context.lab_tests['Name'] == HBA1C, 'Patient_ID'])
        selected &= info.index.isin(with_hba1c)
    return sorted(info.index[selected])
