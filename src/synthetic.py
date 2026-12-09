"""
Synthetic cohort with the schema of T1DiabetesGranada, to develop and test the
experiments while access to the real dataset is pending. It writes the four
original CSV files

    <output-dir>/original/Patient_info.csv
    <output-dir>/original/Glucose_measurements.csv
    <output-dir>/original/Biochemical_parameters.csv
    <output-dir>/original/Diagnostics.csv

and <output-dir>/synthetic_ground_truth.csv with the patterns injected in each
patient (to test pattern detectors and verifiers against a known answer).

The glucose series reproduces the irregularities of FreeStyle Libre data:
automatic readings every 15 min from the start of each 14-day sensor, an extra
reading at every NFC scan, readings lost when no scan happens within the 8 h
of sensor memory, gaps between sensors, and values censored at 40/500 mg/dL.
Lab tests only have the reception date, diagnoses have no date, and some
patients have no lab tests or no diagnoses.

Usage:
    python src/synthetic.py --output-dir T1DiabetesSynthetic --patients 30
    python src/preprocess.py --dataset-dir T1DiabetesSynthetic
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from clinical_context import BIOCHEMICAL_UNITS, HBA1C

READING_INTERVAL_MIN = 15
SENSOR_DURATION_DAYS = 14
SENSOR_MEMORY_MIN = 8 * 60
GLUCOSE_MIN, GLUCOSE_MAX = 40, 500

DIAGNOSES = {
    '250.01': 'Diabetes mellitus without mention of complication, type I [juvenile type], not stated as uncontrolled',
    '250.03': 'Diabetes mellitus without mention of complication, type I [juvenile type], uncontrolled',
    '250.41': 'Diabetes with renal manifestations, type I [juvenile type], not stated as uncontrolled',
    '250.51': 'Diabetes with ophthalmic manifestations, type I [juvenile type], not stated as uncontrolled',
    '250.61': 'Diabetes with neurological manifestations, type I [juvenile type], not stated as uncontrolled',
    '362.01': 'Background diabetic retinopathy',
    '401.9': 'Unspecified essential hypertension',
    '272.4': 'Other and unspecified hyperlipidemia',
    '244.9': 'Unspecified acquired hypothyroidism',
    '579.0': 'Celiac disease',
    '278.00': 'Obesity, unspecified',
    '311': 'Depressive disorder, not elsewhere classified',
    '493.90': 'Asthma, unspecified, unspecified status',
}

# name -> (probability of being in a panel, mean, standard deviation, decimals)
LAB_PANEL = {
    'Creatinine': (0.95, 0.8, 0.2, 2),
    'Glucose': (0.95, None, None, 0),
    HBA1C: (0.85, None, None, 1),
    'Total cholesterol': (0.6, 180, 30, 0),
    'HDL cholesterol': (0.6, 58, 14, 0),
    'Triglycerides': (0.6, 90, 40, 0),
    'Creatinine (urine)': (0.5, 110, 50, 1),
    'Albumin (urine)': (0.5, 1.5, 2.0, 2),
    'Alanine transaminase (GPT)': (0.5, 20, 9, 0),
    'Gamma-glutamyl transferase (GGT)': (0.4, 22, 12, 0),
    'Potassium': (0.4, 4.4, 0.35, 1),
    'Sodium': (0.4, 140, 2.5, 0),
    'Chlorine': (0.3, 103, 2.5, 0),
    'Uric acid': (0.3, 4.5, 1.2, 1),
    'Thyrotropin (TSH)': (0.3, 2.2, 1.0, 2),
    'Insulin': (0.01, 8, 5, 1),
    'IA ANTIBODIES': (0.01, 30, 40, 1),
}
INVALID_GPT_PROBABILITY = 0.005
DAYTIME_HYPO_DAY_RATE = 0.35


@dataclass(frozen=True)
class SyntheticConfig:
    patients: int = 30
    seed: int = 0
    min_days: int = 20
    max_days: int = 120
    scans_per_day: float = 8.0
    night_scan_probability: float = 0.3
    late_sensor_probability: float = 0.3
    dawn_phenomenon_probability: float = 0.4
    nocturnal_hypo_probability: float = 0.35
    no_lab_tests_probability: float = 0.02
    no_diagnoses_probability: float = 0.3
    lab_visit_mean_days: float = 90.0


@dataclass(frozen=True)
class PatientProfile:
    patient_id: str
    sex: str
    birth_year: int
    start: pd.Timestamp
    days: int
    baseline: float
    variability: float
    dawn_phenomenon: bool
    nocturnal_hypo_night_rate: float
    scans_per_day: float


def _profile(index: int, config: SyntheticConfig, rng: np.random.Generator) -> PatientProfile:
    start = pd.Timestamp('2018-01-06') + pd.Timedelta(days=int(rng.integers(0, 3 * 365)))
    start += pd.Timedelta(minutes=int(rng.integers(0, 24 * 60)))
    has_nocturnal_hypo = rng.random() < config.nocturnal_hypo_probability
    return PatientProfile(
        patient_id=f'SYN19{index:04d}',
        sex=str(rng.choice(['F', 'M'])),
        birth_year=int(rng.integers(1936, 2006)),
        start=start,
        days=int(rng.integers(config.min_days, config.max_days + 1)),
        baseline=float(rng.normal(120, 20)),
        variability=float(rng.uniform(0.6, 1.4)),
        dawn_phenomenon=bool(rng.random() < config.dawn_phenomenon_probability),
        nocturnal_hypo_night_rate=float(rng.uniform(0.3, 0.6)) if has_nocturnal_hypo else 0.0,
        scans_per_day=float(max(1.0, rng.normal(config.scans_per_day, 3))),
    )


def _minute_of_day(minutes: np.ndarray, start: pd.Timestamp) -> np.ndarray:
    return (minutes + start.hour * 60 + start.minute) % (24 * 60)


def _glucose_curve(profile: PatientProfile, rng: np.random.Generator) -> np.ndarray:
    """True glucose (mg/dL) at every minute since profile.start."""
    total = profile.days * 24 * 60
    minutes = np.arange(total)
    minute_of_day = _minute_of_day(minutes, profile.start)
    day_index = (minutes + profile.start.hour * 60 + profile.start.minute) // (24 * 60)

    curve = np.full(total, profile.baseline)
    curve += 15 * np.sin(2 * np.pi * (minute_of_day - 9 * 60) / (24 * 60))

    if profile.dawn_phenomenon:
        dawn = np.clip((minute_of_day - 4 * 60) / 120, 0, 1) * np.clip((9 * 60 - minute_of_day) / 60, 0, 1)
        curve += 50 * dawn

    kernel_time = np.arange(0, 5 * 60)
    meal_kernel = (kernel_time / 60) * np.exp(1 - kernel_time / 60)
    meal_signal = np.zeros(total + len(kernel_time))
    for day in range(day_index.max() + 1):
        for meal_hour, amplitude in ((8, 90), (14, 110), (21, 100)):
            meal_time = day * 24 * 60 + meal_hour * 60 + int(rng.normal(0, 40))
            offset = meal_time - (profile.start.hour * 60 + profile.start.minute)
            if 0 <= offset < total:
                meal_signal[offset:offset + len(kernel_time)] += amplitude * rng.uniform(0.5, 1.5) * meal_kernel
    curve += profile.variability * meal_signal[:total]

    hypo_kernel = np.clip(np.sin(np.linspace(0, np.pi, 150)) * 1.6, 0, 1)
    day_offset = profile.start.hour * 60 + profile.start.minute
    for day in range(day_index.max() + 1):
        onsets = []
        if rng.random() < profile.nocturnal_hypo_night_rate:
            onsets.append(day * 24 * 60 + int(rng.uniform(1, 4) * 60) - day_offset)
        if rng.random() < DAYTIME_HYPO_DAY_RATE:
            onsets.append(day * 24 * 60 + int(rng.uniform(10, 20) * 60) - day_offset)
        for onset in onsets:
            if 0 <= onset and onset + len(hypo_kernel) <= total:
                nadir = rng.uniform(45, 68)
                segment = slice(onset, onset + len(hypo_kernel))
                curve[segment] = curve[segment] * (1 - hypo_kernel) + nadir * hypo_kernel

    noise = np.cumsum(rng.normal(0, 0.8, total))
    noise -= pd.Series(noise).rolling(6 * 60, min_periods=1, center=True).mean().to_numpy()
    return curve + profile.variability * noise


def _sensors(profile: PatientProfile, config: SyntheticConfig, rng: np.random.Generator) -> list[tuple[int, int]]:
    """(start, end) minutes of each sensor, with a delay before some replacements."""
    total = profile.days * 24 * 60
    sensors, start = [], 0
    while start < total:
        end = min(start + SENSOR_DURATION_DAYS * 24 * 60, total)
        sensors.append((start, end))
        delay = int(rng.exponential(24 * 60)) if rng.random() < config.late_sensor_probability else int(rng.integers(0, 30))
        start = end + delay
    return sensors


def _scan_times(profile: PatientProfile, config: SyntheticConfig, start: int, end: int, rng: np.random.Generator) -> np.ndarray:
    span = end - start
    count = rng.poisson(profile.scans_per_day * span / (24 * 60))
    scans = np.sort(rng.integers(start, end, count))
    minute_of_day = _minute_of_day(scans, profile.start)
    awake = (minute_of_day >= 7 * 60) & (minute_of_day < 23 * 60)
    keep = awake | (rng.random(len(scans)) < config.night_scan_probability)
    return scans[keep]


def _glucose_readings(
    profile: PatientProfile, config: SyntheticConfig, curve: np.ndarray, rng: np.random.Generator,
) -> pd.DataFrame:
    minutes, seconds = [], []
    for sensor_start, sensor_end in _sensors(profile, config, rng):
        automatic = np.arange(sensor_start + READING_INTERVAL_MIN, sensor_end, READING_INTERVAL_MIN)
        scans = _scan_times(profile, config, sensor_start, sensor_end, rng)
        if len(scans) == 0:
            continue
        next_scan = np.searchsorted(scans, automatic, side='left')
        uploaded = next_scan < len(scans)
        uploaded[uploaded] &= scans[next_scan[uploaded]] - automatic[uploaded] <= SENSOR_MEMORY_MIN
        sensor_second = int(rng.integers(0, 60))
        minutes.extend(automatic[uploaded])
        seconds.extend([sensor_second] * int(uploaded.sum()))
        minutes.extend(scans)
        seconds.extend(rng.integers(0, 60, len(scans)))

    minutes = np.asarray(minutes, dtype=int)
    seconds = np.asarray(seconds, dtype=int)
    order = np.lexsort((seconds, minutes))
    minutes, seconds = minutes[order], seconds[order]
    values = curve[minutes] + rng.normal(0, 4, len(minutes))
    values = np.clip(np.round(values), GLUCOSE_MIN, GLUCOSE_MAX).astype(int)
    timestamps = profile.start.floor('min') + pd.to_timedelta(minutes, unit='min') + pd.to_timedelta(seconds, unit='s')
    return pd.DataFrame({
        'Patient_ID': profile.patient_id,
        'Measurement_date': timestamps.strftime('%Y-%m-%d'),
        'Measurement_time': timestamps.strftime('%H:%M:%S'),
        'Measurement': values,
    })


def _lab_value(name: str, profile: PatientProfile, curve: np.ndarray, minute: int, rng: np.random.Generator) -> float:
    _, mean, sd, decimals = LAB_PANEL[name]
    if name == HBA1C:
        window = curve[max(0, minute - 90 * 24 * 60):max(minute, 1)]
        mean_glucose = window.mean() if len(window) else profile.baseline
        value = np.clip((mean_glucose + 46.7) / 28.7 + rng.normal(0, 0.3), 4.0, 18.0)
    elif name == 'Glucose':
        fasting = curve[min(max(minute, 0), len(curve) - 1)]
        value = max(40.0, fasting + rng.normal(0, 10))
    elif name == 'Alanine transaminase (GPT)' and rng.random() < INVALID_GPT_PROBABILITY:
        value = -4.0
    else:
        value = max(0.0, rng.normal(mean, sd))
    return round(float(value), decimals)


def _lab_tests(
    profile: PatientProfile, config: SyntheticConfig, curve: np.ndarray, rng: np.random.Generator,
) -> pd.DataFrame:
    if rng.random() < config.no_lab_tests_probability:
        return pd.DataFrame(columns=['Patient_ID', 'Reception_date', 'Name', 'Value'])
    rows = []
    visit_day = -int(rng.integers(0, 60))
    while visit_day < profile.days + 30:
        minute = visit_day * 24 * 60 + 9 * 60 - (profile.start.hour * 60 + profile.start.minute)
        reception = (profile.start + pd.Timedelta(minutes=minute)).normalize()
        for name, (probability, *_rest) in LAB_PANEL.items():
            if rng.random() < probability:
                rows.append({
                    'Patient_ID': profile.patient_id,
                    'Reception_date': reception.strftime('%Y-%m-%d'),
                    'Name': name,
                    'Value': _lab_value(name, profile, curve, min(minute, len(curve) - 1), rng),
                })
        visit_day += max(7, int(rng.exponential(config.lab_visit_mean_days)))
    return pd.DataFrame(rows, columns=['Patient_ID', 'Reception_date', 'Name', 'Value'])


def _diagnoses(profile: PatientProfile, config: SyntheticConfig, rng: np.random.Generator) -> pd.DataFrame:
    if rng.random() < config.no_diagnoses_probability:
        return pd.DataFrame(columns=['Patient_ID', 'Code', 'Description'])
    codes = ['250.01'] + list(rng.choice(list(DIAGNOSES)[1:], size=int(rng.integers(0, 5)), replace=False))
    return pd.DataFrame({
        'Patient_ID': profile.patient_id,
        'Code': codes,
        'Description': [DIAGNOSES[code] for code in codes],
    })


def _patient_info(profile: PatientProfile, glucose: pd.DataFrame, labs: pd.DataFrame, diagnoses: pd.DataFrame) -> dict:
    return {
        'Patient_ID': profile.patient_id,
        'Sex': profile.sex,
        'Birth_year': profile.birth_year,
        'Initial_measurement_date': glucose['Measurement_date'].min(),
        'Final_measurement_date': glucose['Measurement_date'].max(),
        'Number_of_days_with_measures': glucose['Measurement_date'].nunique(),
        'Number_of_measurements': len(glucose),
        'Initial_biochemical_parameters_date': labs['Reception_date'].min() if len(labs) else None,
        'Final_biochemical_parameters_date': labs['Reception_date'].max() if len(labs) else None,
        'Number_of_biochemical_parameters': len(labs),
        'Number_of_diagnostics': len(diagnoses),
    }


def _ground_truth(profile: PatientProfile, glucose: pd.DataFrame) -> dict:
    gaps = pd.to_datetime(glucose['Measurement_date'] + ' ' + glucose['Measurement_time']).diff()
    return {
        'Patient_ID': profile.patient_id,
        'baseline_mg_dl': round(profile.baseline, 1),
        'variability': round(profile.variability, 2),
        'dawn_phenomenon': profile.dawn_phenomenon,
        'nocturnal_hypo_night_rate': round(profile.nocturnal_hypo_night_rate, 2),
        'scans_per_day': round(profile.scans_per_day, 1),
        'gaps_over_17min': int((gaps > pd.Timedelta(minutes=17)).sum()),
        'gaps_over_8h': int((gaps > pd.Timedelta(hours=8)).sum()),
    }


def generate_cohort(output_dir: Path, config: SyntheticConfig = SyntheticConfig()) -> None:
    rng = np.random.default_rng(config.seed)
    original_dir = output_dir / 'original'
    original_dir.mkdir(parents=True, exist_ok=True)

    glucose_frames, lab_frames, diagnosis_frames, info_rows, truth_rows = [], [], [], [], []
    for index in range(config.patients):
        profile = _profile(index, config, rng)
        curve = _glucose_curve(profile, rng)
        glucose = _glucose_readings(profile, config, curve, rng)
        labs = _lab_tests(profile, config, curve, rng)
        diagnoses = _diagnoses(profile, config, rng)
        glucose_frames.append(glucose)
        lab_frames.append(labs)
        diagnosis_frames.append(diagnoses)
        info_rows.append(_patient_info(profile, glucose, labs, diagnoses))
        truth_rows.append(_ground_truth(profile, glucose))

    pd.DataFrame(info_rows).to_csv(original_dir / 'Patient_info.csv', index=False)
    pd.concat(glucose_frames, ignore_index=True).to_csv(original_dir / 'Glucose_measurements.csv', index=False)
    pd.concat([frame for frame in lab_frames if len(frame)], ignore_index=True).to_csv(
        original_dir / 'Biochemical_parameters.csv', index=False,
    )
    pd.concat([frame for frame in diagnosis_frames if len(frame)], ignore_index=True).to_csv(
        original_dir / 'Diagnostics.csv', index=False,
    )
    pd.DataFrame(truth_rows).to_csv(output_dir / 'synthetic_ground_truth.csv', index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate a synthetic cohort with the T1DiabetesGranada schema.')
    parser.add_argument('--output-dir', default='T1DiabetesSynthetic', type=Path)
    parser.add_argument('--patients', default=SyntheticConfig.patients, type=int)
    parser.add_argument('--seed', default=SyntheticConfig.seed, type=int)
    parser.add_argument('--min-days', default=SyntheticConfig.min_days, type=int)
    parser.add_argument('--max-days', default=SyntheticConfig.max_days, type=int)
    args = parser.parse_args()
    config = SyntheticConfig(patients=args.patients, seed=args.seed, min_days=args.min_days, max_days=args.max_days)
    generate_cohort(args.output_dir, config)
    print(f'Wrote {config.patients} synthetic patients to {args.output_dir / "original"}')


if __name__ == '__main__':
    main()
