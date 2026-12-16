import json
import subprocess
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

import pandas as pd

from dataset import DEFAULT_LABEL_COLUMN
from preprocess import HORIZON_STEPS
from shadowing import ShadowingSettings


@dataclass
class SimulationConfig:
    ## Experiment
    # Name of the output folder inside data_export_path. When None it is derived
    # from the configuration (see experiment_folder_name).
    experiment_name: str | None = None
    data_folder: str = 'T1DiabetesGranada/split-labeled'
    data_export_path: str = 'data'
    # Remove the content of a non-empty output folder instead of refusing to run
    overwrite: bool = False
    seeds: list[int] = field(default_factory=lambda: [0])

    ## Replay
    # Time between two synchronisations of the DTs with their patients
    # (pandas Timedelta string, e.g. '1D', '6h', '15min').
    sync_interval: str = '1D'
    label_column: str = DEFAULT_LABEL_COLUMN
    # Number of future rows the label looks at (4 x 15 min = 60 min for the
    # labels of preprocess.py): a label becomes observable only once those rows
    # have been acquired. Use 0 for labels that do not look ahead (current_class).
    label_horizon_steps: int = HORIZON_STEPS
    # Horizon of a label computed on a time window (pandas Timedelta string,
    # '60min' for target_any_within_60min): the label becomes observable at the
    # end of the window. When set, label_horizon_steps is ignored.
    label_horizon: str | None = None

    ## Clinical context (Patient_info, Biochemical_parameters, Diagnostics)
    # Folder with the original CSV files, e.g. 'T1DiabetesGranada/original'.
    # When None the DTs only receive glucose measurements.
    clinical_data_folder: str | None = None
    # Time of day at which a lab result is available (only the date is known)
    lab_result_time: str = '23:59:59'
    # Patient selection (requires clinical_data_folder)
    min_days_with_measures: int = 0
    require_lab_tests: bool = False
    require_diagnoses: bool = False
    require_hba1c: bool = False

    ## DTAs (hospitals) and partitioning of the patients
    number_of_hospitals: int = 10
    # True: random split; False: label-skew split (patients sorted by event ratio)
    iid: bool = False
    # e.g. {'Hospital-0': 5, 'Hospital-1': 5} for a quantity-skew setting
    hospital_patient_caps: dict[str, int] = field(default_factory=dict)
    # Keep the data of patients that are no longer active in the local data set
    # of their DTA.
    retain_inactive_patient_data: bool = True

    ## Model Set and extended shadowing ([shadowing] table, see src/shadowing.py)
    # When None the DTs only replay the data, as in FGCS.
    shadowing: ShadowingSettings | None = None

    def __post_init__(self):
        if isinstance(self.shadowing, dict):
            self.shadowing = ShadowingSettings.from_dict(self.shadowing)


def _parse_value(raw: str):
    """Parses a CLI override value with TOML syntax, falling back to a plain string."""
    try:
        return tomllib.loads(f'value = {raw}')['value']
    except tomllib.TOMLDecodeError:
        return raw


def validate_config(config: SimulationConfig) -> None:
    if not config.seeds:
        raise ValueError('At least one seed is required')
    if config.number_of_hospitals <= 0:
        raise ValueError('number_of_hospitals must be greater than zero')
    if config.label_horizon_steps < 0:
        raise ValueError('label_horizon_steps must be non-negative')
    if config.label_horizon is not None and pd.Timedelta(config.label_horizon) <= pd.Timedelta(0):
        raise ValueError('label_horizon must be positive')
    selection = (
        config.min_days_with_measures > 0 or config.require_lab_tests
        or config.require_diagnoses or config.require_hba1c
    )
    if selection and config.clinical_data_folder is None:
        raise ValueError('Selecting patients requires clinical_data_folder')
    lab_result_time = pd.Timedelta(config.lab_result_time)
    if not pd.Timedelta(0) <= lab_result_time < pd.Timedelta(days=1):
        raise ValueError('lab_result_time must be a time of day (HH:MM:SS)')
    try:
        sync_interval = pd.Timedelta(config.sync_interval)
    except ValueError as exc:
        raise ValueError(f'Invalid sync_interval {config.sync_interval!r}: {exc}') from None
    if sync_interval <= pd.Timedelta(0):
        raise ValueError('sync_interval must be positive')
    if config.shadowing is not None:
        config.shadowing.validate()


def _merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        merged[key] = _merge(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
    return merged


def load_config(path: str | None = None, overrides: list[str] | None = None) -> SimulationConfig:
    """
    Builds a SimulationConfig from an optional TOML file and optional KEY=VALUE
    overrides (values use TOML syntax, e.g. iid=true, seeds=[0,1,2],
    sync_interval="6h", hospital_patient_caps={Hospital-0=5}). A table value
    is merged into the table of the file, recursively: shadowing={verification=false}
    changes only that key, shadowing={context={kappa="raw"}} only kappa.
    """
    values = {}
    if path is not None:
        with open(path, 'rb') as config_file:
            values.update(tomllib.load(config_file))

    for override in overrides or []:
        key, separator, raw_value = override.partition('=')
        if not separator:
            raise ValueError(f'Invalid override {override!r}: expected KEY=VALUE')
        key, value = key.strip(), _parse_value(raw_value.strip())
        if isinstance(value, dict) and isinstance(values.get(key), dict):
            value = _merge(values[key], value)
        values[key] = value

    known_fields = {f.name for f in fields(SimulationConfig)}
    unknown_fields = set(values) - known_fields
    if unknown_fields:
        raise ValueError(f'Unknown configuration keys: {", ".join(sorted(unknown_fields))}')

    config = SimulationConfig(**values)
    validate_config(config)
    return config


def experiment_folder_name(config: SimulationConfig) -> str:
    if config.experiment_name:
        return config.experiment_name

    parts = ['replay', 'IID' if config.iid else 'NonIID', f'{config.number_of_hospitals}DTAs']
    if config.hospital_patient_caps:
        parts.append('LowDataHospitals')
    return '-'.join(parts)


def config_to_dict(config: SimulationConfig) -> dict:
    values = {f.name: getattr(config, f.name) for f in fields(config)}
    if config.shadowing is not None:
        values['shadowing'] = config.shadowing.to_dict()
    return values


def git_revision() -> dict:
    try:
        commit = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ['git', 'status', '--porcelain', '--untracked-files=no'],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return {'commit': commit, 'dirty': bool(status)}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': 'unknown', 'dirty': None}


def save_config(config: SimulationConfig, output_dir: Path) -> None:
    payload = {
        'config': config_to_dict(config),
        'git': git_revision(),
    }
    (output_dir / 'config.json').write_text(json.dumps(payload, indent=2, default=str))
