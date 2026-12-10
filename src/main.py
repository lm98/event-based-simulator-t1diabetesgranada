import argparse
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from clinical_context import ClinicalContext, load_clinical_context, select_patients
from dataset import load_patients
from augmentations import build_augmentations
from Monitors import ReplayLogMonitor
from partitioning import cap_patients_for_hospitals, split_patients, split_patients_label_skew
from simulator import Event, PRIORITY_PATIENT_ACTIVE, PRIORITY_PATIENT_INACTIVE, Simulator
from shadowing_monitors import DecisionPointScheduler, ShadowingLogMonitor
from SimulationConfig import SimulationConfig, experiment_folder_name, load_config, save_config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def export_hospital_patient_mapping(
    mapping_dtas_dts: dict[str, list[str]],
    experiment: str,
    config: SimulationConfig,
    seed: int,
) -> None:
    rows = [
        {'hospital_id': hospital_id, 'patient_id': patient_id}
        for hospital_id, patient_ids in mapping_dtas_dts.items()
        for patient_id in patient_ids
    ]
    output_dir = Path(config.data_export_path) / experiment
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping_df = pd.DataFrame(rows).sort_values(['hospital_id', 'patient_id'])
    mapping_df.to_csv(output_dir / f'hospital_patient_mapping_seed_{seed}.csv', index=False)


def _select(
    all_patients: list[dict], clinical_context: ClinicalContext, config: SimulationConfig,
) -> tuple[list[dict], pd.Timestamp, pd.Timestamp]:
    selected = set(select_patients(
        clinical_context,
        min_days_with_measures=config.min_days_with_measures,
        require_lab_tests=config.require_lab_tests,
        require_diagnoses=config.require_diagnoses,
        require_hba1c=config.require_hba1c,
    ))
    patients = [patient for patient in all_patients if patient['patient_id'] in selected]
    if not patients:
        raise ValueError('No patient satisfies the selection criteria')
    print(f'Selected {len(patients)} of {len(all_patients)} patients')
    return (
        patients,
        min(patient['min_time'] for patient in patients),
        max(patient['max_time'] for patient in patients),
    )


def build_simulator(seed: int, exp_folder: str, config: SimulationConfig) -> Simulator:
    """
    Creates the simulator for one seed: assigns the patients to the hospitals
    (DTAs) and schedules the activation and deactivation of every patient.
    Monitors can be attached to the returned simulator before calling start().
    """
    seed_everything(seed)
    all_patients, min_time, max_time = load_patients(config.data_folder)
    clinical_context = None
    if config.clinical_data_folder is not None:
        clinical_context = load_clinical_context(config.clinical_data_folder, config.lab_result_time)
        all_patients, min_time, max_time = _select(all_patients, clinical_context, config)

    print(f'Found {len(all_patients)} patients')
    print(f'Min: {min_time}, Max: {max_time}')

    if config.iid:
        mapping_dtas_dts = split_patients(all_patients, config)
    else:
        mapping_dtas_dts = split_patients_label_skew(
            all_patients, config, config.data_folder, label_col=config.label_column,
        )

    mapping_dtas_dts = cap_patients_for_hospitals(
        mapping_dtas_dts,
        config.hospital_patient_caps,
    )

    export_hospital_patient_mapping(mapping_dtas_dts, exp_folder, config, seed)

    print('================================ Mapping hospitals-patients ================================')
    for h_id, patients in mapping_dtas_dts.items():
        print(f'Hospital ID: {h_id} has {len(patients)} patients')

    simulator = Simulator(
        exp_folder,
        min_time,
        max_time,
        config,
        seed,
        mapping_dtas_dts,
        clinical_context,
    )

    # Schedule patients activation and deactivation
    for patient in all_patients:
        payload = {'patient_id': patient['patient_id'], 'path': patient['path']}
        simulator.schedule_event(Event(
            time=patient['min_time'],
            priority=PRIORITY_PATIENT_ACTIVE,
            event_type='PATIENT_BECOMES_ACTIVE',
            payload=payload,
        ))
        simulator.schedule_event(Event(
            time=patient['max_time'],
            priority=PRIORITY_PATIENT_INACTIVE,
            event_type='PATIENT_BECOMES_INACTIVE',
            payload=payload,
        ))

    return simulator


def run_simulation(seed: int, exp_folder: str, config: SimulationConfig) -> Simulator:
    simulator = build_simulator(seed, exp_folder, config)

    # Monitors
    ReplayLogMonitor(simulator)
    if config.shadowing is not None:
        DecisionPointScheduler(simulator, build_augmentations(config.shadowing, seed))
        ShadowingLogMonitor(simulator)

    simulator.start()
    return simulator


def prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    """
    Makes sure that the results of a run are never mixed with those of a
    previous one: the output folder must be empty unless overwrite is set,
    in which case its content is removed.
    """
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise RuntimeError(
                f'Output folder {output_dir} is not empty. Remove it, choose another '
                'experiment_name or run with --set overwrite=true.'
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Event-based replay of the T1DiabetesGranada dataset with DTs and DTAs.')
    parser.add_argument(
        '--config',
        default=None,
        help='TOML file with SimulationConfig values (see configs/).',
    )
    parser.add_argument(
        '--set',
        dest='overrides',
        action='append',
        default=[],
        metavar='KEY=VALUE',
        help='Override a configuration value using TOML syntax, e.g. --set iid=true. Can be repeated.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config, args.overrides)
    exp_folder = experiment_folder_name(config)
    output_dir = Path(config.data_export_path) / exp_folder

    print(f'Running replay -> {output_dir}')
    prepare_output_dir(output_dir, config.overwrite)
    save_config(config, output_dir)

    for seed in config.seeds:
        run_simulation(seed, exp_folder, config)


if __name__ == '__main__':
    main()
