"""
Evaluation of E2 (risk of nocturnal hypoglycemia judged in the evening) from
the logs of a replay:

- fit: fits the logistic baseline on the evening features that the
  history_14d augmentation logged for the development patients, and writes it
  as JSON for shadowing.logistic_model;
- evaluate: one row per DT and night with the outcome observed by the DT and
  the probability of every window forecaster, then the metrics on the test
  patients, over the nights where every method answered, plus one row per
  augmentation with abstentions, cost and the verdicts of its evidence claims.

The outcome of a night is the evidence of its verified or rejected forecasts;
nights the shadowing could not verify (low coverage) are left out and counted.
Thresholds are chosen on the development patients: 0.5, the one that reaches
a sensitivity of 0.8, and the one that matches the alarm rate of the reference
at 0.5. Confidence intervals resample patients, since the nights of one
patient are not independent.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nocturnal import EVENING_FEATURES, HBA1C_FEATURE, fit_logistic, is_development

FEATURE_SOURCE = 'history_14d'
TARGET_SENSITIVITY = 0.8
ECE_BINS = 10


## Logs

def _claims(run_dir: Path, seed: int) -> pd.DataFrame:
    claims = pd.read_csv(run_dir / f'claims-seed_{seed}.csv')
    claims = claims[claims['claim_type'] == 'forecast'].copy()
    parsed = claims['claim'].map(json.loads)
    claims['probability'] = parsed.map(lambda claim: claim.get('probability'))
    claims = claims[claims['probability'].notna()].copy()
    claims['observed'] = claims['evidence'].map(lambda evidence: json.loads(evidence).get('observed'))
    claims['window_start'] = pd.to_datetime(claims['window_start'])
    return claims


def _outputs(run_dir: Path, seed: int) -> pd.DataFrame:
    outputs = pd.read_csv(run_dir / f'augmentation_outputs-seed_{seed}.csv')
    outputs['details'] = outputs['details'].map(json.loads)
    outputs = outputs[outputs['details'].map(lambda details: 'window_start' in details)].copy()
    outputs['window_start'] = pd.to_datetime(outputs['details'].map(lambda details: details['window_start']))
    return outputs


def outcomes(claims: pd.DataFrame) -> pd.DataFrame:
    """Observed outcome of each night that the shadowing verified, from any method."""
    decided = claims[claims['status'].isin(['verified', 'rejected'])]
    return decided.groupby(['dt_id', 'window_start'])['observed'].first().astype(bool).rename('hypo').reset_index()


def night_table(claims: pd.DataFrame, outputs: pd.DataFrame) -> pd.DataFrame:
    """One row per DT and night: outcome (NaN if unverified) and one probability column per method."""
    nights = outputs[['dt_id', 'window_start']].drop_duplicates()
    probabilities = claims.pivot_table(index=['dt_id', 'window_start'], columns='augmentation_id', values='probability', aggfunc='first')
    table = nights.merge(outcomes(claims), on=['dt_id', 'window_start'], how='left')
    table = table.merge(probabilities.reset_index(), on=['dt_id', 'window_start'], how='left')
    return table.sort_values(['dt_id', 'window_start']).reset_index(drop=True)


## Metrics

def auroc(y: np.ndarray, p: np.ndarray) -> float:
    positives, negatives = y.sum(), len(y) - y.sum()
    if positives == 0 or negatives == 0:
        return float('nan')
    ranks = pd.Series(p).rank(method='average').to_numpy()
    return float((ranks[y].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    if y.sum() == 0:
        return float('nan')
    order = np.argsort(-p, kind='mergesort')
    y_sorted, p_sorted = y[order], p[order]
    last_of_threshold = np.r_[np.diff(p_sorted) != 0, True]
    true_positives = np.cumsum(y_sorted)[last_of_threshold]
    predicted = (np.arange(len(y)) + 1)[last_of_threshold]
    recall = true_positives / y.sum()
    precision = true_positives / predicted
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(y: np.ndarray, p: np.ndarray, bins: int = ECE_BINS) -> float:
    index = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(
        abs(y[index == b].mean() - p[index == b].mean()) * (index == b).mean()
        for b in range(bins) if (index == b).any()
    ))


def at_threshold(y: np.ndarray, p: np.ndarray, tau: float) -> dict:
    alarm = p >= tau
    tp, fp = int((alarm & y).sum()), int((alarm & ~y).sum())
    positives, negatives = int(y.sum()), int((~y).sum())
    return {
        'sensitivity': tp / positives if positives else float('nan'),
        'specificity': 1 - fp / negatives if negatives else float('nan'),
        'ppv': tp / (tp + fp) if tp + fp else float('nan'),
        'alarm_rate': float(alarm.mean()),
    }


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float = TARGET_SENSITIVITY) -> float:
    """Highest threshold whose sensitivity reaches the target."""
    if y.sum() == 0:
        return float('nan')
    candidates = np.sort(np.unique(p))[::-1]
    for tau in candidates:
        if (p[y] >= tau).mean() >= target:
            return float(tau)
    return float(candidates[-1])


def threshold_for_alarm_rate(p: np.ndarray, rate: float) -> float:
    """Lowest threshold whose alarm rate does not exceed the given one."""
    for tau in np.sort(np.unique(p)):
        if (p >= tau).mean() <= rate:
            return float(tau)
    return float('inf')


def _bootstrap(table: pd.DataFrame, method: str, reference: str, samples: int, rng: np.random.Generator) -> dict:
    groups = {dt_id: rows for dt_id, rows in table.groupby('dt_id')}
    patients = np.array(list(groups))
    differences = {'auroc': [], 'brier': []}
    for _ in range(samples):
        sample = pd.concat([groups[dt_id] for dt_id in rng.choice(patients, len(patients))])
        y = sample['hypo'].to_numpy(bool)
        differences['auroc'].append(auroc(y, sample[method].to_numpy()) - auroc(y, sample[reference].to_numpy()))
        differences['brier'].append(brier(y, sample[method].to_numpy()) - brier(y, sample[reference].to_numpy()))
    result = {}
    for name, values in differences.items():
        values = np.array(values)
        values = values[~np.isnan(values)]
        low, high = np.percentile(values, [2.5, 97.5]) if len(values) else (np.nan, np.nan)
        result[f'{name}_diff_ci_low'], result[f'{name}_diff_ci_high'] = float(low), float(high)
    return result


def evaluate(table: pd.DataFrame, methods: list[str], reference: str, split_seed: int, dev_fraction: float,
             bootstrap: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    verified = table[table['hypo'].notna()].copy()
    verified['hypo'] = verified['hypo'].astype(bool)
    common = verified.dropna(subset=methods)
    development = common['dt_id'].map(lambda dt_id: is_development(dt_id, split_seed, dev_fraction))
    dev, test = common[development], common[~development]
    summary = {
        'nights': int(len(table)),
        'unverified_nights': int(table['hypo'].isna().sum()),
        'abstentions': {method: int(verified[method].isna().sum()) for method in methods},
        'common_nights': int(len(common)),
        'dev_patients': int(dev['dt_id'].nunique()), 'dev_nights': int(len(dev)),
        'test_patients': int(test['dt_id'].nunique()), 'test_nights': int(len(test)),
        'test_prevalence': float(test['hypo'].mean()) if len(test) else float('nan'),
    }
    if test.empty or dev.empty:
        raise ValueError(f'Not enough nights to evaluate: {summary}')
    reference_rate = float((dev[reference].to_numpy() >= 0.5).mean())
    y_dev, y_test = dev['hypo'].to_numpy(), test['hypo'].to_numpy()
    weeks = test.groupby('dt_id').size() / 7

    rows, threshold_rows = [], []
    rng = np.random.default_rng(seed)
    for method in methods:
        p_dev, p_test = dev[method].to_numpy(), test[method].to_numpy()
        row = {
            'method': method,
            'auroc': auroc(y_test, p_test),
            'auprc': average_precision(y_test, p_test),
            'brier': brier(y_test, p_test),
            'ece': ece(y_test, p_test),
        }
        if method != reference and bootstrap > 0:
            row |= _bootstrap(test, method, reference, bootstrap, rng)
        rows.append(row)
        thresholds = {
            '0.5': 0.5,
            f'sensitivity_{TARGET_SENSITIVITY}': threshold_for_sensitivity(y_dev, p_dev),
            f'alarm_rate_of_{reference}': threshold_for_alarm_rate(p_dev, reference_rate),
        }
        for name, tau in thresholds.items():
            metrics = at_threshold(y_test, p_test, tau)
            alarms_per_week = float(((test[method] >= tau).groupby(test['dt_id']).sum() / weeks).mean())
            threshold_rows.append({'method': method, 'threshold': name, 'tau': tau, **metrics, 'alarms_per_patient_week': alarms_per_week})
    return pd.DataFrame(rows), pd.DataFrame(threshold_rows), summary


def augmentation_summary(run_dir: Path, seed: int) -> pd.DataFrame:
    """Per augmentation: abstentions, cost, unbacked numbers in the text, verdicts of the evidence claims."""
    outputs = _outputs(run_dir, seed)
    costs = pd.DataFrame(outputs['cost'].map(json.loads).tolist(), index=outputs.index)
    frame = pd.concat([outputs[['augmentation_id', 'claims', 'unbacked_numbers']], costs], axis=1)
    frame['abstained'] = frame['claims'] == 0
    numeric = [column for column in ('latency_s', 'context_chars', 'llm_calls', 'prompt_tokens', 'output_tokens',
                                     'tool_rounds', 'tool_calls', 'retries', 'unbacked_numbers') if column in frame]
    summary = frame.groupby('augmentation_id').agg(outputs=('claims', 'size'), abstained=('abstained', 'sum'),
                                                   **{f'mean_{column}': (column, 'mean') for column in numeric})
    claims = pd.read_csv(run_dir / f'claims-seed_{seed}.csv')
    evidence = claims[claims['claim_type'].isin(['metric', 'event_count'])]
    if not evidence.empty:
        verdicts = evidence.groupby(['augmentation_id', 'status']).size().unstack(fill_value=0).add_prefix('evidence_')
        summary = summary.join(verdicts, how='left').fillna({column: 0 for column in verdicts.columns})
    return summary.reset_index()


## Commands

def fit(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    claims, outputs = _claims(run_dir, args.seed), _outputs(run_dir, args.seed)
    source = outputs[outputs['augmentation_id'] == FEATURE_SOURCE]
    if source.empty:
        raise ValueError(f'No {FEATURE_SOURCE} outputs in {run_dir}: run it to log the evening features')
    features = pd.DataFrame(source['details'].map(lambda details: details['features']).tolist(), index=source.index)
    rows = pd.concat([source[['dt_id', 'window_start']], features], axis=1)
    rows = rows.merge(outcomes(claims), on=['dt_id', 'window_start'])
    rows = rows[rows['dt_id'].map(lambda dt_id: is_development(dt_id, args.split_seed, args.dev_fraction))]
    names = EVENING_FEATURES + ((HBA1C_FEATURE,) if args.with_hba1c else ())
    rows[list(names)] = rows[list(names)].astype(float)
    if rows['hypo'].nunique() < 2:
        raise ValueError('The development nights need both outcomes to fit the logistic baseline')
    model = fit_logistic(rows[list(names)].to_numpy(float), rows['hypo'].to_numpy(float), names, l2=args.l2)
    model.meta.update({'patients': int(rows['dt_id'].nunique()), 'split_seed': args.split_seed, 'dev_fraction': args.dev_fraction, 'run_dir': str(run_dir)})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    print(f'Fitted on {len(rows)} nights of {model.meta["patients"]} development patients -> {output}')
    print(dict(zip(names, np.round(model.coef, 3))), 'intercept', round(model.intercept, 3))


def run_evaluation(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    claims, outputs = _claims(run_dir, args.seed), _outputs(run_dir, args.seed)
    table = night_table(claims, outputs)
    methods = args.methods or sorted(claims['augmentation_id'].unique())
    if args.reference not in methods:
        raise ValueError(f'Reference {args.reference} not among the methods {methods}')
    metrics, thresholds, summary = evaluate(table, methods, args.reference, args.split_seed, args.dev_fraction, args.bootstrap, args.seed)
    table.to_csv(run_dir / f'e2_nights-seed_{args.seed}.csv', index=False)
    metrics.to_csv(run_dir / f'e2_metrics-seed_{args.seed}.csv', index=False)
    thresholds.to_csv(run_dir / f'e2_thresholds-seed_{args.seed}.csv', index=False)
    augmentations = augmentation_summary(run_dir, args.seed)
    augmentations.to_csv(run_dir / f'e2_augmentations-seed_{args.seed}.csv', index=False)
    (run_dir / f'e2_summary-seed_{args.seed}.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(metrics.round(3).to_string(index=False))
    print(thresholds.round(3).to_string(index=False))
    print(augmentations.round(3).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description='E2: nocturnal hypoglycemia risk judged in the evening.')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('fit', 'evaluate'):
        command = commands.add_parser(name)
        command.add_argument('--run-dir', required=True, help='Output folder of the replay (data/<experiment_name>).')
        command.add_argument('--seed', type=int, default=0)
        command.add_argument('--split-seed', type=int, default=0)
        command.add_argument('--dev-fraction', type=float, default=0.3)
    commands.choices['fit'].add_argument('--output', required=True, help='JSON of the fitted model.')
    commands.choices['fit'].add_argument('--with-hba1c', action='store_true', help='Add the last HbA1c (factor B).')
    commands.choices['fit'].add_argument('--l2', type=float, default=1.0)
    commands.choices['evaluate'].add_argument('--methods', nargs='*', default=None)
    commands.choices['evaluate'].add_argument('--reference', default='history_14d')
    commands.choices['evaluate'].add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args()
    fit(args) if args.command == 'fit' else run_evaluation(args)


if __name__ == '__main__':
    main()
