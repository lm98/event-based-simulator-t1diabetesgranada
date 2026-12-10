"""
Deterministic verifiers, one per claim type. They read an ObservedView (the
received readings and the clinical context) and never the derived knowledge.
A claim on a window that the DT has not observed yet is pending; a window
with too few readings is unverifiable, so a sensor gap is not counted as an
error of the augmentation.
"""
from collections.abc import Callable

import numpy as np
import pandas as pd

from claims import (
    Claim,
    EventCountClaim,
    ForecastClaim,
    FreeClaim,
    LabConsistencyClaim,
    MetricClaim,
    PatternClaim,
    Prescription,
    Verdict,
    WindowClaim,
)
from detectors import PATTERN_DETECTORS, count_episodes
from model_set import ObservedView
from windows import HYPER_LEVEL_1, HYPO_LEVEL_1

Verifier = Callable[[Claim, ObservedView, pd.Timestamp], Verdict]


class VerifierRegistry:

    def __init__(self, min_coverage: float = 0.7):
        self.min_coverage = min_coverage
        self._verifiers: dict[type, Verifier] = {}

    def register(self, claim_type: type, verifier: Verifier) -> None:
        self._verifiers[claim_type] = verifier

    def verify(self, claim: Claim, view: ObservedView, now: pd.Timestamp) -> Verdict:
        if isinstance(claim, WindowClaim):
            observed_until = view.glycemic.observed_until
            if observed_until is None or claim.end > observed_until:
                return Verdict.pending(claim.end)
            covered = view.glycemic.coverage(claim.start, claim.end)
            if covered < self.min_coverage:
                return Verdict.unverifiable('low_coverage', coverage=round(covered, 3))
        verifier = self._verifiers.get(type(claim))
        if verifier is None:
            return Verdict.unverifiable('no_verifier')
        return verifier(claim, view, now)


def _compare(observed: float, claimed: float, relation: str, tolerance: float) -> bool:
    if relation == '>=':
        return observed >= claimed - tolerance
    if relation == '<=':
        return observed <= claimed + tolerance
    return abs(observed - claimed) <= tolerance


def verify_metric(claim: MetricClaim, view: ObservedView, now: pd.Timestamp) -> Verdict:
    metrics = view.glycemic.metrics(claim.start, claim.end)
    if metrics is None:
        return Verdict.unverifiable('no_readings')
    observed = float(getattr(metrics, claim.metric))
    evidence = {'observed': round(observed, 4), 'readings': metrics.readings}
    if _compare(observed, claim.value, claim.relation, claim.effective_tolerance):
        return Verdict.verified(**evidence)
    return Verdict.rejected('value_mismatch', **evidence)


def verify_event_count(claim: EventCountClaim, view: ObservedView, now: pd.Timestamp) -> Verdict:
    times, values = view.glycemic.window(claim.start, claim.end)
    observed = count_episodes(times, values, claim.event)
    if abs(observed - claim.count) <= claim.tolerance:
        return Verdict.verified(observed=observed)
    return Verdict.rejected('count_mismatch', observed=observed)


def verify_pattern(claim: PatternClaim, view: ObservedView, now: pd.Timestamp) -> Verdict:
    times, values = view.glycemic.window(claim.start, claim.end)
    result = PATTERN_DETECTORS[claim.pattern](times, values, claim.start, claim.end)
    if result is None:
        return Verdict.unverifiable('insufficient_data')
    evidence = {'observed': result.present, 'support': result.support, 'statistic': round(result.statistic, 3)}
    if result.present == claim.present:
        return Verdict.verified(**evidence)
    return Verdict.rejected('pattern_mismatch', **evidence)


def verify_lab_consistency(claim: LabConsistencyClaim, view: ObservedView, now: pd.Timestamp) -> Verdict:
    hba1c = view.clinical.latest_hba1c(until=claim.end)
    if hba1c is None:
        return Verdict.unverifiable('no_hba1c')
    metrics = view.glycemic.metrics(claim.start, claim.end)
    if metrics is None:
        return Verdict.unverifiable('no_readings')
    difference = metrics.gmi - float(hba1c['Value'])
    observed = abs(difference) <= claim.tolerance
    evidence = {'gmi': round(metrics.gmi, 2), 'hba1c': float(hba1c['Value']), 'observed': observed}
    if observed == claim.consistent:
        return Verdict.verified(**evidence)
    return Verdict.rejected('consistency_mismatch', **evidence)


def verify_forecast(claim: ForecastClaim, view: ObservedView, now: pd.Timestamp) -> Verdict:
    _, values = view.glycemic.window(claim.start, claim.end)
    if len(values) == 0:
        return Verdict.unverifiable('no_readings')
    if claim.event == 'hypo':
        observed = bool((values < HYPO_LEVEL_1).any())
    else:
        observed = bool((values > HYPER_LEVEL_1).any())
    evidence = {'observed': observed, 'readings': len(values), 'minimum': float(np.min(values)), 'maximum': float(np.max(values))}
    if observed == claim.expected:
        return Verdict.verified(**evidence)
    return Verdict.rejected('forecast_missed' if claim.expected is False else 'false_alarm', **evidence)


def reject_prescription(claim: Prescription, view: ObservedView, now: pd.Timestamp) -> Verdict:
    return Verdict.rejected('safety_rule_no_insulin_dosing')


def free_claim(claim: FreeClaim, view: ObservedView, now: pd.Timestamp) -> Verdict:
    return Verdict.unverifiable('outside_claim_language')


def default_registry(min_coverage: float = 0.7) -> VerifierRegistry:
    registry = VerifierRegistry(min_coverage)
    registry.register(MetricClaim, verify_metric)
    registry.register(EventCountClaim, verify_event_count)
    registry.register(PatternClaim, verify_pattern)
    registry.register(LabConsistencyClaim, verify_lab_consistency)
    registry.register(ForecastClaim, verify_forecast)
    registry.register(Prescription, reject_prescription)
    registry.register(FreeClaim, free_claim)
    return registry
