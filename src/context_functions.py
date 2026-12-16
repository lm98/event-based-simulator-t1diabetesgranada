"""
Context functions kappa(M, S, H_t, q): how the state of a DT becomes the input
of an augmentation (factor A of the experiments). Every kappa reads the DT
only through a TwinReader on its Model Set at the decision time, so no
condition sees data that the DT has not received, and the conditions differ
only in what they show and how:

- raw (i): the readings of the look-back window serialized day by day, with
  no derived feature;
- state (ii-a): the post-shadowing state of M: last reading and trend,
  consensus metrics on the recent and look-back windows;
- features (ii-b): state plus features computed on M by deterministic
  augmentations: hypo and severe hyper episodes, hourly profile, daily
  summary, and the prediction of a short-term predictor. Pattern verdicts are
  never shown: they are what the verifiers check;
- tools (iii): a short header and tools on the Digital Interface, which the
  agent calls to query the same data;
- tools_predictor (iv): tools plus the predictor as a tool.

Orthogonal to kappa: slow_context adds demographics, diagnoses and lab tests
(factor B); derived_knowledge adds the knowledge items in M with the status
that the shadowing function lets the augmentations see (none when verification
is off), and show_pending hides the pending ones. Only the most recent items
emitted in knowledge_window are shown, so the context does not grow with the
length of the replay. Items are shown through
their typed claim, never through the free text of the augmentation that
produced them.

A kappa renders text sections and, for the tool conditions, a ToolSet. The
instructions of the task and the output format belong to the augmentation,
not to kappa. Deterministic test augmentations read the ObservedView instead.
"""
import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np
import pandas as pd

from claims import describe
from detectors import EPISODE_THRESHOLDS, find_episodes
from model_set import KnowledgeItem, ObservedView, StorageRecord
from predictors import Predictor, build_predictor
from windows import HYPO_LEVEL_1, SENSOR_MAX, SENSOR_MIN

KAPPAS = ('raw', 'state', 'features', 'tools', 'tools_predictor')
FEATURE_EPISODES = ('hypo_l1', 'hyper_l2')
MAX_LISTED_EPISODES = 60
TIME_FORMAT = '%Y-%m-%d %H:%M'
DURATION = re.compile(r'^\s*\d+(?:\.\d+)?\s*[a-zA-Z]+\s*$')
UNCHECKED = 'unchecked'


@dataclass
class ContextSettings:
    kappa: str = 'state'
    # Factor B: demographics, diagnoses and lab tests
    slow_context: bool = True
    derived_knowledge: bool = True
    show_pending: bool = True
    # Knowledge shown: items emitted in this window, at most the most recent max_knowledge_items
    knowledge_window: str = '14D'
    max_knowledge_items: int = 30
    # Short window of the metrics, next to the look-back of the shadowing settings
    recent_window: str = '24h'
    predictor: str = 'persistence'
    # Longest span of raw readings that one tool call returns
    max_readings_span: str = '3D'

    @staticmethod
    def from_dict(values: dict) -> 'ContextSettings':
        known = {f.name for f in fields(ContextSettings)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f'Unknown shadowing.context keys: {", ".join(sorted(unknown))}')
        return ContextSettings(**values)

    def validate(self) -> None:
        if self.kappa not in KAPPAS:
            raise ValueError(f'shadowing.context.kappa must be one of {", ".join(KAPPAS)}')
        if self.max_knowledge_items < 0:
            raise ValueError('shadowing.context.max_knowledge_items must be non-negative')
        for name in ('recent_window', 'max_readings_span', 'knowledge_window'):
            if pd.Timedelta(getattr(self, name)) <= pd.Timedelta(0):
                raise ValueError(f'shadowing.context.{name} must be positive')
        build_predictor(self.predictor)

    def to_dict(self) -> dict:
        return asdict(self)


## Reading the DT

def _time(value: pd.Timestamp | np.datetime64) -> str:
    return f'{pd.Timestamp(value):{TIME_FORMAT}}'


def _span(span: pd.Timedelta) -> str:
    if span >= pd.Timedelta(days=2) and span % pd.Timedelta(days=1) == pd.Timedelta(0):
        return f'{span.days} days'
    hours = span / pd.Timedelta(hours=1)
    return f'{hours:g}h'


def _pct(fraction: float) -> float:
    return round(100 * float(fraction), 1)


class TwinReader:
    """
    Read-only queries on the Model Set of a DT at time now, as plain data.
    Windows are (start, end] and never go past now. It records the knowledge
    items it returns, for the provenance of what the augmentation produces.
    """

    def __init__(self, dt, now: pd.Timestamp, settings: ContextSettings, predictor: Predictor | None = None):
        self.dt_id = dt.dt_id
        self.now = now
        self._model = dt.model_set
        self._shadowing = dt.shadowing
        self._settings = settings
        self._predictor = predictor
        self.exposed_items: list[str] = []

    @property
    def view(self) -> ObservedView:
        return self._model.observed_view()

    @property
    def observed_until(self) -> pd.Timestamp | None:
        observed = self._model.glycemic.observed_until
        return None if observed is None else min(observed, self.now)

    def last_reading(self) -> tuple[pd.Timestamp, float] | None:
        times, values = self._model.glycemic.window(pd.Timestamp.min, self.now)
        return (pd.Timestamp(times[-1]), float(values[-1])) if len(times) else None

    def window(self, start: pd.Timestamp, end: pd.Timestamp | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
        end = self.now if end is None else min(end, self.now)
        if start >= end:
            raise ValueError(f'empty window ({_time(start)}, {_time(end)}]')
        return start, end

    def current(self) -> dict:
        last = self.last_reading()
        if last is None:
            return {'last_reading': None}
        trend = self._model.glycemic.trend(self.now)
        return {
            'last_reading_time': _time(last[0]),
            'last_reading_mg_dl': last[1],
            'minutes_since_last_reading': int((self.now - last[0]) / pd.Timedelta(minutes=1)),
            'trend_30min_mg_dl_per_min': None if trend is None else round(trend, 2),
        }

    def data_range(self) -> dict:
        glycemic = self._model.glycemic
        times, _ = glycemic.window(pd.Timestamp.min, self.now)
        return {
            'readings': len(times),
            'first_reading': _time(times[0]) if len(times) else None,
            'last_reading': _time(times[-1]) if len(times) else None,
        }

    def readings(self, start: pd.Timestamp, end: pd.Timestamp | None = None) -> list[tuple[pd.Timestamp, float]]:
        start, end = self.window(start, end)
        times, values = self._model.glycemic.window(start, end)
        return [(pd.Timestamp(t), float(v)) for t, v in zip(times, values, strict=True)]

    def metrics(self, start: pd.Timestamp, end: pd.Timestamp | None = None) -> dict:
        start, end = self.window(start, end)
        glycemic = self._model.glycemic
        result = {'start': _time(start), 'end': _time(end), 'coverage_pct': _pct(glycemic.coverage(start, end))}
        metrics = glycemic.metrics(start, end)
        if metrics is None:
            return {**result, 'readings': 0}
        return {
            **result,
            'readings': metrics.readings,
            'mean_mg_dl': round(metrics.mean, 1),
            'sd_mg_dl': round(metrics.sd, 1),
            'cv_pct': _pct(metrics.cv),
            'gmi_pct': round(metrics.gmi, 2),
            'time_in_range_70_180_pct': _pct(metrics.time_in_range),
            'time_below_70_pct': _pct(metrics.time_below_70),
            'time_below_54_pct': _pct(metrics.time_below_54),
            'time_above_180_pct': _pct(metrics.time_above_180),
            'time_above_250_pct': _pct(metrics.time_above_250),
            'readings_at_sensor_limits': metrics.censored_low + metrics.censored_high,
        }

    def episodes(self, event: str, start: pd.Timestamp, end: pd.Timestamp | None = None) -> list[dict]:
        if event not in EPISODE_THRESHOLDS:
            raise ValueError(f'unknown episode kind {event!r}: use one of {", ".join(EPISODE_THRESHOLDS)}')
        start, end = self.window(start, end)
        times, values = self._model.glycemic.window(start, end)
        extreme = 'nadir_mg_dl' if EPISODE_THRESHOLDS[event][1] == 'below' else 'peak_mg_dl'
        return [
            {
                'first_reading': _time(episode.start),
                'last_reading': _time(episode.end),
                'readings': episode.readings,
                extreme: episode.extreme,
            }
            for episode in find_episodes(times, values, event)
        ]

    def hourly_profile(self, start: pd.Timestamp, end: pd.Timestamp | None = None) -> list[dict]:
        start, end = self.window(start, end)
        times, values = self._model.glycemic.window(start, end)
        hours = pd.DatetimeIndex(times).hour.to_numpy()
        profile = []
        for hour in range(24):
            selected = values[hours == hour]
            row = {'hour': f'{hour:02d}:00-{hour:02d}:59', 'readings': len(selected)}
            if len(selected):
                p10, median, p90 = np.percentile(selected, [10, 50, 90])
                row |= {
                    'median_mg_dl': round(float(median)),
                    'p10_mg_dl': round(float(p10)),
                    'p90_mg_dl': round(float(p90)),
                    'below_70_pct': _pct((selected < HYPO_LEVEL_1).mean()),
                }
            profile.append(row)
        return profile

    def daily_summary(self, start: pd.Timestamp, end: pd.Timestamp | None = None) -> list[dict]:
        start, end = self.window(start, end)
        glycemic = self._model.glycemic
        rows = []
        day = start.floor('D')
        while day < end:
            day_start, day_end = max(day, start), min(day + pd.Timedelta(days=1), end)
            _, values = glycemic.window(day_start, day_end)
            row = {'date': f'{day:%Y-%m-%d}', 'readings': len(values), 'coverage_pct': _pct(glycemic.coverage(day_start, day_end))}
            if len(values):
                row |= {
                    'mean_mg_dl': round(float(values.mean())),
                    'min_mg_dl': float(values.min()),
                    'max_mg_dl': float(values.max()),
                    'below_70_pct': _pct((values < HYPO_LEVEL_1).mean()),
                }
            rows.append(row)
            day += pd.Timedelta(days=1)
        return rows

    def demographics(self) -> dict:
        clinical = self._model.clinical
        return {
            'sex': clinical.sex,
            'age_years': clinical.age_at(self.now),
            'diagnoses_icd9': [
                f'{row.Code} {row.Description}' for row in clinical.diagnoses.itertuples(index=False)
            ],
        }

    def lab_tests(self, name: str | None = None, latest_only: bool = False) -> list[dict]:
        labs = self._model.clinical.lab_tests
        if labs.empty:
            return []
        labs = labs[labs['available_at'] <= self.now]
        if name is not None:
            labs = labs[labs['Name'].str.lower() == name.lower()]
        if latest_only:
            labs = labs[labs['valid']].groupby('Name', sort=True).tail(1).sort_values('Name')
        return [
            {
                'date': f'{pd.Timestamp(row.Reception_date):%Y-%m-%d}',
                'test': row.Name,
                'value': float(row.Value),
                'unit': row.Unit,
                **({} if row.valid else {'invalid': True}),
            }
            for row in labs.itertuples(index=False)
        ]

    def lab_test_names(self) -> list[str]:
        labs = self._model.clinical.lab_tests
        return [] if labs.empty else sorted(set(labs.loc[labs['available_at'] <= self.now, 'Name']))

    def visible_statuses(self) -> list[str]:
        if not self._shadowing.settings.verification:
            return [UNCHECKED]
        return ['verified', 'pending'] if self._settings.show_pending else ['verified']

    def knowledge_items(self) -> list[tuple[KnowledgeItem, str]]:
        visible = []
        since = self.now - pd.Timedelta(self._settings.knowledge_window)
        for item in self._model.knowledge.in_model():
            if not since < item.provenance.emitted_at <= self.now:
                continue
            status = self._shadowing.visible_status(item)
            if status == 'pending' and not self._settings.show_pending:
                continue
            visible.append((item, status))
        visible.sort(key=lambda entry: entry[0].provenance.emitted_at)
        limit = self._settings.max_knowledge_items
        return visible[-limit:] if limit else []

    def knowledge(self, status: str | None = None) -> list[dict]:
        listed = []
        for item, visible in self.knowledge_items():
            if status is not None and visible != status:
                continue
            if item.item_id not in self.exposed_items:
                self.exposed_items.append(item.item_id)
            listed.append({
                'id': item.item_id,
                'status': visible,
                'category': item.category,
                'source': item.provenance.augmentation_id,
                'emitted_at': _time(item.provenance.emitted_at),
                'claim': describe(item.claim),
            })
        return listed

    def prediction(self, horizon: pd.Timedelta) -> dict | None:
        if self._predictor is None:
            return None
        prediction = self._predictor.predict(self.view, self.now, horizon)
        return None if prediction is None else prediction.to_dict()


## Tools on the Digital Interface

@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[..., Any]

    def schema(self) -> dict:
        """OpenAI-style function schema, accepted by Ollama, vLLM and llama.cpp."""
        return {'type': 'function', 'function': {'name': self.name, 'description': self.description, 'parameters': self.parameters}}


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict
    ok: bool
    result_chars: int


class ToolSet:
    """Tools bound to one DT at one decision time. Errors are returned to the agent, not raised."""

    def __init__(self, tools: list[Tool], reader: TwinReader):
        self._tools = {tool.name: tool for tool in tools}
        self._reader = reader
        self.calls: list[ToolCall] = []

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [tool.schema() for tool in self._tools.values()]

    def call(self, name: str, arguments: dict | str | None = None) -> str:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return self._log(name, {}, {'error': f'arguments are not valid JSON: {exc}'})
        arguments = arguments or {}
        tool = self._tools.get(name)
        if tool is None:
            return self._log(name, arguments, {'error': f'unknown tool {name!r}; available: {", ".join(self._tools)}'})
        try:
            result = tool.handler(**arguments)
        except (TypeError, ValueError) as exc:
            return self._log(name, arguments, {'error': str(exc)})
        return self._log(name, arguments, result, ok=True)

    def _log(self, name: str, arguments: dict, result: Any, ok: bool = False) -> str:
        text = json.dumps(result, default=str)
        self.calls.append(ToolCall(name, dict(arguments), ok, len(text)))
        return text


_WINDOW_PARAMETERS = {
    'start': {
        'type': 'string',
        'description': 'Start of the window, excluded: a time "YYYY-MM-DD HH:MM" or a duration before end such as "24h", "7D".',
    },
    'end': {
        'type': 'string',
        'description': 'End of the window, included: a time "YYYY-MM-DD HH:MM". Default and maximum: the current time.',
    },
}


def _parse_window(reader: TwinReader, start: str | None, end: str | None, default_span: pd.Timedelta) -> tuple[pd.Timestamp, pd.Timestamp]:
    end_time = reader.now if end is None else min(pd.Timestamp(end), reader.now)
    if start is None:
        start_time = end_time - default_span
    elif DURATION.match(start):
        start_time = end_time - pd.Timedelta(start)
    else:
        start_time = pd.Timestamp(start)
    return reader.window(start_time, end_time)


def digital_interface_tools(reader: TwinReader, settings: ContextSettings, lookback: pd.Timedelta, horizon: pd.Timedelta, with_predictor: bool) -> list[Tool]:
    max_span = pd.Timedelta(settings.max_readings_span)
    day = pd.Timedelta(days=1)

    def window_tool(name, description, query, default_span, extra=None):
        def handler(start=None, end=None, **kwargs):
            return query(*_parse_window(reader, start, end, default_span), **kwargs)
        parameters = {'type': 'object', 'properties': {**_WINDOW_PARAMETERS, **(extra or {})}, 'required': []}
        return Tool(name, description, parameters, handler)

    def readings(start, end):
        if end - start > max_span:
            raise ValueError(f'window longer than {settings.max_readings_span}: use a shorter one or get_daily_summary')
        return [[_time(t), v] for t, v in reader.readings(start, end)]

    def episodes(start, end, kind='hypo_l1'):
        return reader.episodes(kind, start, end)

    tools = [
        Tool('get_current_glucose', 'Last glucose reading received by the twin, its age and the trend of the last 30 minutes.',
             {'type': 'object', 'properties': {}, 'required': []}, reader.current),
        window_tool('get_readings', f'Glucose readings [time, mg/dL] in a window of at most {settings.max_readings_span}. '
                    f'{SENSOR_MIN} and {SENSOR_MAX} are the sensor limits. Default: last 24h.', readings, day),
        window_tool('get_metrics', 'Consensus glycemic metrics (mean, SD, CV, GMI, time in/below/above range) and data coverage '
                    'in a window. Default: last 14 days.', reader.metrics, lookback),
        window_tool('get_episodes', 'Glycemic episodes in a window: hypo_l1 (<70), hypo_l2 (<54), hyper_l1 (>180), hyper_l2 (>250). '
                    'Default: last 14 days.', episodes, lookback,
                    {'kind': {'type': 'string', 'enum': list(EPISODE_THRESHOLDS), 'description': 'Kind of episode. Default hypo_l1.'}}),
        window_tool('get_hourly_profile', 'Median, 10th and 90th percentile and time below 70 for each hour of the day. '
                    'Default: last 14 days.', reader.hourly_profile, lookback),
        window_tool('get_daily_summary', 'One row per day: readings, coverage, mean, min, max, time below 70. Default: last 14 days.',
                    reader.daily_summary, lookback),
    ]
    if settings.slow_context:
        tools += [
            Tool('get_patient_profile', 'Sex, approximate age and ICD-9-CM diagnoses of the patient.',
                 {'type': 'object', 'properties': {}, 'required': []}, reader.demographics),
            Tool('get_lab_tests', 'Lab test results received so far, with date, value and unit. '
                 f'Tests available: {", ".join(reader.lab_test_names()) or "none"}.',
                 {'type': 'object', 'properties': {
                     'name': {'type': 'string', 'description': 'Only this test. Default: every test.'},
                     'latest_only': {'type': 'boolean', 'description': 'Only the last valid result of each test.'},
                 }, 'required': []}, reader.lab_tests),
        ]
    if settings.derived_knowledge:
        statuses = reader.visible_statuses()
        tools.append(Tool(
            'get_derived_knowledge', 'Knowledge that the twin holds about the patient, produced by its augmentations, with status.',
            {'type': 'object', 'properties': {
                'status': {'type': 'string', 'enum': statuses, 'description': 'Only items with this status.'},
            }, 'required': []}, reader.knowledge,
        ))
    if with_predictor:
        tools.append(Tool(
            'predict_glucose', f'Short-term prediction of the twin\'s predictor for the next {int(horizon / pd.Timedelta(minutes=1))} minutes: '
            'whether a hypoglycemia (<70) or hyperglycemia (>180) is expected.',
            {'type': 'object', 'properties': {}, 'required': []}, lambda: reader.prediction(horizon),
        ))
    return tools


## Rendering

@dataclass(frozen=True)
class ContextSection:
    name: str
    title: str
    body: str

    def render(self) -> str:
        return f'## {self.title}\n{self.body}'


def _cell(value) -> str:
    if value is None:
        return ''
    return f'{value:g}' if isinstance(value, float) else str(value)


def _table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    if not rows:
        return '(none)'
    lines = ['| ' + ' | '.join(title for _, title in columns) + ' |', '|' + '---|' * len(columns)]
    for row in rows:
        lines.append('| ' + ' | '.join(_cell(row.get(key)) for key, _ in columns) + ' |')
    return '\n'.join(lines)


def _number(value: float) -> str:
    return f'{value:g}'


METRIC_COLUMNS = [
    ('window', 'window'), ('readings', 'readings'), ('coverage_pct', 'coverage %'), ('mean_mg_dl', 'mean'),
    ('sd_mg_dl', 'SD'), ('cv_pct', 'CV %'), ('gmi_pct', 'GMI %'), ('time_in_range_70_180_pct', 'TIR 70-180 %'),
    ('time_below_70_pct', '<70 %'), ('time_below_54_pct', '<54 %'), ('time_above_180_pct', '>180 %'),
    ('time_above_250_pct', '>250 %'),
]


@dataclass(frozen=True)
class AugmentationContext:
    dt_id: str
    time: pd.Timestamp
    view: ObservedView
    # Knowledge items shown in the sections, with the status shown
    knowledge: tuple[tuple[KnowledgeItem, str], ...]
    history: tuple[StorageRecord, ...]
    query: str | None
    digest: str
    kappa: str = ''
    sections: tuple[ContextSection, ...] = ()
    tools: ToolSet | None = None
    reader: TwinReader | None = field(default=None, repr=False)

    def text(self) -> str:
        return '\n\n'.join(section.render() for section in self.sections)

    def exposed_item_ids(self) -> tuple[str, ...]:
        """Knowledge items the augmentation has seen: in the text or returned by a tool so far."""
        ids = [item.item_id for item, _ in self.knowledge]
        if self.reader is not None:
            ids += [item_id for item_id in self.reader.exposed_items if item_id not in ids]
        return tuple(ids)


class ContextFunction(ABC):

    @abstractmethod
    def build(self, dt, time: pd.Timestamp, query: str | None = None) -> AugmentationContext:
        """Context for an augmentation of dt at time."""


class RenderedContextFunction(ContextFunction):

    def __init__(self, settings: ContextSettings, lookback: pd.Timedelta, horizon: pd.Timedelta, predictor: Predictor | None = None):
        settings.validate()
        self.settings = settings
        self.kappa = settings.kappa
        self._lookback = lookback
        self._horizon = horizon
        self._recent = pd.Timedelta(settings.recent_window)
        self._predictor = predictor or build_predictor(settings.predictor)

    def build(self, dt, time: pd.Timestamp, query: str | None = None) -> AugmentationContext:
        reader = TwinReader(dt, time, self.settings, self._predictor)
        sections = [self._header(reader)]
        tools = None
        knowledge: list[tuple[KnowledgeItem, str]] = []
        if self.kappa in ('tools', 'tools_predictor'):
            sections.append(self._available(reader))
            tools = ToolSet(digital_interface_tools(reader, self.settings, self._lookback, self._horizon, self.kappa == 'tools_predictor'), reader)
        else:
            if self.kappa == 'raw':
                sections.append(self._raw_readings(reader))
            else:
                sections += self._state(reader)
            if self.kappa == 'features':
                sections += self._features(reader)
            if self.settings.slow_context:
                sections.append(self._raw_clinical(reader) if self.kappa == 'raw' else self._clinical(reader))
            if self.settings.derived_knowledge:
                knowledge = reader.knowledge_items()
                sections.append(self._knowledge(reader))
        if query:
            sections.append(ContextSection('query', 'Question', query))
        fingerprint = json.dumps({
            'kappa': self.kappa, 'dt': dt.dt_id, 'time': str(time),
            'text': [section.render() for section in sections],
            'tools': tools.schemas() if tools is not None else [],
        }, sort_keys=True, default=str)
        return AugmentationContext(
            dt_id=dt.dt_id,
            time=time,
            view=reader.view,
            knowledge=tuple(knowledge),
            history=tuple(dt.storage.between(time - self._lookback, time)),
            query=query,
            digest=hashlib.sha256(fingerprint.encode()).hexdigest()[:16],
            kappa=self.kappa,
            sections=tuple(sections),
            tools=tools,
            reader=reader,
        )

    ## Sections

    def _header(self, reader: TwinReader) -> ContextSection:
        observed = reader.observed_until
        body = (
            f'Digital twin of patient {reader.dt_id} (type 1 diabetes, continuous glucose monitoring).\n'
            f'Current time: {reader.now:%Y-%m-%d %H:%M} ({reader.now:%A}). '
            f'Data received up to {observed:{TIME_FORMAT}}. Glucose in mg/dL; '
            f'{SENSOR_MIN} and {SENSOR_MAX} are the sensor limits (the true value may be lower or higher).'
            if observed is not None else
            f'Digital twin of patient {reader.dt_id}. Current time: {reader.now:{TIME_FORMAT}}. No data received yet.'
        )
        return ContextSection('header', 'Patient', body)

    def _raw_readings(self, reader: TwinReader) -> ContextSection:
        start = reader.now - self._lookback
        by_day: dict[pd.Timestamp, list[str]] = {}
        for timestamp, value in reader.readings(start):
            by_day.setdefault(timestamp.floor('D'), []).append(f'{timestamp:%H:%M} {_number(value)}')
        lines = []
        day = start.floor('D')
        while day < reader.now or day in by_day:
            values = by_day.get(day)
            lines.append(f'{day:%Y-%m-%d} ({day:%a}): ' + (', '.join(values) if values else 'no readings'))
            day += pd.Timedelta(days=1)
        title = f'Glucose readings ({_time(start)}, {_time(reader.now)}], time and mg/dL'
        return ContextSection('readings', title, '\n'.join(lines))

    def _state(self, reader: TwinReader) -> list[ContextSection]:
        current = reader.current()
        if current.get('last_reading_time') is None:
            now_text = 'No reading received yet.'
        else:
            trend = current['trend_30min_mg_dl_per_min']
            now_text = (
                f'Last reading {current["last_reading_time"]}: {_number(current["last_reading_mg_dl"])} mg/dL '
                f'({current["minutes_since_last_reading"]} min ago). Trend over the last 30 min: '
                + ('not available' if trend is None else f'{trend:+.2f} mg/dL per min') + '.'
            )
        windows = [(f'last {_span(self._recent)}', self._recent), (f'last {_span(self._lookback)}', self._lookback)]
        rows = []
        for label, span in windows:
            metrics = reader.metrics(reader.now - span)
            rows.append({**metrics, 'window': f'{label}: ({metrics["start"]}, {metrics["end"]}]'})
        return [
            ContextSection('current', 'Current glucose', now_text),
            ContextSection('metrics', 'Glycemic metrics', _table(rows, METRIC_COLUMNS)),
        ]

    def _features(self, reader: TwinReader) -> list[ContextSection]:
        start = reader.now - self._lookback
        sections = []
        for event in FEATURE_EPISODES:
            threshold, side = EPISODE_THRESHOLDS[event]
            episodes = reader.episodes(event, start)
            omitted = max(0, len(episodes) - MAX_LISTED_EPISODES)
            extreme = 'nadir_mg_dl' if side == 'below' else 'peak_mg_dl'
            body = _table(episodes[omitted:], [
                ('first_reading', 'first reading'), ('last_reading', 'last reading'), ('readings', 'readings'), (extreme, extreme.split('_')[0]),
            ])
            if omitted:
                body = f'({omitted} earlier episodes omitted)\n' + body
            sign = '<' if side == 'below' else '>'
            sections.append(ContextSection(
                f'episodes_{event}', f'Episodes {sign} {threshold} mg/dL, last {_span(self._lookback)}', body,
            ))
        sections.append(ContextSection('hourly_profile', f'Hourly profile, last {_span(self._lookback)}', _table(
            reader.hourly_profile(start),
            [('hour', 'hour'), ('readings', 'readings'), ('median_mg_dl', 'median'), ('p10_mg_dl', 'p10'),
             ('p90_mg_dl', 'p90'), ('below_70_pct', '<70 %')],
        )))
        sections.append(ContextSection('daily_summary', f'Daily summary, last {_span(self._lookback)}', _table(
            reader.daily_summary(start),
            [('date', 'date'), ('readings', 'readings'), ('coverage_pct', 'coverage %'), ('mean_mg_dl', 'mean'),
             ('min_mg_dl', 'min'), ('max_mg_dl', 'max'), ('below_70_pct', '<70 %')],
        )))
        prediction = reader.prediction(self._horizon)
        if prediction is None:
            body = 'No prediction: no recent reading.'
        else:
            minutes = prediction['horizon_min']
            expected = [event for event in ('hypo', 'hyper') if prediction[f'{event}_expected']]
            details = ', '.join(f'{key} {value}' for key, value in prediction.items()
                                if key not in ('predictor', 'made_at', 'horizon_min', 'hypo_expected', 'hyper_expected'))
            body = (f'Predictor {prediction["predictor"]}, next {minutes} min: '
                    + (' and '.join(expected) + ' expected' if expected else 'no hypo or hyper expected')
                    + (f' ({details}).' if details else '.'))
        sections.append(ContextSection('prediction', 'Short-term prediction', body))
        return sections

    def _demographics_text(self, reader: TwinReader) -> list[str]:
        profile = reader.demographics()
        lines = [f'Sex: {profile["sex"] or "unknown"}. Age: {profile["age_years"] or "unknown"} (from the birth year).']
        lines.append('Diagnoses (ICD-9-CM): ' + ('; '.join(profile['diagnoses_icd9']) or 'none recorded') + '.')
        return lines

    def _raw_clinical(self, reader: TwinReader) -> ContextSection:
        lines = self._demographics_text(reader) + ['Lab tests received (date, test, value, unit):']
        labs = reader.lab_tests()
        lines += [
            f'{lab["date"]}, {lab["test"]}, {_number(lab["value"])}, {lab["unit"]}' + (' (invalid)' if lab.get('invalid') else '')
            for lab in labs
        ] or ['none']
        return ContextSection('clinical', 'Clinical context', '\n'.join(lines))

    def _clinical(self, reader: TwinReader) -> ContextSection:
        lines = self._demographics_text(reader) + ['Last valid result of each lab test:']
        lines.append(_table(reader.lab_tests(latest_only=True), [('test', 'test'), ('value', 'value'), ('unit', 'unit'), ('date', 'date')]))
        return ContextSection('clinical', 'Clinical context', '\n'.join(lines))

    def _knowledge(self, reader: TwinReader) -> ContextSection:
        items = reader.knowledge()
        body = '\n'.join(
            f'- {item["id"]} [{item["status"]}] {item["claim"]} (by {item["source"]} at {item["emitted_at"]})' for item in items
        ) or '(none)'
        return ContextSection('derived_knowledge', 'Knowledge derived by the twin', body)

    def _available(self, reader: TwinReader) -> ContextSection:
        data = reader.data_range()
        lines = [f'Glucose readings received: {data["readings"]}' + (
            f', from {data["first_reading"]} to {data["last_reading"]}.' if data['readings'] else '.'
        )]
        if self.settings.slow_context:
            lines.append(f'Lab tests received: {len(reader.lab_tests())}.')
        if self.settings.derived_knowledge:
            lines.append(f'Derived knowledge items: {len(reader.knowledge_items())}.')
        lines.append('Use the tools to query the twin.')
        return ContextSection('available', 'Data available', '\n'.join(lines))


def build_context_function(settings: ContextSettings, lookback: pd.Timedelta, horizon: pd.Timedelta) -> ContextFunction:
    return RenderedContextFunction(settings, lookback, horizon)
