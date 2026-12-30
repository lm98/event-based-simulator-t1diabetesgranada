# Event-based simulator of DTs and DTAs on T1DiabetesGranada

Discrete-event simulator that replays the glucose measurements of the
T1DiabetesGranada dataset over time. Every patient has a Digital Twin (DT) that
receives the patient's measurements as simulated time advances, and the DTs of
the patients of the same hospital are grouped in a Digital Twin Aggregate (DTA).
Monitors observe the simulation and can schedule new events.

The simulator only replays the data: there is no learning, retraining policy or
drift detection. Those belong to the experiments built on top of it, as
monitors and custom events (see [Extending the simulator](#extending-the-simulator)).

## Requirements

Python 3.12 and [Poetry](https://python-poetry.org/):

```bash
poetry install
```

## Dataset and labelling

The T1DiabetesGranada dataset is not redistributed. Once access has been
granted, place the original files in `T1DiabetesGranada/original/` and build the
per-patient labeled files used by the simulator:

```bash
poetry run python src/preprocess.py --dataset-dir T1DiabetesGranada
```

This writes `T1DiabetesGranada/split/` (rows of each patient) and
`T1DiabetesGranada/split-labeled/` (with the labels). The label of each
measurement (`target_any_within_t`) is `hypo` if one of the next 4 measurements
(60 min) is below 70 mg/dL, otherwise `hyper` if one is above 180 mg/dL,
otherwise `normal`. The last 4 measurements of each patient have no label.
The other label columns are `current_class` (class of the measurement itself)
and `target_point_t` (class of the measurement 4 steps ahead).

### Time-window labels

The horizon of `target_any_within_t` is counted in rows, as in FGCS. NFC scans
add extra readings and the sensor can leave gaps, so 4 rows are not always
60 minutes. `preprocess.py` also writes the same label on a window in minutes
(`src/windows.py`), for claims about time that a verifier has to check:

- `target_any_within_60min`: `hypo` / `hyper` / `normal` on the readings in
  (t, t + 60 min]; missing when the window ends after the last reading or
  contains no reading;
- `future_readings_within_60min`, `coverage_within_60min`: how many readings
  the window has, and the fraction of its 15-min slots with a reading.

Replay it with `--set 'label_column="target_any_within_60min"' --set 'label_horizon="60min"'`:
the label becomes observable at t + 60 min. `src/windows.py` also has the
consensus glycemic metrics (TIR, TBR < 70/54, TAR > 180/250, CV, GMI) and
counts the values censored at the sensor limits (40 and 500 mg/dL).

### Clinical context

With `clinical_data_folder` (e.g. `T1DiabetesGranada/original`) each DT also
gets the slow context of its patient (`dt.context`, from
`src/clinical_context.py`):

- sex, birth year and ICD-9-CM diagnoses, known from the creation of the DT
  (diagnoses have no date);
- lab tests, with their unit (Table 5 of the dataset paper) and a `valid` flag
  (negative values are invalid). Only the reception date is known, so a result
  is available at `lab_result_time` of that day (`23:59:59` by default): it
  arrives in `update.lab_tests` at the first `SYNC` after that, and
  `dt.lab_tests` returns everything received so far. Results available after
  the last glucose measurement of a patient are not delivered.

The patients can be selected with `min_days_with_measures`,
`require_lab_tests`, `require_diagnoses` and `require_hba1c`.

### Synthetic cohort

Until access to the dataset is granted, `src/synthetic.py` generates a cohort
with the same four CSV files and the same irregularities (extra readings at
NFC scans, readings lost when no scan happens within the 8 h of sensor memory,
gaps between sensors, censored values, lab tests with only a date, patients
without lab tests or diagnoses). It also writes `synthetic_ground_truth.csv`
with the patterns injected in each patient (dawn phenomenon, rate of nights
with hypoglycemia, scans per day, gaps), to test pattern detectors and
verifiers against a known answer.

```bash
poetry run python src/synthetic.py --output-dir T1DiabetesSynthetic --patients 30
poetry run python src/preprocess.py --dataset-dir T1DiabetesSynthetic
poetry run python src/main.py --config configs/replay-synthetic.toml
```

## Concepts

| Component | File | Role |
| --- | --- | --- |
| `Simulator`, `Event`, `EventQueue` | `src/simulator.py` | event loop ordered by (time, priority), FIFO among ties |
| `DT` | `src/DT.py` | twin of a patient: receives the patient's data at each synchronisation |
| `DTAggregate` | `src/DTAggregate.py` | twin of a hospital: groups its DTs and exposes its local data set |
| `Monitor` | `src/simulator.py`, `src/Monitors.py` | observer notified after every event (`on_start`, `on_event`, `on_finish`) |

Built-in events (at the same instant they are processed in this order):

| Event | Priority | Effect |
| --- | --- | --- |
| `PATIENT_BECOMES_ACTIVE` | 0 | at the first measurement of a patient: the DT is created and registered in its DTA |
| `SYNC` | 1 | every `sync_interval`: each DT receives the data acquired since its previous synchronisation |
| `PATIENT_BECOMES_INACTIVE` | 2 | at the last measurement of a patient: the DT leaves the active DTs of its DTA |

Custom events should use a priority >= 3 to be processed after the
synchronisation of the same instant.

At each `SYNC` at time *t*, a DT receives a `DTUpdate` with:

- `measurements`: the measurements with timestamp in (previous sync, *t*];
- `labels`: the rows whose label became observable in (previous sync, *t*].
  A label looks `label_horizon_steps` rows ahead, so the label of a row is
  observable only once the row `label_horizon_steps` positions later has been
  acquired (column `label_observed_at`).

No DT ever sees data from the future, and every measurement and label is
received exactly once (the last measurements of a deactivated patient arrive at
the next `SYNC`). The updates of the last synchronisation are in
`simulator.state.last_updates`; `dt.measurements` / `dt.labeled_measurements`
return everything received so far, and `dta.measurements()` /
`dta.labeled_measurements()` the local data set of a hospital (with a `dt_id`
column; it includes the patients that are no longer active when
`retain_inactive_patient_data` is true).

Synchronisations are aligned to multiples of `sync_interval` (e.g. midnight for
`1D`), with a last one at the end of the dataset.

## Model Set and extended shadowing

With a `[shadowing]` table in the configuration (see
`configs/shadowing-synthetic.toml`) every DT becomes a Human Digital Twin with a
Model Set, a Storage and an extended shadowing function σ(s, e), e ∈ {e_PT, e_AUG}.
Without it the simulator only replays the data, as in FGCS.

| Component | File | Role |
| --- | --- | --- |
| `GlycemicState`, `ClinicalContextModel`, `DerivedKnowledge` | `src/model_set.py` | the three models of M: received readings, slow context, knowledge from the augmentations with provenance and status |
| `Storage` | `src/model_set.py` | append-only log of events and verdicts (the history H_t) |
| claims | `src/claims.py` | closed set of typed claims: `MetricClaim`, `EventCountClaim`, `PatternClaim`, `LabConsistencyClaim`, `ForecastClaim`, `Prescription`, `FreeClaim` |
| detectors | `src/detectors.py` | operational definitions of episodes, nocturnal hypoglycemia and dawn phenomenon |
| verifiers | `src/verifiers.py` | one deterministic verifier per claim type; they read an `ObservedView` and never the derived knowledge |
| `ShadowingFunction` | `src/shadowing.py` | immediate and deferred verification, write-back policy, reliability R_t |
| `ContextFunction`, `TwinReader`, `ToolSet` | `src/context_functions.py` | the context functions κ (factor A), the read-only queries on M they share and the tools of the Digital Interface |
| `Predictor` | `src/predictors.py` | short-term predictor shown by κ (`persistence` until the LSTM) |
| `Augmentation` | `src/augmentations.py` | interface of the augmentations, with two test augmentations (`oracle`, `faulty`) |
| `DecisionPointScheduler`, `ShadowingLogMonitor` | `src/shadowing_monitors.py` | `AUGMENTATION` events (priority 3) and the logs |

At each `SYNC` the DT applies σ to the `DTUpdate` (e_PT): it updates the
observed state and resolves the pending claims whose window has been observed.
Every `decision_interval`, each active DT with at least `warmup` of data runs
the augmentations through the context function and applies their output
(e_AUG): each claim gets a verdict (`verified`, `pending`, `rejected`,
`unverifiable`). A claim on a window that has not been observed is pending
until the DT receives it; a window with less than `min_coverage` of its 15-min
slots is unverifiable, so sensor gaps are not counted as errors. An insulin
dose in the text becomes a rejected `Prescription`.

Write-back: with `verification = true` verified and pending claims enter the
derived knowledge, rejected and unverifiable ones stay in the Storage, and a
pending claim rejected later leaves the model. With `verification = false`
every claim enters the model unchecked, while the verifiers still run, so the
false knowledge in the model is measured the same way in both settings.

```bash
poetry run python src/main.py --config configs/shadowing-synthetic.toml
poetry run python src/main.py --config configs/shadowing-synthetic.toml --set 'shadowing={verification=false}'
```

The run also writes `claims-seed_<s>.csv` (one row per claim: type, category,
augmentation, verdicts, when it entered and left the model, injected faults),
`augmentation_outputs-seed_<s>.csv` and `reliability-seed_<s>.csv` (cumulative
R_t of each augmentation by day).

### Context functions

The `[shadowing.context]` table chooses how the state of the DT becomes the
input of the augmentations (`src/context_functions.py`). Every κ reads the
Model Set at the decision time through a `TwinReader`, never past that time,
so the conditions differ only in what they show:

| `kappa` | Condition | Content |
| --- | --- | --- |
| `raw` | (i) | readings of the look-back window, day by day (`HH:MM value`), no derived feature |
| `state` | (ii-a) | last reading and 30-min trend, consensus metrics on `recent_window` and on the look-back |
| `features` | (ii-b) | `state` plus hypo (< 70) and severe hyper (> 250) episodes, hourly profile, daily summary and the prediction of `predictor`; never the verdicts of the pattern detectors |
| `tools` | (iii) | a short header and tools on the Digital Interface: current glucose, readings (at most `max_readings_span`), metrics, episodes, hourly profile, daily summary, patient profile, lab tests, derived knowledge |
| `tools_predictor` | (iv) | `tools` plus `predict_glucose` |

Orthogonal options: `slow_context` (factor B: sex, age, ICD-9 diagnoses, lab
tests, all received lab results in `raw`, the last valid one of each test
otherwise); `derived_knowledge` and `show_pending` (the items in M emitted in
`knowledge_window`, at most the `max_knowledge_items` most recent, with the
status σ lets the augmentations see, `unchecked` without verification). An
item is shown through its typed claim, never through the free text of the
augmentation that produced it.

κ renders text sections (`context.text()`) and, for the tool conditions, a
`ToolSet` with OpenAI-style schemas (`context.tools.schemas()`, accepted by
Ollama, vLLM and llama.cpp) whose `call(name, arguments)` returns JSON and
reports errors to the agent instead of raising. The instructions of the task
and the output format belong to the augmentation. The knowledge items the
augmentation has seen, in the text or through a tool, become the
`context_item_ids` of its claims. Each output records `kappa`,
`context_chars` and, with tools, `tool_calls` in its cost.

```bash
poetry run python src/main.py --config configs/shadowing-synthetic.toml --set 'shadowing={context={kappa="raw", slow_context=false}}'
```

### E2: nocturnal hypoglycemia risk judged in the evening

`configs/e2-nocturnal-synthetic.toml` places the decision points at 22:00
(`decision_offset = "22h"`) and has each window forecaster emit one
`ForecastClaim` with a `probability` on `forecast_window` (offsets from
midnight of the decision day: `["24h", "30h"]` is 00:00-06:00 of the coming
night). The claim stays pending until the DT has observed the night and is
then verified like any forecast; `expected` is `probability >= 0.5`.

| Augmentation | Probability | Abstains |
| --- | --- | --- |
| `history_14d` | Laplace-smoothed share of the past nights (same window, whole days back) with a reading < 70, over `lookback` | fewer than `history_min_nights` nights with coverage >= `min_coverage` |
| `history_all` | the same over the whole history | as above |
| `logistic` | logistic regression on the evening features (history rate, glucose now, 30-min trend, minimum since 06:00, hypo episodes since 06:00, mean of the last 4 h; HbA1c with `--with-hba1c`), missing values set to the development mean | never |

Every window forecaster logs its features in the `details` column of
`augmentation_outputs-seed_<s>.csv`. Patients are split once into development
(30 %, fitting, thresholds, prompt tuning) and test by a hash of their id
(`src/nocturnal.py`). `src/e2_evaluate.py` fits the logistic baseline and
evaluates on the test patients, over the nights where every method answered:
AUROC, AUPRC, Brier, ECE, AUROC and Brier differences from the reference with
patient-level bootstrap intervals, and sensitivity, specificity, PPV and alarms
per patient-week at 0.5, at the threshold reaching sensitivity 0.8 on
development and at the alarm rate of the reference.

```bash
poetry run python src/main.py --config configs/e2-nocturnal-synthetic.toml
poetry run python src/e2_evaluate.py fit --run-dir data/e2-nocturnal-synthetic --output data/e2-logistic.json
poetry run python src/main.py --config configs/e2-nocturnal-synthetic.toml --set overwrite=true \
  --set 'shadowing={augmentations=["history_14d","history_all","logistic"],logistic_model="data/e2-logistic.json"}'
poetry run python src/e2_evaluate.py evaluate --run-dir data/e2-nocturnal-synthetic
```

The operational LLM (`llm`, `src/operational_llm.py`) answers the same
question through κ. It runs on a local [Ollama](https://ollama.com) server,
configured in `[shadowing.llm]` (`model`, `host`, `temperature`, `seed`,
`num_ctx`, `think`, `max_tool_rounds`, `max_retries`, `evidence`). Its answer
is JSON constrained by a schema: a probability, a rationale and at most three
supporting claims about past data (a metric or a count of episodes), verified
by σ like the forecast. With a tool κ the model first calls the Digital
Interface tools, then gives the JSON. An answer that does not parse is
regenerated at most `max_retries` times; then the augmentation abstains. Each
output records LLM calls, prompt and output tokens, tool rounds and retries in
its cost; `e2_evaluate.py evaluate` adds a per-augmentation summary with these
costs and the verdicts of the evidence. Factor D uses `gemma4:e4b` and
`medgemma2:latest` (E4B, same base and size, medical adaptation) and
`gemma4:12b` (size); all three support tool calling.

```bash
ollama pull gemma4:e4b
poetry run python src/main.py --config configs/e2-nocturnal-synthetic.toml --set overwrite=true \
  --set 'shadowing={augmentations=["history_14d","history_all","logistic","llm"],logistic_model="data/e2-logistic.json",llm={model="gemma4:e4b"},context={kappa="features"}}'
```

In the synthetic cohort a night has a hypoglycemia with a fixed probability
per patient, independent of the evening, so the historical frequency is the
best possible predictor there: the synthetic run tests the pipeline only.

## Running a replay

Every run is described by a TOML file with `SimulationConfig` values (see
`src/SimulationConfig.py` for all the options and their defaults):

```bash
poetry run python src/main.py --config configs/replay.toml
# values can be overridden from the command line (TOML syntax, tables are merged recursively)
poetry run python src/main.py --config configs/replay.toml --set iid=true --set 'sync_interval="6h"'
```

Main options:

- `sync_interval`: time between two synchronisations (`1D`, `6h`, `15min`, ...);
- `label_column`, `label_horizon_steps`: label used and how many rows it looks
  ahead (`4` for `target_any_within_t` and `target_point_t`, `0` for `current_class`);
- `number_of_hospitals`, `iid` (random split, or label-skew split when false),
  `hospital_patient_caps`: assignment of the patients to the DTAs;
- `retain_inactive_patient_data`: keep the data of inactive patients in the
  local data set of their DTA;
- `seeds`, `experiment_name`, `data_folder`, `data_export_path`, `overwrite`.

## Outputs

Results are written to `data/<experiment folder>/`, whose name is derived from
the configuration unless `experiment_name` is set. A run refuses to write into
a non-empty folder (use `--set overwrite=true` to replace it). The folder contains:

- `config.json`: the full configuration and the git commit used;
- `hospital_patient_mapping_seed_<s>.csv`: patients of each hospital;
- `replay_log-seed_<s>.csv` (`ReplayLogMonitor`): one row per synchronisation
  and DTA with active DTs, new measurements, new labels (also per class) and
  size of the local data set.

## Extending the simulator

`build_simulator` (in `src/main.py`) creates the simulator, assigns the patients
to the DTAs and schedules their activation; monitors are attached before
`start()`. A monitor reacts to events and can schedule new ones, whose handler
is registered on the simulator:

```python
import pandas as pd

from main import build_simulator
from simulator import Event, Monitor


class WeeklyCheckMonitor(Monitor):

    def on_start(self):
        self._schedule(self._simulator.starting_time)

    def on_event(self, event):
        if event.event_type == 'SYNC':
            for dt_id, update in self._simulator.state.last_updates.items():
                ...  # e.g. inference on update.measurements, error on update.labels
        elif event.event_type == 'WEEKLY_CHECK':
            for dta_id, dta in self._simulator.dtas.items():
                data = dta.labeled_measurements()  # local data set of the hospital
                ...
            self._schedule(event.time)

    def _schedule(self, after):
        self._simulator.schedule_event(Event(
            time=after + pd.Timedelta(days=7), priority=3, event_type='WEEKLY_CHECK',
        ))


simulator = build_simulator(seed, exp_folder, config)
simulator.register_handler('WEEKLY_CHECK', lambda event: None)
WeeklyCheckMonitor(simulator)
simulator.start()
```

## Docker

```bash
docker compose up --build replay
```

The dataset and the results folder are mounted as volumes (see
`docker-compose.yml`).

## Tests

```bash
poetry run python -m unittest discover -s tests -t .
```
