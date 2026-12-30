"""
The operational LLM of E2: at each decision point it reads the DT through
kappa and estimates the risk of a hypoglycemia in forecast_window (00:00-06:00
of the coming night, judged at 22:00). Its answer is JSON constrained by a
schema: a probability, a short rationale and at most three supporting claims
about past data. The augmentation turns it into a ForecastClaim with the
probability (expected = probability >= 0.5) plus MetricClaim / EventCountClaim
evidence, all verified by the shadowing function like any other claim.

With a tool kappa the model first calls the Digital Interface tools, without
the schema (a constrained output would forbid tool calls), for at most
max_tool_rounds rounds; then it is asked for the final JSON. An answer that
does not parse is regenerated at most max_retries times, with the error
shown; after that the augmentation abstains. The window of the forecast is
fixed by the augmentation, never by the model.
"""
import json

import pandas as pd

from augmentations import Augmentation, WindowForecastAugmentation
from claims import Claim, EventCountClaim, ForecastClaim, MetricClaim, describe
from context_functions import AugmentationContext
from llm import ChatClient, OllamaClient
from shadowing import AugmentationOutput, ShadowingSettings

THRESHOLD = 0.5
TIME_FORMAT = '%Y-%m-%d %H:%M'
EVIDENCE_METRICS = {
    # metric in the answer -> (MetricClaim metric, factor from the answer to the claim)
    'mean_mg_dl': ('mean', 1.0),
    'time_below_70_pct': ('time_below_70', 0.01),
    'time_below_54_pct': ('time_below_54', 0.01),
    'time_in_range_70_180_pct': ('time_in_range', 0.01),
    'cv_pct': ('cv', 0.01),
}
EVIDENCE_EVENTS = ('hypo_l1', 'hypo_l2')
MAX_EVIDENCE = 3

SYSTEM_PROMPT = """You are a component of the digital twin of a person with type 1 diabetes.
At {now} you estimate the risk that at least one glucose reading below 70 mg/dL
occurs between {start} and {end}.
Use only the data in the context or returned by the tools. Consider how often
recent nights had readings below 70 mg/dL and what today's evening looks like
(current glucose and trend, today's lows and highs, the clinical context if shown,
and the outcome of your previous forecasts if shown).
Give a probability between 0 and 1 in steps of 0.05.
{evidence}Never recommend insulin doses or other treatment changes.
{answer}"""
EVIDENCE_TEXT = """You may support it with at most 3 facts about past data, each as a typed claim on a window
(start, end] that ends at or before {now}: a metric with its value as shown in the context
(mg/dL or percent), or a number of episodes below 70 (hypo_l1) or 54 (hypo_l2) mg/dL.
"""
ANSWER_TEXT = 'Answer only with JSON that matches the schema.'
TOOLS_ANSWER_TEXT = 'Call the tools you need first. When asked for the final answer, answer only with JSON that matches the schema.'
FINAL_REQUEST = 'Give the final answer now, only as JSON that matches the schema.'


def output_schema(with_evidence: bool) -> dict:
    window = {'start': {'type': 'string', 'description': 'YYYY-MM-DD HH:MM'}, 'end': {'type': 'string', 'description': 'YYYY-MM-DD HH:MM'}}
    properties = {
        'probability': {'type': 'number', 'minimum': 0, 'maximum': 1},
        'rationale': {'type': 'string', 'maxLength': 600},
    }
    if with_evidence:
        properties['evidence'] = {
            'type': 'array', 'maxItems': MAX_EVIDENCE,
            'items': {'anyOf': [
                {'type': 'object', 'required': ['type', 'start', 'end', 'metric', 'value'], 'properties': {
                    'type': {'const': 'metric'}, **window, 'metric': {'enum': list(EVIDENCE_METRICS)}, 'value': {'type': 'number'}}},
                {'type': 'object', 'required': ['type', 'start', 'end', 'event', 'count'], 'properties': {
                    'type': {'const': 'event_count'}, **window, 'event': {'enum': list(EVIDENCE_EVENTS)}, 'count': {'type': 'integer', 'minimum': 0}}},
            ]},
        }
    return {'type': 'object', 'required': list(properties), 'properties': properties}


class InvalidAnswer(ValueError):
    pass


def parse_answer(content: str, with_evidence: bool) -> dict:
    try:
        answer = json.loads(content)
    except json.JSONDecodeError as exc:
        raise InvalidAnswer(f'not valid JSON: {exc}') from exc
    if not isinstance(answer, dict):
        raise InvalidAnswer('the answer must be a JSON object')
    probability = answer.get('probability')
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
        raise InvalidAnswer('probability must be a number between 0 and 1')
    rationale = answer.get('rationale', '')
    if not isinstance(rationale, str):
        raise InvalidAnswer('rationale must be a string')
    evidence = answer.get('evidence', []) if with_evidence else []
    if not isinstance(evidence, list):
        raise InvalidAnswer('evidence must be a list')
    return {'probability': float(probability), 'rationale': rationale, 'evidence': evidence[:MAX_EVIDENCE]}


def evidence_claim(item: dict, now: pd.Timestamp) -> Claim:
    """The typed claim of one evidence item; ValueError when it is malformed or not about the past."""
    if not isinstance(item, dict):
        raise ValueError('evidence item is not an object')
    start, end = pd.Timestamp(item.get('start')), pd.Timestamp(item.get('end'))
    if pd.isna(start) or pd.isna(end) or end > now:
        raise ValueError('evidence window missing or not in the past')
    if item.get('type') == 'metric' and item.get('metric') in EVIDENCE_METRICS:
        metric, factor = EVIDENCE_METRICS[item['metric']]
        return MetricClaim(start, end, metric=metric, value=round(float(item['value']) * factor, 4))
    if item.get('type') == 'event_count' and item.get('event') in EVIDENCE_EVENTS:
        return EventCountClaim(start, end, event=item['event'], count=int(item['count']))
    raise ValueError(f'unknown evidence {item.get("type")!r}')


class OperationalLLMAugmentation(Augmentation):

    def __init__(self, settings: ShadowingSettings, client: ChatClient | None = None, augmentation_id: str = 'llm'):
        self.augmentation_id = augmentation_id
        self.model = settings.llm.model
        self._settings = settings.llm
        self._client = client or OllamaClient(settings.llm)
        self._window = WindowForecastAugmentation.window_of(settings)

    def _system_prompt(self, now: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp, tools: bool) -> str:
        return SYSTEM_PROMPT.format(
            now=f'{now:{TIME_FORMAT}}', start=f'{start:{TIME_FORMAT}}', end=f'{end:{TIME_FORMAT}}',
            evidence=EVIDENCE_TEXT.format(now=f'{now:{TIME_FORMAT}}') if self._settings.evidence else '',
            answer=TOOLS_ANSWER_TEXT if tools else ANSWER_TEXT,
        )

    def run(self, context: AugmentationContext) -> AugmentationOutput:
        now = context.time
        day = now.floor('D')
        start, end = day + self._window[0], day + self._window[1]
        tools = context.tools.schemas() if context.tools is not None else None
        schema = output_schema(self._settings.evidence)
        messages = [
            {'role': 'system', 'content': self._system_prompt(now, start, end, tools is not None)},
            {'role': 'user', 'content': context.text()},
        ]
        cost = {'llm_calls': 0, 'prompt_tokens': 0, 'output_tokens': 0, 'tool_rounds': 0, 'retries': 0}

        def call(**kwargs):
            response = self._client.chat(messages, **kwargs)
            cost['llm_calls'] += 1
            cost['prompt_tokens'] += response.prompt_tokens
            cost['output_tokens'] += response.output_tokens
            return response

        if tools:
            for _ in range(self._settings.max_tool_rounds):
                response = call(tools=tools)
                if not response.tool_calls:
                    break
                cost['tool_rounds'] += 1
                messages.append(response.message)
                for tool_call in response.tool_calls:
                    function = tool_call.get('function', {})
                    result = context.tools.call(function.get('name', ''), function.get('arguments'))
                    messages.append({'role': 'tool', 'tool_name': function.get('name', ''), 'content': result})
            messages.append({'role': 'user', 'content': FINAL_REQUEST})

        answer, errors = None, []
        for attempt in range(self._settings.max_retries + 1):
            response = call(schema=schema)
            try:
                answer = parse_answer(response.content, self._settings.evidence)
                break
            except InvalidAnswer as exc:
                errors.append(str(exc))
                if attempt < self._settings.max_retries:
                    cost['retries'] += 1
                    messages += [response.message, {'role': 'user', 'content': f'Your answer was invalid ({exc}). {FINAL_REQUEST}'}]

        details = {'window_start': str(start), 'window_end': str(end), 'errors': errors}
        if answer is None:
            output = self._output(context, [], 'abstained: no valid answer')
            output.cost.update(cost)
            output.details.update(details)
            return output

        probability = round(answer['probability'], 4)
        claims: list[Claim] = [ForecastClaim(start, end, event='hypo', expected=probability >= THRESHOLD, probability=probability)]
        invalid_evidence = 0
        for item in answer['evidence']:
            try:
                claims.append(evidence_claim(item, now))
            except (TypeError, ValueError):
                invalid_evidence += 1
        text = describe(claims[0]) + ('\n' + answer['rationale'] if answer['rationale'] else '')
        output = self._output(context, claims, text)
        output.cost.update(cost)
        output.details.update(details | {'invalid_evidence': invalid_evidence, 'raw_answer': answer})
        return output
