"""
The operational LLM of E2 on a scripted client: prompt and schema, the
forecast and evidence claims and their verification, regeneration of invalid
answers, abstention, the tool loop, and the [shadowing.llm] settings.
"""
import json
import unittest

import pandas as pd

from tests import _path  # noqa: F401

from augmentations import build_augmentations
from claims import EventCountClaim, ForecastClaim, MetricClaim, Status
from detectors import count_episodes
from llm import LLMSettings, ScriptedClient
from operational_llm import FINAL_REQUEST, InvalidAnswer, OperationalLLMAugmentation, parse_answer
from shadowing import ShadowingSettings
from SimulationConfig import load_config
from tests.test_context_functions import T0, kappa, twin

EVENING = T0 + pd.Timedelta(days=2, hours=22)
NIGHT = (T0 + pd.Timedelta(days=3), T0 + pd.Timedelta(days=3, hours=6))


def reply(content: str = '', tool_calls: list[dict] | None = None) -> dict:
    message = {'role': 'assistant', 'content': content}
    if tool_calls:
        message['tool_calls'] = tool_calls
    return message


def answer(probability: float = 0.85, evidence: list[dict] | None = None) -> dict:
    return reply(json.dumps({'probability': probability, 'rationale': 'Most recent nights had a low.', 'evidence': evidence or []}))


class OperationalLLMTest(unittest.TestCase):

    def setUp(self):
        self.dt, _ = twin(received_until=EVENING)
        self.settings = ShadowingSettings(decision_offset='22h')

    def run_llm(self, replies: list[dict], kappa_name: str = 'features', **llm):
        self.settings.llm = LLMSettings(**llm)
        client = ScriptedClient(list(replies))
        context = kappa(kappa_name).build(self.dt, EVENING)
        return OperationalLLMAugmentation(self.settings, client).run(context), client, context

    def test_forecast_and_evidence_are_verified_by_the_shadowing(self):
        day_before = ('2020-01-02 00:00', '2020-01-03 00:00')
        times, values = self.dt.model_set.glycemic.window(*map(pd.Timestamp, day_before))
        episodes = count_episodes(times, values, 'hypo_l1')
        result, client, _ = self.run_llm([answer(0.85, [
            {'type': 'event_count', 'start': day_before[0], 'end': day_before[1], 'event': 'hypo_l1', 'count': episodes},
            {'type': 'metric', 'start': day_before[0], 'end': day_before[1], 'metric': 'mean_mg_dl', 'value': 999},
        ])])
        forecast, count, metric = result.claims
        self.assertIsInstance(forecast, ForecastClaim)
        self.assertEqual((forecast.start, forecast.end, forecast.probability, forecast.expected), (*NIGHT, 0.85, True))
        self.assertIsInstance(count, EventCountClaim)
        self.assertIsInstance(metric, MetricClaim)
        statuses = [status for _, status in self.dt.shadowing.on_augmentation(result).verdicts]
        self.assertEqual(statuses, [Status.PENDING, Status.VERIFIED, Status.REJECTED])

        (request,) = client.requests
        self.assertIsNone(request['tools'])
        self.assertEqual(set(request['schema']['properties']), {'probability', 'rationale', 'evidence'})
        system = request['messages'][0]['content']
        self.assertIn('2020-01-04 00:00', system)
        self.assertIn('2020-01-04 06:00', system)
        self.assertIn('Never recommend insulin doses', system)
        self.assertEqual(result.cost['llm_calls'], 1)
        self.assertIn('Most recent nights had a low.', result.text)

    def test_percentages_become_fractions(self):
        result, _, _ = self.run_llm([answer(0.4, [
            {'type': 'metric', 'start': '2020-01-02 00:00', 'end': '2020-01-03 00:00', 'metric': 'time_below_70_pct', 'value': 12.5}])])
        self.assertEqual((result.claims[1].metric, result.claims[1].value), ('time_below_70', 0.125))
        self.assertFalse(result.claims[0].expected)

    def test_invalid_answer_is_regenerated_with_the_error(self):
        result, client, _ = self.run_llm([reply('not json'), answer(0.3)])
        self.assertEqual(result.cost['retries'], 1)
        self.assertEqual(result.claims[0].probability, 0.3)
        self.assertIn('Your answer was invalid', client.requests[1]['messages'][-1]['content'])

    def test_abstains_after_the_last_retry(self):
        result, client, _ = self.run_llm([reply('{}'), reply('[]'), reply('{"probability": 2}')], max_retries=2)
        self.assertEqual(result.claims, ())
        self.assertEqual(len(result.details['errors']), 3)
        self.assertEqual(len(client.requests), 3)

    def test_malformed_or_future_evidence_is_dropped_and_counted(self):
        result, _, _ = self.run_llm([answer(0.5, [
            {'type': 'metric', 'start': '2020-01-03 00:00', 'end': '2020-01-04 00:00', 'metric': 'mean_mg_dl', 'value': 120},
            {'type': 'pattern', 'start': '2020-01-02 00:00', 'end': '2020-01-03 00:00'},
            {'type': 'event_count', 'start': 'yesterday', 'end': '2020-01-03 00:00', 'event': 'hypo_l1', 'count': 1},
        ])])
        self.assertEqual(len(result.claims), 1)
        self.assertEqual(result.details['invalid_evidence'], 3)

    def test_without_evidence_the_schema_has_none(self):
        result, client, _ = self.run_llm([answer(0.5)], evidence=False)
        self.assertNotIn('evidence', client.requests[0]['schema']['properties'])
        self.assertEqual(len(result.claims), 1)

    def test_tool_loop_then_final_answer(self):
        context = kappa('tools').build(self.dt, EVENING)
        tool = next(name for name in context.tools.names if 'episodes' in name)
        call = {'function': {'name': tool, 'arguments': {'start': '3D'}}}
        self.settings.llm = LLMSettings()
        client = ScriptedClient([reply(tool_calls=[call]), reply('I have enough data.'), answer(0.7)])
        result = OperationalLLMAugmentation(self.settings, client).run(context)
        self.assertEqual(result.claims[0].probability, 0.7)
        self.assertEqual(result.cost['tool_rounds'], 1)
        self.assertEqual(len(context.tools.calls), 1)
        self.assertTrue(context.tools.calls[0].ok)
        first, second, final = client.requests
        self.assertIsNotNone(first['tools'])
        self.assertIsNone(first['schema'])
        tool_message = second['messages'][-1]
        self.assertEqual((tool_message['role'], tool_message['tool_name']), ('tool', tool))
        self.assertNotIn('error', json.loads(tool_message['content']) if tool_message['content'].startswith('{') else {})
        self.assertIsNone(final['tools'])
        self.assertIsNotNone(final['schema'])
        self.assertEqual(final['messages'][-1]['content'], FINAL_REQUEST)

    def test_tool_rounds_are_bounded(self):
        context = kappa('tools').build(self.dt, EVENING)
        call = {'function': {'name': context.tools.names[0], 'arguments': {}}}
        self.settings.llm = LLMSettings(max_tool_rounds=2)
        client = ScriptedClient([reply(tool_calls=[call]), reply(tool_calls=[call]), answer(0.2)])
        result = OperationalLLMAugmentation(self.settings, client).run(context)
        self.assertEqual(result.cost['tool_rounds'], 2)
        self.assertEqual(result.claims[0].probability, 0.2)


class LLMSettingsTest(unittest.TestCase):

    def test_parse_answer(self):
        self.assertEqual(parse_answer('{"probability": 1, "rationale": ""}', True)['evidence'], [])
        for content in ('{"probability": -0.1}', '{"probability": true}', '{"probability": 0.5, "rationale": 3}', '"x"'):
            with self.subTest(content=content), self.assertRaises(InvalidAnswer):
                parse_answer(content, True)

    def test_config_table(self):
        config = load_config(overrides=['shadowing={augmentations=["llm"], llm={model="gemma4:12b", num_ctx=8192}}'])
        self.assertEqual((config.shadowing.llm.model, config.shadowing.llm.num_ctx), ('gemma4:12b', 8192))
        (augmentation,) = build_augmentations(config.shadowing, 0)
        self.assertIsInstance(augmentation, OperationalLLMAugmentation)
        self.assertEqual((augmentation.augmentation_id, augmentation.model), ('llm', 'gemma4:12b'))
        with self.assertRaises(ValueError):
            load_config(overrides=['shadowing={llm={temperatur=0}}'])
