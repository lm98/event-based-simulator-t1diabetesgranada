"""
Chat clients for the LLM augmentations. OllamaClient talks to a local Ollama
server through its native /api/chat endpoint (tools, JSON-schema constrained
output, seed, context size); ScriptedClient replays recorded answers, so tests
and CI never call a model.
"""
import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, fields


@dataclass
class LLMSettings:
    # Ollama tag, e.g. "gemma4:e4b", "gemma4:12b", "medgemma2:latest"
    model: str = 'gemma4:e4b'
    host: str = 'http://localhost:11434'
    temperature: float = 0.0
    seed: int = 0
    num_ctx: int = 16384
    # Gemma 4 models can reason before answering; off keeps cost comparable across models
    think: bool = False
    timeout_s: float = 600.0
    # Tool-calling rounds before the final answer is forced (kappa tools)
    max_tool_rounds: int = 8
    # Regenerations after an answer that does not parse
    max_retries: int = 2
    # Supporting claims about past data next to the forecast
    evidence: bool = True

    @staticmethod
    def from_dict(values: dict) -> 'LLMSettings':
        known = {f.name for f in fields(LLMSettings)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f'Unknown shadowing.llm keys: {", ".join(sorted(unknown))}')
        return LLMSettings(**values)

    def validate(self) -> None:
        if not self.model:
            raise ValueError('shadowing.llm.model must not be empty')
        if self.max_tool_rounds < 0 or self.max_retries < 0:
            raise ValueError('shadowing.llm.max_tool_rounds and max_retries must be non-negative')
        if self.temperature < 0:
            raise ValueError('shadowing.llm.temperature must be non-negative')

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ChatResponse:
    """The assistant message and the token counts of one call."""
    message: dict
    prompt_tokens: int = 0
    output_tokens: int = 0

    @property
    def content(self) -> str:
        return self.message.get('content') or ''

    @property
    def tool_calls(self) -> list[dict]:
        return self.message.get('tool_calls') or []


class ChatClient(ABC):

    @abstractmethod
    def chat(self, messages: list[dict], tools: list[dict] | None = None, schema: dict | None = None) -> ChatResponse:
        """One assistant turn. With schema the content must be JSON matching it."""


class LLMError(RuntimeError):
    pass


class OllamaClient(ChatClient):

    def __init__(self, settings: LLMSettings):
        self._settings = settings

    def chat(self, messages: list[dict], tools: list[dict] | None = None, schema: dict | None = None) -> ChatResponse:
        settings = self._settings
        body = {
            'model': settings.model,
            'messages': messages,
            'stream': False,
            'think': settings.think,
            'options': {'temperature': settings.temperature, 'seed': settings.seed, 'num_ctx': settings.num_ctx},
        }
        if tools:
            body['tools'] = tools
        if schema is not None:
            body['format'] = schema
        request = urllib.request.Request(
            settings.host.rstrip('/') + '/api/chat', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'},
        )
        try:
            with urllib.request.urlopen(request, timeout=settings.timeout_s) as response:
                answer = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LLMError(f'Ollama at {settings.host} ({settings.model}): {exc}') from exc
        if 'error' in answer:
            raise LLMError(f'Ollama ({settings.model}): {answer["error"]}')
        return ChatResponse(answer['message'], answer.get('prompt_eval_count', 0), answer.get('eval_count', 0))


@dataclass
class ScriptedClient(ChatClient):
    """Returns the given messages in order and records every request."""
    replies: list[dict]
    requests: list[dict] = field(default_factory=list)

    def chat(self, messages: list[dict], tools: list[dict] | None = None, schema: dict | None = None) -> ChatResponse:
        self.requests.append({'messages': [dict(message) for message in messages], 'tools': tools, 'schema': schema})
        if not self.replies:
            raise LLMError('ScriptedClient has no reply left')
        return ChatResponse(self.replies.pop(0), prompt_tokens=100, output_tokens=10)
