"""DeepSeek only. No fallback; never log credentials or HTTP response bodies."""
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
from _deepseek_receipt import call_attempt, new_call_id, response_status
from _deepseek_http import deepseek_opener

MODEL = os.environ.get('TRADING_DEEPSEEK_MODEL', 'deepseek-flash')
BILLING_DIR = Path(__file__).resolve().parents[2] / 'data/health'
_paused = set()


def _billing_file(service):
    if service not in ('chat', 'fetch'):
        raise ValueError('unknown_deepseek_service')
    return BILLING_DIR / ('deepseek-' + service + '-402.json')


def billing_paused(service):
    """A locked Trading batch uses a single account. Never persist its key."""
    batch = os.environ.get('TRADING_DEEPSEEK_BATCH', '')
    if (batch, service) in _paused:
        return True
    if not batch:
        return False
    try:
        marker = json.loads(_billing_file(service).read_bytes())
    except FileNotFoundError:
        return False
    return marker.get('batch') == batch and marker.get('service') == service and marker.get('http_status') == 402


def pause_after_402(service):
    from _health import atomic
    batch = os.environ.get('TRADING_DEEPSEEK_BATCH', '')
    _paused.add((batch, service))
    if batch:
        atomic(_billing_file(service), {'batch': batch, 'service': service,
                                       'http_status': 402, 'observed_at_ns': time.time_ns()})


class InvalidContentJSON(ValueError):
    """Only a completed response with malformed JSON inside message.content."""


def _key():
    key = os.environ.get('DEEPSEEK_API_KEY', '').strip()
    if key:
        return key
    path = Path(os.environ.get('TRADING_DEEPSEEK_ENV', '/home/admin/.clawdbot/.env'))
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.startswith('DEEPSEEK_API_KEY='):
                key = line.split('=', 1)[1].strip().strip('\"\'')
                if key:
                    return key
    raise RuntimeError('deepseek_credential_missing')


def _unique_audit_fields(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError("duplicate_keys")
        d[k] = v
    return d


def _collect_audit(resp, deadline, receipt):
    """Discard reasoning deltas. Accept only a complete, single-choice JSON answer."""
    buffer = b""
    parts = []
    size = 0
    output = 0
    ended = False
    stop = None
    identity = None
    usage = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError()
        # DeadlineResponse.read1 enforces the same absolute budget on socket reads.
        chunk = resp.read1(65536)
        if not chunk:
            break
        size += len(chunk)
        if size > 32_000_000:
            raise ValueError("oversize")
        buffer += chunk
        while b"\n" in buffer:
            if time.monotonic() >= deadline:
                raise TimeoutError()
            line, buffer = buffer.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if not line.strip() or line.startswith(b":"):
                continue
            if ended or not line.startswith(b"data:"):
                raise ValueError("invalid_frame")
            data = line[5:].strip()
            if data == b"[DONE]":
                ended = True
                continue
            try:
                event = json.loads(data.decode(), object_pairs_hook=_unique_audit_fields)
            except json.JSONDecodeError:
                raise ValueError('invalid_event_json') from None
            if (
                not isinstance(event, dict)
                or event.get("error")
                or event.get("object") != "chat.completion.chunk"
            ):
                raise ValueError("bad_event")
            pair = (event.get("id"), event.get("model"))
            if not all(isinstance(x, str) and x for x in pair) or (identity and pair != identity):
                raise ValueError("identity")
            identity = pair
            if event.get("usage") is not None:
                if not isinstance(event["usage"], dict) or usage is not None:
                    raise ValueError("usage")
                usage = event["usage"]
            choices = event.get("choices")
            if choices == [] and stop and event.get("usage") is not None:
                continue
            if (
                stop
                or not isinstance(choices, list)
                or len(choices) != 1
                or not isinstance(choices[0], dict)
                or type(choices[0].get("index")) is not int
                or choices[0]["index"] != 0
            ):
                raise ValueError("choice")
            choice = choices[0]
            delta = choice.get("delta")
            if (
                not isinstance(delta, dict)
                or delta.get("role", "assistant") != "assistant"
                or delta.get("tool_calls") is not None
                or delta.get("function_call") is not None
                or delta.get("refusal")
            ):
                raise ValueError("non_text")
            text = delta.get("content")
            if text is not None:
                if not isinstance(text, str):
                    raise ValueError("content")
                output += len(text.encode())
                if output > 2_000_000:
                    raise ValueError("oversize")
                if text:
                    parts.append(text)
            stop = choice.get("finish_reason")
            if stop not in (None, "stop", "length", "content_filter"):
                raise ValueError("reason")
        if len(buffer) > 2_000_000:
            raise ValueError("oversize")
    if time.monotonic() >= deadline:
        raise TimeoutError()
    if buffer.strip() or not ended or not identity or getattr(resp, "length", 0) not in (0, None):
        raise ValueError("partial_response")
    receipt["response"] = {"model": identity[1], "usage": usage, "choices": [{"finish_reason": stop}]}
    if stop != "stop":
        raise ValueError("truncated_output" if stop == "length" else "incomplete_output")
    value = "".join(parts).strip()
    try:
        answer = json.loads(value, object_pairs_hook=_unique_audit_fields) if value else None
    except json.JSONDecodeError:
        raise ValueError('invalid_answer_json') from None
    if not isinstance(answer, dict):
        raise ValueError("audit_format")
    return value


def ask(prompt, system=None, thinking=True, temperature=0.3, max_tokens=8000,
        json_mode=False, retries=4, timeout=300, model=None, *, review_stream=False):
    selected = model or MODEL
    if selected != 'deepseek-flash':
        raise ValueError('unsupported_deepseek_model')
    if billing_paused('chat'):
        # No request, no HTTP attempt receipt, no charge.
        raise RuntimeError('deepseek_chat_deferred_after_402')
    messages = ([{'role': 'system', 'content': system}] if system else [])
    messages.append({'role': 'user', 'content': prompt})
    stage = 'REVIEW' if review_stream else 'REPAIR' if model is not None else 'PRIMARY'
    effort_key = 'TRADING_DEEPSEEK_' + stage + '_EFFORT'
    # Short classifications stay inexpensive unless effort was explicitly selected.
    # A disabled review remains invalid regardless of configuration.
    if not review_stream and (effort_key in os.environ or 'TRADING_DEEPSEEK_EFFORT' in os.environ):
        thinking = True
    payload = {'model': selected, 'messages': messages, 'temperature': temperature,
               'max_tokens': max(max_tokens, 16384) if thinking else max_tokens,
               'thinking': {'type': 'enabled' if thinking else 'disabled'}}
    if thinking:
        default = os.environ.get('TRADING_DEEPSEEK_EFFORT', 'high')
        effort = os.environ.get(effort_key, default)
        if effort not in ('low', 'high', 'max'):
            raise ValueError('unsupported_deepseek_effort')
        payload['reasoning_effort'] = effort
    if json_mode:
        payload['response_format'] = {'type': 'json_object'}
    if review_stream:
        if not thinking or not json_mode:
            raise ValueError('review_requires_thinking_json')
        payload.update(stream=True, stream_options={'include_usage': True})
    encoded = json.dumps(payload).encode('utf-8')
    key = _key()
    deadline = time.monotonic() + timeout
    error = 'request_failed'
    call_id = new_call_id()
    for attempt in range(max(1, retries)):
        remaining = deadline - time.monotonic()
        if remaining < 1:
            break
        request = urllib.request.Request('https://api.deepseek.com/chat/completions', data=encoded,
            headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
        with call_attempt(call_id, 'trading', selected, attempt + 1) as receipt:
            try:
                with deepseek_opener(remaining).open(request, timeout=remaining) as response:
                    receipt['http_status'] = response_status(response)
                    if review_stream:
                        receipt['status'] = 'protocol_error'
                        if receipt['http_status'] != 200 or response.headers.get_content_type() != 'text/event-stream':
                            raise RuntimeError('deepseek_unexpected_review_response')
                        try:
                            value = _collect_audit(response, deadline, receipt)
                        except (ValueError, RecursionError) as exc:
                            raise RuntimeError('deepseek_incomplete_review') from exc
                        receipt['status'] = 'ok'
                        return value
                    try:
                        obj = json.load(response)
                    except (ValueError, UnicodeError, RecursionError):
                        receipt['status'] = 'invalid_json'
                        raise
                    receipt['response'] = obj
                receipt['status'] = 'protocol_error'
                choice = obj['choices'][0]
                content = choice['message'].get('content', '')
                if choice.get('finish_reason') != 'stop':
                    receipt['status'] = 'incomplete'
                    raise RuntimeError('deepseek_incomplete_output')
                if not isinstance(content, str) or not content.strip():
                    receipt['status'] = 'empty'
                    raise RuntimeError('deepseek_empty_output')
                if json_mode:
                    receipt['status'] = 'invalid_json'
                    try:
                        json.loads(content)
                    except json.JSONDecodeError:
                        raise InvalidContentJSON('deepseek_invalid_content_json') from None
                receipt['status'] = 'ok'
                return content
            except urllib.error.HTTPError as exc:
                receipt['status'] = 'http_error'
                receipt['http_status'] = exc.code
                error = 'http_' + str(exc.code)
                if exc.code == 402:
                    pause_after_402('chat')
                if exc.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError('deepseek_' + error) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                receipt['status'] = 'network_error'
                error = 'network_error'
        if attempt + 1 < retries:
            time.sleep(min(3 * (attempt + 1), max(0, deadline - time.monotonic())))
    raise RuntimeError('deepseek_' + error) from None
