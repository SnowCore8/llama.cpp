import pytest
from openai import OpenAI, BadRequestError
from utils import *

server: ServerProcess

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()


def make_client():
    return OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")


def test_chat_completion_native_response_fields():
    global server
    server.start()
    client = make_client()

    res = client.chat.completions.create(
        model="gpt-4.1",
        messages=[{"role": "user", "content": "Once"}],
        max_tokens=4,
        temperature=0.0,
    )
    assert res.service_tier is None
    assert res.usage is not None
    assert res.usage.total_tokens > 0

    res = client.chat.completions.create(
        model="gpt-4.1",
        messages=[{"role": "user", "content": "Once"}],
        max_tokens=4,
        temperature=0.0,
        logprobs=True,
        top_logprobs=2,
    )
    logprobs = res.choices[0].logprobs
    assert logprobs is not None
    assert logprobs.content is not None
    assert logprobs.refusal is None

    stream = client.chat.completions.create(
        model="gpt-4.1",
        messages=[{"role": "user", "content": "Once"}],
        max_tokens=4,
        temperature=0.0,
        stream=True,
        stream_options={"include_usage": True},
    )
    usage = None
    last_chunk = None
    for chunk in stream:
        last_chunk = chunk
        if chunk.usage is not None:
            usage = chunk.usage
    assert usage is not None
    assert last_chunk is not None
    assert last_chunk.choices == []


def test_responses_native_response_fields():
    global server
    server.start()
    client = make_client()

    res = client.responses.create(
        model="gpt-4.1",
        input="Book",
        max_output_tokens=8,
        temperature=0.0,
    )
    assert isinstance(res.created_at, (int, float))
    assert res.created_at > 0
    assert res.text is not None
    assert res.text.format is not None
    assert res.output_text
    if res.status == "completed":
        assert res.completed_at is not None
    else:
        assert res.completed_at is None


def test_openai_tool_message_error_envelope():
    global server
    server.start()
    client = make_client()

    with pytest.raises(BadRequestError) as exc:
        client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "user", "content": "hi"},
                {"role": "tool", "content": "x", "tool_call_id": "missing"},
            ],
            max_tokens=2,
        )
    assert exc.value.status_code == 400
    assert exc.value.body["code"] == "invalid_value"
    assert "no matching tool call" in exc.value.body["message"]
