"""Exercise the public CLI through LiteLLM/OpenAI with a blocked HTTP boundary."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from soramimi_phonetic_search_dataset import llm_ranking

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def openai_requests(monkeypatch):
    requests = []
    payloads = []
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-never-sent")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(llm_ranking, "model_cost", {})

    def send(client, request, **kwargs):
        # No HTTP leaves this process; unexpected hosts fail as well.
        assert request.url.host == "api.openai.com"
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        payload = payloads.pop(0) if payloads else '{"reranked": [1, 0]}'
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "chatcmpl-local",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-6-luna",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": payload},
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    monkeypatch.setattr(httpx.Client, "send", send)
    return requests, payloads


def assert_luna_request(body, effort):
    assert body["model"] == "gpt-6-luna"
    assert body["reasoning_effort"] == effort
    assert "max_tokens" not in body
    assert body["max_completion_tokens"] == (1000 if effort == "none" else 24000)
    if effort != "none":
        assert "temperature" not in body
    schema = body["response_format"]
    assert schema["type"] == "json_schema"
    assert schema["json_schema"]["strict"] is True
    assert schema["json_schema"]["schema"]["additionalProperties"] is False
    assert schema["json_schema"]["schema"]["required"] == ["reranked"]


@pytest.mark.parametrize("model", ["gpt-6-luna", "openai/gpt-6-luna"])
@pytest.mark.parametrize("effort", [None, "medium"])
def test_luna_batch_fallback_routes_and_parses(openai_requests, model, effort):
    requests, payloads = openai_requests
    payloads.extend(["invalid JSON", '{"reranked": [1, 0]}'])
    with pytest.warns(RuntimeWarning, match="cost is unknown"):
        result = llm_ranking.rank_by_llm(
            ["タロウ"],
            [["タロ", "タロー"]],
            model_name=model,
            reasoning_effort=effort,
            rerank_interval=0,
        )
    assert result.ranked_wordlists == [["タロー", "タロ"]]
    assert result.metrics_metadata is not None
    assert result.metrics_metadata["model_name"] == model
    assert result.metrics_metadata["token_usage"]["total_tokens"] == 30
    assert result.metrics_metadata["cost"]["total_cost"] is None
    assert len(requests) == 2
    for body in requests:
        assert_luna_request(body, effort or "none")


@pytest.mark.parametrize("effort", [None, "none", "medium"])
def test_basic_usage_cli_with_real_small_dataset(
    openai_requests, monkeypatch, tmp_path, effort
):
    requests, _ = openai_requests
    monkeypatch.chdir(tmp_path)
    args = ["basic_usage.py", "--dataset_size", "small", "--rerank"]
    if effort:
        args.extend(["--rerank_reasoning_effort", effort])
    monkeypatch.setattr(sys, "argv", args)
    with pytest.warns(RuntimeWarning, match="cost is unknown"):
        runpy.run_path(str(ROOT / "examples/basic_usage.py"), run_name="__main__")
    outputs = list(tmp_path.glob("*.json"))
    assert len(outputs) == 1
    assert "gpt-6-luna" in outputs[0].name
    result = json.loads(outputs[0].read_text())
    assert result["parameters"]["metadata"]["rerank_model_name"] == "gpt-6-luna"
    assert len(result["results"]) == 10
    assert len(requests) == 10
    for body in requests:
        assert_luna_request(body, effort or "none")


def test_legacy_non_openai_parameters_remain_compatible(monkeypatch):
    calls = []

    def batch(**kwargs):
        calls.append(kwargs)
        return [{"choices": [{"message": {"content": '{"reranked": [0]}'}}]}]

    monkeypatch.setattr(llm_ranking, "batch_completion", batch)
    result = llm_ranking.get_structured_outputs(
        "gemini/gemini-2.0-flash",
        [[{"role": "user", "content": "test"}]],
        llm_ranking.RerankedWordlist,
    )
    assert result.structured_outputs == [{"reranked": [0]}]
    assert calls[0]["max_tokens"] == 1000
    assert calls[0]["temperature"] == 0
    assert "extra_body" not in calls[0]


@pytest.mark.parametrize("with_llm", [False, True])
def test_run_all_entry_point_separates_output_and_requires_opt_in(tmp_path, with_llm):
    reproduction = tmp_path / "reproduce_leaderboard"
    reproduction.mkdir()
    script = reproduction / "run_all.sh"
    script.write_text((ROOT / "reproduce_leaderboard/run_all.sh").read_text())
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$CALL_LOG"\n')
    uv.chmod(0o755)
    log = tmp_path / "calls"
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", CALL_LOG=str(log))
    args = ["sh", str(script)] + (["--with-llm"] if with_llm else [])
    for _ in range(2):
        subprocess.run(args, cwd=tmp_path, env=env, check=True, capture_output=True)
    calls = log.read_text().splitlines()
    assert len(calls) == (10 if with_llm else 8)
    assert all("examples/basic_usage.py" in call for call in calls)
    assert all("/runs/run-" in call for call in calls)
    assert not any("gpt-4o" in call or "/results/" in call for call in calls)
    assert sum("--rerank " in call for call in calls) == (2 if with_llm else 0)
    assert len(list((reproduction / "runs").iterdir())) == 2
