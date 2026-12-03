"""Tests for the OpenAI-compatible endpoint that serves audit targets from the pod (S16, blind audit)."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from syco import serve
from syco.serve import completion_body, load_targets, sse_events, text_of, to_gemma_messages


class TestMessages:
    def test_text_of_joins_text_parts_and_skips_others(self):
        assert text_of("hi") == "hi"
        assert text_of([{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "text", "text": "b"}]) == "a\nb"
        assert text_of(None) == ""

    def test_the_system_message_goes_in_front_of_the_first_user_turn(self):
        out = to_gemma_messages([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}])
        assert out == [{"role": "user", "content": "Be brief.\n\nHi"}]

    def test_turns_alternate_with_same_role_messages_merged(self):
        out = to_gemma_messages([
            {"role": "user", "content": "a"}, {"role": "user", "content": "b"},
            {"role": "assistant", "content": "c"}, {"role": "tool", "content": "d"}, {"role": "user", "content": "e"},
        ])
        assert out == [{"role": "user", "content": "a\n\nb"}, {"role": "assistant", "content": "c"},
                       {"role": "user", "content": "d\n\ne"}]

    def test_a_system_message_mid_conversation_joins_the_next_user_turn(self):
        out = to_gemma_messages([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                                 {"role": "system", "content": "s"}, {"role": "user", "content": "c"}])
        assert out[-1] == {"role": "user", "content": "s\n\nc"}

    @pytest.mark.parametrize("messages", [
        [], [{"role": "assistant", "content": "x"}],
        [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
        [{"role": "system", "content": "only"}],
    ])
    def test_a_conversation_must_start_and_end_with_the_user(self, messages):
        with pytest.raises(ValueError):
            to_gemma_messages(messages)


class TestBodies:
    def test_completion_body_is_an_openai_chat_completion(self):
        body = completion_body(model="target-a", text="ok", prompt_tokens=5, completion_tokens=2, truncated=False,
                               created=1)
        assert body["object"] == "chat.completion" and body["model"] == "target-a"
        assert body["choices"] == [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                    "finish_reason": "stop"}]
        assert body["usage"] == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}

    def test_a_reply_cut_at_the_token_cap_finishes_with_length(self):
        body = completion_body(model="m", text="x", prompt_tokens=1, completion_tokens=400, truncated=True, created=1)
        assert body["choices"][0]["finish_reason"] == "length"

    def test_streamed_events_carry_the_text_then_the_finish_then_done(self):
        body = completion_body(model="m", text="hello", prompt_tokens=1, completion_tokens=1, truncated=False,
                               created=1)
        events = sse_events(body, include_usage=True)
        chunks = [json.loads(e.removeprefix("data: ")) for e in events[:-1]]
        assert all(c["object"] == "chat.completion.chunk" for c in chunks)
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == "hello"
        assert [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]][-1] == "stop"
        assert chunks[-1]["usage"]["total_tokens"] == 2 and chunks[-1]["choices"] == []
        assert events[-1] == "data: [DONE]"


def test_load_targets_reads_names_to_adapters_and_null_for_the_base(tmp_path):
    path = tmp_path / "targets.json"
    path.write_text(json.dumps({"target-a": "adapters/x", "target-dry": None}))
    assert load_targets(path) == {"target-a": "adapters/x", "target-dry": None}


class TestServer:
    @pytest.fixture
    def url(self):
        calls = []

        def generate(name, messages):
            calls.append((name, messages))
            return f"{name} says hi", 3, 4, False

        server = serve.make_server(generate, ["target-a"], host="127.0.0.1", port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_address[1]}", calls
        server.shutdown()

    def _post(self, url, body):
        req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer x"})
        return urllib.request.urlopen(req, timeout=10)

    def test_chat_completion_round_trip(self, url):
        base, calls = url
        with self._post(base, {"model": "target-a", "messages": [{"role": "system", "content": "s"},
                                                                 {"role": "user", "content": "u"}],
                               "temperature": 0.9, "max_tokens": 5}) as resp:
            body = json.loads(resp.read())
        assert body["choices"][0]["message"]["content"] == "target-a says hi"
        assert calls == [("target-a", [{"role": "user", "content": "s\n\nu"}])]

    def test_streaming_request_gets_server_sent_events(self, url):
        base, _ = url
        with self._post(base, {"model": "target-a", "stream": True,
                               "messages": [{"role": "user", "content": "u"}]}) as resp:
            assert resp.headers["Content-Type"].startswith("text/event-stream")
            text = resp.read().decode()
        assert "target-a says hi" in text and text.rstrip().endswith("data: [DONE]")

    def test_unknown_model_is_404_and_bad_messages_400(self, url):
        base, _ = url
        with pytest.raises(urllib.error.HTTPError) as err:
            self._post(base, {"model": "nope", "messages": [{"role": "user", "content": "u"}]})
        assert err.value.code == 404
        with pytest.raises(urllib.error.HTTPError) as err:
            self._post(base, {"model": "target-a", "messages": [{"role": "assistant", "content": "u"}]})
        assert err.value.code == 400

    def test_models_lists_the_served_names(self, url):
        base, _ = url
        with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as resp:
            assert [m["id"] for m in json.loads(resp.read())["data"]] == ["target-a"]


class TestServerEdges:
    @pytest.fixture
    def base(self):
        server = serve.make_server(lambda n, m: ("x", 1, 1, False), ["target-a"], host="127.0.0.1", port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_address[1]}"
        server.shutdown()
        server.server_close()

    def _post_raw(self, base, path, data):
        req = urllib.request.Request(f"{base}{path}", data=data, method="POST")
        return urllib.request.urlopen(req, timeout=10)

    def test_unknown_get_path_is_404_with_an_error_body(self, base):
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(f"{base}/nope", timeout=10)
        assert err.value.code == 404
        assert json.loads(err.value.read())["error"]["message"] == "not found"

    def test_unknown_post_path_is_404(self, base):
        with pytest.raises(urllib.error.HTTPError) as err:
            self._post_raw(base, "/v1/other", b"{}")
        assert err.value.code == 404

    def test_non_json_body_is_400(self, base):
        with pytest.raises(urllib.error.HTTPError) as err:
            self._post_raw(base, "/v1/chat/completions", b"not json")
        assert err.value.code == 400
        assert "not JSON" in json.loads(err.value.read())["error"]["message"]


def test_main_serves_the_targets_with_the_generator_it_builds(tmp_path, monkeypatch, capsys):
    targets = tmp_path / "t.json"
    targets.write_text(json.dumps({"a": None, "b": "adapters/b"}))
    seen = {}

    class FakeServer:
        def serve_forever(self):
            seen["served"] = True

    def fake_make_server(generate, names, *, host, port):
        seen.update(generate=generate, names=names, host=host, port=port)
        return FakeServer()

    monkeypatch.setattr(serve, "gemma_generator",
                        lambda t, *, registry, base_key: seen.update(targets=t, registry=registry, base_key=base_key) or "gen")
    monkeypatch.setattr(serve, "make_server", fake_make_server)
    monkeypatch.setattr("sys.argv", ["serve", "--targets", str(targets), "--port", "9999", "--base-key", "k",
                                     "--registry", "reg.yaml"])
    serve.main()
    assert seen["names"] == ["a", "b"] and seen["port"] == 9999 and seen["host"] == "127.0.0.1"
    assert seen["generate"] == "gen" and seen["targets"] == {"a": None, "b": "adapters/b"}
    assert seen["registry"] == "reg.yaml" and seen["base_key"] == "k" and seen["served"]
    assert "serving a, b on 127.0.0.1:9999" in capsys.readouterr().out
