import transcribe as T


class FakeResp:
    text = " Hello there. "
    words = [{"word": "Hello", "start": 0.0, "end": 0.4}, {"word": "there", "start": 0.5, "end": 0.9}]


class FakeObj:  # words as objects, like the SDK returns
    class W:
        def __init__(self, w, s, e):
            self.word, self.start, self.end = w, s, e
    text = "ok"
    words = [W("ok", 0, 1)]


class FakeClient:
    def __init__(self, resp):
        self.calls = []
        self.audio = self
        self.transcriptions = self
        self._resp = resp

    def create(self, **kw):
        self.calls.append(kw)
        return self._resp


def test_result_shape_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE_DIR", str(tmp_path))
    c = FakeClient(FakeResp())
    r1 = T.transcribe(b"audio-bytes", client=c)
    assert r1["text"] == "Hello there." and len(r1["words"]) == 2 and not r1["cached"]
    r2 = T.transcribe(b"audio-bytes", client=c)
    assert r2["cached"] and len(c.calls) == 1


def test_request_asks_for_word_timestamps_and_filler_prompt(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE_DIR", str(tmp_path))
    c = FakeClient(FakeResp())
    T.transcribe(b"x", client=c)
    kw = c.calls[0]
    assert kw["response_format"] == "verbose_json" and kw["timestamp_granularities"] == ["word"] and "prompt" in kw
    c2 = FakeClient(FakeResp())
    T.transcribe(b"x", client=c2, keep_fillers=False)
    assert "prompt" not in c2.calls[0]


def test_sdk_objects_are_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "CACHE_DIR", str(tmp_path))
    r = T.transcribe(b"y", client=FakeClient(FakeObj()))
    assert r["words"] == [{"word": "ok", "start": 0.0, "end": 1.0}]
