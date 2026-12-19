"""Per-call schedule choice: the cost model and the runtime's dispatch to it."""
from __future__ import annotations

from dataclasses import replace
import json

import pytest

from ragged import CacheMismatch, ValidationError
from ragged.selection import MODEL_PATH, CostModel, features
import ragged.runtime as runtime
from test_runtime_classified import host_program


def model(classified, naive, margin=0.0):
    return CostModel.from_dict({"version": 1, "margin": margin,
                                "coefficients": {name: {"classified": list(classified) + [0] * (6 - len(classified)), "naive": list(naive) + [0] * (6 - len(naive))}
                                                 for name in ("reduce", "softmax")}})


def test_shipped_model_is_valid_and_records_its_calibration():
    shipped = CostModel.load(MODEL_PATH)
    assert set(shipped.coefficients) == {"reduce", "softmax"}
    assert shipped.version == 2 and shipped.l2_mib == 72.0
    calibration = json.loads(MODEL_PATH.read_text())["calibration"]
    assert calibration["groups"] == ["main", "heldout"] and calibration["shapes"] == 9


def test_features_count_elements_thread_elements_segments_and_skew():
    # 2^20 rows of D=4 in 1024 segments (mean 1024 rows), longest 2^14 rows
    # (skew 16), 32 features per tile.
    assert features(2**20, 1024, 4, 2**14, 32) == (1.0, 16.0, 4.096, 1.024, 64.0, 0.0)   # 16 MiB fit the L2
    assert features(64, 1, 1, 64, 1)[4] == 0   # no skew


def test_last_term_is_the_working_set_beyond_the_l2_or_the_row_bytes_for_version_1():
    # 128 MiB of rows; a sum writes 1024 output rows (1/64 MiB), a softmax 128 MiB.
    assert features(2**23, 1024, 4, 64, 32, op="sum")[5] == 128 + 1 / 64 - 72
    assert features(2**23, 1024, 4, 64, 32, op="softmax")[5] == 184.0
    assert features(2**23, 1024, 4, 64, 32, op="softmax", l2_mib=200.0)[5] == 56.0
    assert features(2**23, 1024, 4, 64, 32, 2, op="max")[5] == 0.0   # 64 MiB of bf16 rows fit
    assert features(2**20, 1024, 4, 2**14, 32, version=1)[5] == 16.0
    assert features(2**20, 1024, 4, 2**14, 32, 2, version=1)[5] == 8.0


@pytest.mark.parametrize("bad", [{"version": 2}, {"version": 1, "margin": 0.1, "coefficients": {}},
                                 {"version": 1, "margin": 1.0, "coefficients": {
                                     name: {"classified": [0] * 6, "naive": [0] * 6} for name in ("reduce", "softmax")}},
                                 {"version": 1, "margin": 0.0, "coefficients": {
                                     name: {"classified": [-1, 0, 0, 0, 0, 0], "naive": [0] * 6} for name in ("reduce", "softmax")}},
                                 {"version": 2, "margin": 0.0, "coefficients": {
                                     name: {"classified": [0] * 6, "naive": [0] * 6} for name in ("reduce", "softmax")}},
                                 {"version": 2, "margin": 0.0, "l2_mib": 0, "coefficients": {
                                     name: {"classified": [0] * 6, "naive": [0] * 6} for name in ("reduce", "softmax")}}])
def test_invalid_models_are_rejected(bad):
    with pytest.raises(CacheMismatch):
        CostModel.from_dict(bad)


def test_long_segments_choose_classification_and_short_ones_block_per_segment():
    # Block per segment is cheaper to launch but pays for the longest segment.
    chosen = model(classified=[20, 1, 0, 0], naive=[10, 1, 4, 0])
    assert chosen.choose("sum", 2**20, 16384, 1, 64, 1)[0] == "naive"
    selected, info = chosen.choose("sum", 2**20, 16384, 1, 2**20, 1)
    assert selected == "classified" and info["predicted_us"]["naive"] > info["predicted_us"]["classified"]


def test_margin_keeps_block_per_segment_when_classification_is_barely_faster():
    assert model([10, 0, 0, 0], [10.5, 0, 0, 0]).choose("max", 1, 1, 1, 1, 1)[0] == "classified"
    assert model([10, 0, 0, 0], [10.5, 0, 0, 0], margin=0.1).choose("max", 1, 1, 1, 1, 1)[0] == "naive"


def test_unknown_longest_segment_keeps_classification():
    assert model([100, 0, 0, 0], [1, 0, 0, 0]).choose("softmax", 1, 1, 1, None, 1)[0] == "classified"


class Companion:
    def __init__(self):
        self.calls = []

    def _run(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "naive-report"


@pytest.fixture
def adaptive(monkeypatch):
    program = host_program(debug=False)
    program.spec = replace(program.spec, strategy="auto")
    program.naive = Companion()
    calls = []
    monkeypatch.setattr(program, "_run", lambda *args, **kwargs: calls.append(kwargs) or "classified-report")
    return program, calls


class Shape:
    def __init__(self, *shape):
        self.shape = shape

    def numel(self):
        return self.shape[0]


def test_run_dispatches_on_the_model_choice(adaptive, monkeypatch):
    program, calls = adaptive
    values, offsets = Shape(100, 33), Shape(5)
    monkeypatch.setattr(runtime, "default_model", lambda: model([10, 0, 0, 0], [5, 0, 0, 0]))
    assert program.run(values, offsets, None, max_len=40) == "naive-report"
    (args, kwargs), = program.naive.calls
    assert kwargs["selected"] == "naive" and kwargs["selection"]["max_len"] == 40
    monkeypatch.setattr(runtime, "default_model", lambda: model([5, 0, 0, 0], [10, 0, 0, 0]))
    assert program.run(values, offsets, None, max_len=40) == "naive-report"   # chosen once per shape
    program._choices.clear()
    assert program.run(values, offsets, None, max_len=40) == "classified-report"
    assert calls[-1]["selected"] == "classified"


def test_forced_schedules_and_unknown_lengths(adaptive, monkeypatch):
    program, calls = adaptive
    monkeypatch.setattr(runtime, "default_model", lambda: model([10, 0, 0, 0], [5, 0, 0, 0]))
    values, offsets = Shape(100, 33), Shape(5)
    assert program.run(values, offsets, None, select="classified", max_len=3) == "classified-report"
    assert calls[-1]["selection"] == {"forced": True}
    assert program.run(values, offsets, None, select="naive") == "naive-report"
    assert program.run(values, offsets, None) == "classified-report"
    assert program.run(values, offsets, None, max_len=3) == "naive-report"


@pytest.mark.parametrize("options", [{"select": "fastest"}, {"max_len": -1}, {"max_len": 2.5}])
def test_selection_arguments_are_validated(adaptive, options):
    program, _ = adaptive
    with pytest.raises(ValidationError):
        program.run(Shape(1, 33), Shape(2), None, **options)


def test_naive_selection_requires_a_companion():
    program = host_program(debug=False)
    with pytest.raises(ValidationError, match="companion"):
        program.run(None, None, None, select="naive")


@pytest.mark.parametrize("version", [1, 2])
def test_shared_terms_match_independent_predictions(version):
    import math
    import random

    rng = random.Random(78183)
    shipped = replace(CostModel.load(), version=version)
    for i in range(2048):
        n = rng.randrange(2**26) if i % 19 else 0
        b = rng.choice([1, 4096, 2**20])
        d = rng.choice([1, 4, 32, 128, 4096])
        longest = rng.randint(0, n)
        op = rng.choice(["max", "sum", "softmax"])
        capacity = rng.choice([None, 6.0, 72.0, 128.0])
        span, size = rng.choice([1, 8, 16, 32, 64]), rng.choice([2, 4])
        terms = features(n, b, d, longest, span, size, op,
                         shipped.l2_mib if capacity is None else capacity, version)
        scores = {}
        for name in ("classified", "naive"):
            coefficients = shipped.coefficients["softmax" if op == "softmax" else "reduce"][name]
            scores[name] = sum(c * x for c, x in zip(coefficients, terms))
            assert shipped.predict(name, op, n, b, d, longest, span, size, capacity) == scores[name]
        want = "classified" if scores["classified"] < scores["naive"] * (1 - shipped.margin) else "naive"
        assert shipped.choose(op, n, b, d, longest, span, size, capacity) == (
            want, {"max_len": longest, "l2_mib": shipped.l2_mib if capacity is None else capacity,
                   "predicted_us": {name: round(value, 2) for name, value in scores.items()}})
    # The decision uses unrounded scores even if both display as 1.00.
    for value in (math.nextafter(1.0, 0.0), 1.0, math.nextafter(1.0, 2.0)):
        boundary = replace(model([value], [1.0]), version=version)
        choice, details = boundary.choose("max", 10, 5, 1, 3, 1)
        assert choice == ("classified" if value < 1.0 else "naive")
        assert details["predicted_us"] == {"classified": 1.0, "naive": 1.0}
