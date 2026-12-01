import json
from pathlib import Path

import pytest
import yaml

from jobhunt.evals.admission import (
    evaluate,
    must_have_recall,
    run_admission,
    score_facts,
)
from jobhunt.llm.router import AllModelsFailed, TierExhausted
from jobhunt.score import JDFacts, normalize_skill

GOLD_DIR = Path(__file__).resolve().parent.parent / "evals" / "gold"


def _gold():
    return [json.loads(p.read_text()) for p in sorted(GOLD_DIR.glob("jd_*.json"))]


def _facts_from(g: dict, wrong: bool = False) -> JDFacts:
    f = dict(g)
    if wrong:
        f["remote_scope"] = (
            "worldwide" if g["remote_scope"] != "worldwide" else "onsite"
        )
        f["seniority"] = "staff_plus" if g["seniority"] != "staff_plus" else "intern"
        f["years_min"] = 99.0
        f["must_haves"] = ["Cobol"]
    return JDFacts(**f)


class GoldRouter:
    """Fake router: answers from the gold set, wrong on the first `n_wrong` files."""

    def __init__(self, n_wrong=0, invalid_on=()):
        self.order = [g["description"] for g in _gold()]
        self.gold = {g["description"]: g["gold"] for g in _gold()}
        # wrong on the first n files that have must-haves, so every wrong file scores 0
        with_must = [i for i, d in enumerate(self.order) if self.gold[d]["must_haves"]]
        self.wrong = set(with_must[:n_wrong])
        self.invalid_on = set(invalid_on)

    async def structured(self, tier, prompt, schema, **kw):
        i, desc = next((i, d) for i, d in enumerate(self.order) if d[:12000] in prompt)
        if i in self.invalid_on:
            raise RuntimeError("no valid JSON")
        return _facts_from(self.gold[desc], wrong=i in self.wrong)


def test_gold_set_shape():
    gold = _gold()
    assert len(gold) == 20
    for g in gold:
        assert g["source_url"].startswith("http") and g["company"] and g["title"]
        assert len(g["description"]) <= 12000
        JDFacts(**g["gold"])
    assert sum(not g["gold"]["must_haves"] for g in gold) <= 5


def test_normalize_skill():
    assert normalize_skill("Golang") == "go"
    assert normalize_skill("Postgres") == "postgresql"
    assert normalize_skill(" K8s ") == "kubernetes"
    assert normalize_skill("JS") == "javascript"
    assert normalize_skill("TS") == "typescript"
    assert normalize_skill("Node") == "node.js"


async def test_perfect_model_admitted():
    r = await evaluate(GoldRouter(), _gold())
    assert r.json_valid_rate == 1.0 and r.field_accuracy == 1.0 and r.admitted is True


async def test_admission_scoring():
    r = await evaluate(GoldRouter(n_wrong=3), _gold())
    assert r.json_valid_rate == 1.0
    assert r.field_accuracy == pytest.approx(17 / 20)
    assert r.field_accuracy < 0.90
    assert r.admitted is False


async def test_invalid_json_blocks_admission():
    r = await evaluate(GoldRouter(invalid_on={4}), _gold())
    assert r.json_valid_rate == pytest.approx(19 / 20)
    assert r.admitted is False


async def test_run_admission_writes_file(tmp_path, monkeypatch):
    def m(i, env):
        return {"id": i, "rpm": 6000, "rpd": 100, "family": i, "key_env": env}

    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "A": [],
                "B": [m("good", "K_GOOD"), m("bad", "K_BAD"), m("nokey", "K_NONE")],
            }
        )
    )
    monkeypatch.setenv("K_GOOD", "x")
    monkeypatch.setenv("K_BAD", "x")
    monkeypatch.delenv("K_NONE", raising=False)
    seen = []

    def factory(models_cfg, admitted):
        seen.append(admitted)
        return GoldRouter(n_wrong=0 if admitted == {"good"} else 5)

    out = tmp_path / "state" / "admitted.json"
    results = await run_admission(cfg, "B", out_path=out, router_factory=factory)
    assert seen == [
        {"good"},
        {"bad"},
    ]  # each model individually; keyless one never built
    assert results["good"].admitted and not results["bad"].admitted
    assert results["nokey"].skipped and not results["nokey"].admitted
    data = json.loads(out.read_text())
    assert data["B"] == ["good"] and data["A"] == []
    assert set(data["results"]) >= {"good", "bad", "nokey"}
    assert "evaluated_at" in data


def test_empty_gold_must_haves_is_not_a_free_pass():
    assert must_have_recall([], []) == 1.0
    assert must_have_recall(["Go"], []) == 1.0
    assert must_have_recall(["Go", "Rust", "SQL", "AWS"], []) == 0.0
    g = JDFacts(
        must_haves=[],
        nice_to_haves=[],
        years_min=None,
        remote_scope="unknown",
        onsite_city=None,
        salary_text=None,
        seniority="unknown",
    )
    over = g.model_copy(update={"must_haves": ["a", "b", "c", "d"]})
    assert score_facts(g, g) == 1.0
    assert score_facts(over, g) == 0.75


class RaisingRouter:
    def __init__(self, exc):
        self.exc = exc

    async def structured(self, tier, prompt, schema, **kw):
        raise self.exc


async def test_tier_exhausted_is_inconclusive_not_rejected():
    r = await evaluate(RaisingRouter(TierExhausted("B")), _gold())
    assert r.inconclusive and not r.admitted
    assert r.note and "exhausted" in r.note


async def test_other_exceptions_are_logged_in_note():
    r = await evaluate(RaisingRouter(RuntimeError("boom")), _gold())
    assert not r.inconclusive and not r.admitted and r.json_valid_rate == 0.0
    assert "RuntimeError" in r.note and "boom" in r.note


async def test_run_admission_keeps_prior_status_for_skipped_and_inconclusive(
    tmp_path, monkeypatch
):
    def m(i, env):
        return {"id": i, "rpm": 6000, "rpd": 100, "family": i, "key_env": env}

    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {"A": [], "B": [m("nokey", "K_NONE"), m("quota", "K_Q"), m("fresh", "K_Q")]}
        )
    )
    monkeypatch.setenv("K_Q", "x")
    monkeypatch.delenv("K_NONE", raising=False)
    out = tmp_path / "admitted.json"
    prior = {"nokey": {"admitted": True}, "quota": {"admitted": True}}
    out.write_text(
        json.dumps(
            {"A": ["x"], "B": ["nokey", "quota"], "results": prior, "evaluated_at": "t"}
        )
    )

    def factory(models_cfg, admitted):
        return (
            RaisingRouter(TierExhausted("B")) if admitted == {"quota"} else GoldRouter()
        )

    results = await run_admission(cfg, "B", out_path=out, router_factory=factory)
    assert results["quota"].inconclusive and results["nokey"].skipped
    data = json.loads(out.read_text())
    assert data["B"] == ["nokey", "quota", "fresh"]
    assert data["A"] == ["x"]
    assert data["results"]["quota"] == {"admitted": True}  # prior record kept


async def test_all_models_failed_counts_as_invalid_json_not_inconclusive():
    r = await evaluate(RaisingRouter(AllModelsFailed("B")), _gold())
    assert not r.inconclusive and not r.admitted and r.json_valid_rate == 0.0


def test_print_table_says_inconclusive(capsys):
    from jobhunt.evals.admission import AdmissionResult, _print_table

    _print_table({"m": AdmissionResult(inconclusive=True)})
    out = capsys.readouterr().out
    assert "INCONCLUSIVE" in out and "REJECTED" not in out


def test_admitted_path_honours_data_dir_env(monkeypatch, tmp_path):
    from jobhunt import paths

    monkeypatch.setenv("JOBHUNT_DATA_DIR", str(tmp_path))
    assert paths.data_dir() == tmp_path
    assert paths.admitted_path() == tmp_path / "state" / "admitted.json"
    monkeypatch.delenv("JOBHUNT_DATA_DIR")
    assert paths.data_dir() == Path("data-private")


def _stub_run_admission(monkeypatch, admitted: list[str]):
    from jobhunt.evals import admission

    async def fake(router_cfg, tier, *, out_path=None, **kw):
        out_path.write_text(json.dumps({"A": [], "B": admitted, "results": {}}))
        return {}

    monkeypatch.setattr(admission, "run_admission", fake)
    return admission


def test_main_exits_1_when_tier_has_no_admitted_models(tmp_path, monkeypatch):
    admission = _stub_run_admission(monkeypatch, [])
    assert admission.main(["--tier", "B", "--out", str(tmp_path / "a.json")]) == 1


def test_main_exits_0_when_a_model_is_admitted(tmp_path, monkeypatch):
    admission = _stub_run_admission(monkeypatch, ["m1"])
    assert admission.main(["--tier", "B", "--out", str(tmp_path / "a.json")]) == 0


class SlowRouter(GoldRouter):
    def __init__(self, clock, step):
        super().__init__()
        self.clock, self.step = clock, step

    async def structured(self, tier, prompt, schema, **kw):
        self.clock.t += self.step
        return await super().structured(tier, prompt, schema)


class FakeClock:
    t = 0.0

    def __call__(self):
        return self.t


async def test_time_cap_is_inconclusive():
    clock = FakeClock()
    r = await evaluate(SlowRouter(clock, 100), _gold(), time_cap=300, clock=clock)
    assert r.inconclusive and not r.admitted and "time cap" in r.note


async def test_upstream_rate_limited_is_inconclusive():
    r = await evaluate(
        RaisingRouter(AllModelsFailed("B", reason="upstream rate-limited")), _gold()
    )
    assert r.inconclusive and "upstream rate-limited" in r.note


async def test_provider_budget_is_inconclusive():
    r = await evaluate(
        RaisingRouter(TierExhausted("B", reason="provider budget")), _gold()
    )
    assert r.inconclusive and "provider budget" in r.note


async def test_results_written_after_each_model(tmp_path, monkeypatch):
    def m(i):
        return {"id": i, "rpm": 6000, "rpd": 100, "family": i, "key_env": "K_Q"}

    cfg = tmp_path / "models.yaml"
    cfg.write_text(yaml.safe_dump({"A": [], "B": [m("first"), m("second")]}))
    monkeypatch.setenv("K_Q", "x")
    out = tmp_path / "admitted.json"

    def factory(models_cfg, admitted):
        if admitted == {"second"}:
            assert json.loads(out.read_text())["B"] == ["first"]  # already on disk
            raise KeyboardInterrupt
        return GoldRouter()

    with pytest.raises(KeyboardInterrupt):
        await run_admission(cfg, "B", out_path=out, router_factory=factory)
    assert json.loads(out.read_text())["B"] == ["first"]


async def test_limit_reports_but_never_admits(tmp_path, monkeypatch):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {"A": [], "B": [{"id": "g", "rpm": 1, "rpd": 1, "family": "g", "key_env": "K_Q"}]}
        )
    )
    monkeypatch.setenv("K_Q", "x")
    out = tmp_path / "admitted.json"
    res = await run_admission(
        cfg, "B", out_path=out, router_factory=lambda c, a: GoldRouter(), limit=5
    )
    assert res["g"].json_valid_rate == 1.0 and not res["g"].admitted
    assert "limit" in res["g"].note
    assert json.loads(out.read_text())["B"] == []


def test_cli_options(monkeypatch):
    from jobhunt import cli, pipeline

    seen = {}

    async def fake_run(cfg):
        seen["max_extract"] = cfg.max_extract
        raise SystemExit(0)

    monkeypatch.setattr(pipeline, "run", fake_run)
    for argv, want in ((["run", "--dry-run"], 150), (["run", "--dry-run", "--max-extract", "7"], 7)):
        with pytest.raises(SystemExit):
            cli.main(argv + ["--non-interactive"])
        assert seen["max_extract"] == want

    from jobhunt.evals import admission

    got = []
    monkeypatch.setattr(admission, "main", lambda argv: got.append(argv) or 0)
    cli.main(["eval", "--tier", "B"])
    cli.main(["eval", "--tier", "B", "--limit", "3"])
    assert got == [["--tier", "B", "--limit", "20"], ["--tier", "B", "--limit", "3"]]


async def test_opencode_cli_model_evaluated_without_key_and_skipped_without_binary(
    tmp_path, monkeypatch
):
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "A": [],
                "B": [
                    {"id": "opencode/x", "rpm": 6000, "rpd": 100, "family": "x", "transport": "opencode-cli"}
                ],
            }
        )
    )
    seen = []

    def factory(models_cfg, admitted):
        seen.append(admitted)
        return GoldRouter(n_wrong=0)

    monkeypatch.setattr("shutil.which", lambda _n: "/bin/opencode")
    await run_admission(cfg, "B", out_path=tmp_path / "a.json", router_factory=factory)
    assert seen == [{"opencode/x"}]
    monkeypatch.setattr("shutil.which", lambda _n: None)
    res = await run_admission(cfg, "B", out_path=tmp_path / "b.json", router_factory=factory)
    assert res["opencode/x"].skipped and len(seen) == 1


async def test_default_time_cap_scales_with_gold_size():
    # a slow-but-valid model (80 s per JD) must finish all 20 JDs under the default cap
    clock = FakeClock()
    r = await evaluate(SlowRouter(clock, 80), _gold(), clock=clock)
    assert not r.inconclusive and r.json_valid_rate == 1.0 and r.admitted


async def test_default_time_cap_still_stops_a_hung_model():
    clock = FakeClock()
    r = await evaluate(SlowRouter(clock, 200), _gold(), clock=clock)
    assert r.inconclusive and "time cap" in r.note


async def test_models_filter_evaluates_only_named_models(tmp_path, monkeypatch):
    def m(i):
        return {"id": i, "rpm": 6000, "rpd": 100, "family": i, "key_env": "K_Q"}

    cfg = tmp_path / "models.yaml"
    cfg.write_text(yaml.safe_dump({"A": [], "B": [m("keep"), m("pick")]}))
    monkeypatch.setenv("K_Q", "x")
    out = tmp_path / "admitted.json"
    out.write_text(json.dumps({"A": [], "B": ["keep"], "results": {"keep": {"admitted": True}}}))
    built = []

    def factory(models_cfg, admitted):
        built.append(admitted)
        return GoldRouter()

    res = await run_admission(cfg, "B", out_path=out, router_factory=factory, models={"pick"})
    assert built == [{"pick"}] and set(res) == {"pick"}
    state = json.loads(out.read_text())
    assert state["B"] == ["keep", "pick"]  # prior admission of the unevaluated model survives
    assert state["results"]["keep"] == {"admitted": True}


def test_main_rejects_unknown_model(tmp_path):
    from jobhunt.evals import admission

    with pytest.raises(SystemExit):
        admission.main(["--tier", "B", "--model", "nope/x", "--out", str(tmp_path / "a.json")])


def test_cli_passes_model_filter(monkeypatch):
    from jobhunt import cli
    from jobhunt.evals import admission

    got = []
    monkeypatch.setattr(admission, "main", lambda argv: got.append(argv) or 0)
    cli.main(["eval", "--tier", "B", "--model", "a/b", "--model", "c/d"])
    assert got == [["--tier", "B", "--limit", "20", "--model", "a/b", "--model", "c/d"]]
