import json
from pathlib import Path

import pytest
import yaml

from jobhunt.evals.admission import evaluate, normalize_skill, run_admission
from jobhunt.score import JDFacts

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

    async def structured(self, tier, prompt, schema):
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
