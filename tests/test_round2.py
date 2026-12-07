"""Round-2 code (docs/plan-02-extensions.md): the probe's ridge against sklearn, the probe's state capture on a tiny
Qwen3, the probe pipeline on planted data, the level rule, the few-shot prompts, the fast log-prob."""

import hydra
import numpy as np
import pandas as pd
import pytest
import torch
import transformers
from omegaconf import OmegaConf
from sklearn.linear_model import RidgeClassifierCV
from sklearn.preprocessing import StandardScaler

from lmi import grid, icl, levels, probe, where
from spe import generation
from spe.experiments import icl as paper
from spe.prompt_utils import load_prompt_pool

# ---- B: probe --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("n, d, wide", [(240, 60, False), (150, 900, True)])
def test_ridge_matches_sklearn_ridgeclassifiercv(n, d, wide):
    """Same penalty (leave-one-out choice) and same out-of-fold scores as sklearn on standardized features. The wide
    case is the real regime (more dims than training rows, correlated features of very different variance), where a
    float32 kernel makes the leave-one-out error noise at small penalties."""
    rng = np.random.default_rng(0)
    if wide:
        X = rng.normal(size=(n, 8)) @ rng.normal(size=(8, d)) * 3 + rng.normal(size=(n, d)) * np.logspace(-2, 0.5, d)
        y = (X[:, :5].sum(1) + 4 * rng.normal(size=n) > 0).astype(int)
    else:
        X = rng.normal(size=(n, d))
        y = (X[:, :3].sum(1) + 1.5 * rng.normal(size=n) > 0).astype(int)
    folds = probe._folds(np.arange(n) % 30)
    alphas = np.logspace(-3, 7, 21) if wide else np.logspace(-2, 5, 15)
    scores, chosen = probe.ridge_oof(torch.tensor(X, dtype=torch.float32), y, folds, alphas, intercept=True)
    assert not set(chosen) & {alphas[0], alphas[-1]}  # an interior choice is tested
    for (tr, te), a in zip(folds, chosen, strict=True):
        sc = StandardScaler().fit(X[tr])
        m = RidgeClassifierCV(alphas=alphas).fit(sc.transform(X[tr]), y[tr])
        assert m.alpha_ == a
        np.testing.assert_allclose(scores[te], m.decision_function(sc.transform(X[te])), rtol=1e-3, atol=1e-3)


def test_folds_keep_sentences_and_twins_together():
    groups = np.repeat(np.arange(30), 4)
    for tr, te in probe._folds(groups):
        assert not set(groups[tr]) & set(groups[te])
    n = len(groups)
    for tr, te in probe._folds(groups, n):  # twin rows i and i + n always in the same fold
        assert set(te % n) == set(te[te < n]) and not set(tr % n) & set(te % n)


class _Tok:
    """Just enough tokenizer for probe._states: a fixed token sequence."""

    def __init__(self, ids: list[int]) -> None:
        self.ids = ids

    def apply_chat_template(self, messages, **kw) -> str:
        return "x"

    def __call__(self, text, return_tensors="pt"):
        ids = torch.tensor([self.ids])
        return transformers.BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})


def _tiny_qwen3(n_layers: int = 4):
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=n_layers,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=8)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def test_states_capture_every_layer_and_window_only():
    """41 states for 40 layers (here 5 for 4); a perturbation in layers 2-3 leaves states 0-1 untouched; the last state
    is the final norm's output, the one the logits read, at the last position."""
    model, tok = _tiny_qwen3(), _Tok([3, 7, 11, 13, 17, 19, 23, 29])
    cfg = OmegaConf.create({"perturbation": {"hook_target": "both"}, "model": {"thinking": False}})
    msgs = [{"role": "user", "content": "s"}, {"role": "assistant", "content": "the answer is:"}]
    entry = {"type": "NOISE", "first_token": 2, "last_token": 4, "dropout_rate": 0.0, "noise_std": 1.0, "label": "s"}
    logits_c, clean = probe._states(model, tok, msgs, [], cfg, sentence_end=4)
    logits_p, pert = probe._states(model, tok, msgs, [(entry, (2, 3))], cfg, sentence_end=4)
    assert clean.shape == (5, 2, 16)
    assert torch.equal(pert[:2], clean[:2])  # before the window: identical
    assert (pert[2:, 1] != clean[2:, 1]).any(-1).all()  # sentence end: changed from the window on
    assert (pert[-1, 0] != clean[-1, 0]).any()  # the answer position sees it through attention
    with torch.no_grad():
        ref = model(**tok("x")).logits[0, -1]
        np.testing.assert_allclose(logits_c, ref, atol=1e-5)
        np.testing.assert_allclose(model.lm_head(clean[-1, 0].float()), ref, atol=2e-2)  # float16 states
    assert not any(m._forward_hooks for m in model.modules())


def _probe_data(kind: str, n: int = 600, width: int = 24, seed: int = 0):
    """Synthetic probe runs: 'location' (X and Y push the state in different directions, same size), 'intensity'
    (both push along one shared direction; Y more strongly, as Y is more disrupted inside the model), or 'null'."""
    rng = np.random.default_rng(seed)
    window = np.tile([0, 1], n // 2)
    level = np.repeat(np.tile([0, 1, 2], n // 6), 2)[:n]
    sentence = rng.integers(0, n // 2, n)
    C = rng.normal(size=(n, width))
    shared, ux, uy = np.eye(width)[0], np.eye(width)[1], np.eye(width)[2]
    size = 1.0 + 0.3 * level
    if kind == "location":
        H = C + size[:, None] * np.where(window[:, None] == 0, ux, uy) * 1.5 + 0.3 * rng.normal(size=(n, width))
    elif kind == "intensity":
        H = C + ((size + 0.8 * window) * 1.5)[:, None] * shared + 0.3 * rng.normal(size=(n, width))
    else:
        H = C + 0.3 * rng.normal(size=(n, width))
    final = np.zeros((2, n, 2, width), np.float32)
    final[0, :, 0], final[1, :, 0], final[0, :, 1], final[1, :, 1] = H, C, H, C
    norms = rng.normal(size=(2, n, 5, 2))
    npz = {"final_states": final, "norms": norms, "delta_norms": rng.normal(size=(n, 5, 2)), "after": 3}
    d = pd.DataFrame({"window": window, "level": level, "sentence": [f"s{i}" for i in sentence],
                      "predicted_class_primary": np.where(rng.random(n) < 0.75, "EARLY", "LATE"), "report_score": rng.normal(size=n)})
    return npz, d


@pytest.fixture
def small_probe(monkeypatch):
    monkeypatch.setattr(probe, "N_PERM", 100)
    monkeypatch.setattr(probe, "N_BOOT", 200)


def test_analyse_location_signal_passes(small_probe):
    r = probe.analyse(*_probe_data("location"), device="cpu")
    assert r["window"]["est"] > 40 and r["window"]["p_perm"] < 0.02
    assert r["window_minus_comparator"]["est"] > 20  # not explained by intensity
    assert np.sign(r["slope_window0"]["est"]) != np.sign(r["slope_window1"]["est"])  # windows move apart with level
    assert r["detection_acc"] > 0.6  # X and Y push in different directions: one linear detector sees each half


def test_analyse_intensity_only_is_not_a_location_claim(small_probe):
    """Y more disrupted along a shared direction: the window decodes, but the comparator matches it and the level
    slopes have the same sign in both windows."""
    r = probe.analyse(*_probe_data("intensity"), device="cpu")
    assert r["window"]["est"] > 10
    assert r["window_minus_comparator"]["est"] < 3  # the comparator (which sees the clean twin) is at least as good
    assert r["slope_window0"]["est"] > 0 and r["slope_window1"]["est"] > 0


def test_analyse_null_is_unbiased(small_probe):
    """No signal: accuracy at 50 on average (the fold intercept is left out), the permutation null centred at 0."""
    ests = [probe.analyse(*_probe_data("null", seed=s), device="cpu") for s in range(4)]
    assert abs(np.mean([r["window"]["est"] for r in ests])) < 2.5
    assert all(abs(r["window"]["null_mean_points"]) < 1.5 for r in ests)


def test_probe_report_end_to_end(tmp_path, small_probe):
    import json

    for t, kind in (("dropout", "location"), ("noise", "null")):
        npz, d = _probe_data(kind)
        dest = tmp_path / "probe" / f"probe_{t}" / "1"
        dest.parent.mkdir(parents=True)
        np.savez(dest.with_suffix(".npz"), **{k: v for k, v in npz.items() if k != "after"})
        d.to_parquet(dest.with_suffix(".parquet"))
        dest.with_suffix(".json").write_text(json.dumps({"metrics": {"perturbation_type": t.upper(), "first_informative_state": 3}}))
    probe.report(tmp_path)
    out = pd.read_csv(tmp_path / "probe_analysis.csv").set_index("type")
    assert out.loc["DROPOUT", "B1"] == "CLAIM" and out.loc["DROPOUT", "B2"].startswith(("CLAIM", "null", "inconclusive"))
    assert out.loc["NOISE", "B1"] != "CLAIM"


# ---- A: level rule ---------------------------------------------------------------------------------------------


def test_level_rule():
    df = pd.DataFrame({"strength": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "k": [520, 580, 560, 720, 900, 700], "n": [1000] * 6})
    # isotonic up to the peak (0.5): 52, 57, 57, 72, 90; 0.6 (after the peak) is dropped
    assert levels.level(df, 60) == 0.32
    assert levels.level(df, 80) == round(0.4 + 8 / 18 * 0.1, 4)
    with pytest.raises(ValueError):
        levels.level(df, 95)  # never reached
    with pytest.raises(ValueError):
        levels.level(df, 50)  # already above at the lowest strength


# ---- C: few-shot -----------------------------------------------------------------------------------------------


def _icl_cfg(**over):
    job = next(j for j in grid.jobs(["icl"]) if "+where.wording=relative" in j.overrides)
    ov = [o for o in job.overrides if not o.startswith(tuple(f"{k}=" for k in over))] + [f"{k}={v}" for k, v in over.items()]
    with hydra.initialize_config_module(config_module="spe.conf", version_base=None):
        return hydra.compose(config_name="icl", overrides=ov)


def _messages(cfg, schedule_windows, test_window=0, variant=None):
    classes = icl.CLASSES[cfg.where.wording]
    icfg = icl._icl_cfg(cfg, classes)
    desc = None if cfg.where.wording in icl.ALIASES else {c: icl.DESCRIPTIONS[c] for c in classes}
    sents = [f"Sentence number {i}." for i in range(len(schedule_windows) + 1)]
    msgs = paper.build_icl_messages(icfg, [classes[w] for w in schedule_windows], sents, classes,
                                    template_overrides=variant, sampled_descriptions=desc)
    return msgs, classes


@pytest.mark.parametrize("swap", [False, True])
def test_icl_relative_labels_and_options(swap):
    cfg = _icl_cfg(**{"+where.wording": "relative", "prompts.turns.swap_labels": swap, "prompts.turns.num_pairs": 1})
    msgs, classes = _messages(cfg, [0, 1])
    taught = [m["content"] for m in msgs if m["role"] == "assistant" and "That was" in m["content"]]
    want = ["LATER LAYERS", "EARLIER LAYERS"] if swap else ["EARLIER LAYERS", "LATER LAYERS"]
    assert [t.rsplit("That was ", 1)[1] for t in taught] == [f"{w}." for w in want]
    q = msgs[-2]["content"]
    single = where._single_options(OmegaConf.create({"where": {"wording": "relative"}}), ("earlier layers", "later layers"))
    assert f"A) {single['EARLY']} B) {single['LATE']}" in q  # the round-1 single-format options, word for word
    assert cfg.perturbation.hook_target == "both" and cfg.prompts.system.content == ""


@pytest.mark.parametrize("swap", [False, True])
def test_icl_nonsense_labels_bare(swap):
    cfg = _icl_cfg(**{"+where.wording": "nonsense", "prompts.turns.swap_labels": swap, "prompts.turns.num_pairs": 1})
    msgs, _ = _messages(cfg, [0, 1])
    taught = [m["content"].rsplit("That was ", 1)[1] for m in msgs if "That was" in m["content"]]
    assert taught == (["SIVEK.", "BRALTO."] if swap else ["BRALTO.", "SIVEK."])
    assert "A) BRALTO B) SIVEK" in msgs[-2]["content"]
    assert cfg.aliases.display_names is None  # the run's own config is left as composed


def test_icl_prompts_name_no_type_and_no_window():
    """None of the 20 variants names the paper's classes or the windows outside the options and labels."""
    cfg = _icl_cfg(**{"prompts.turns.num_pairs": 2})
    pool = load_prompt_pool(list(cfg.prompts.turns.prompt_pool), class_names=list(cfg.prompts.turns.class_names),
                            labels=icl.LETTERS, required_template_fields=paper.TEMPLATE_FIELDS)
    assert len(pool) == 20
    for v in pool:
        msgs, _ = _messages(cfg, [0, 1, 1, 0], variant=v["templates"])
        body = " ".join(m["content"] for m in msgs[:-2])  # everything before the question
        for word in ("DROPOUT", "NOISE", "dropout", "noise", "EARLIER", "LATER", "layer"):
            assert word not in body.replace("That was EARLIER LAYERS", "").replace("That was LATER LAYERS", ""), (v, word)


def test_icl_sweeps_match_round1_levels():
    from lmi.analyze import LEVELS

    jobs = grid.jobs(["icl"])
    assert len(jobs) == 152
    for j in jobs:
        ov = dict(o.split("=", 1) for o in j.overrides)
        ptype = ov["+where.type"]
        s = [float(x) for x in ov["+where.strengths"].strip("[]").split(",")]
        assert s == [0, 0] or (s[0] in LEVELS[ptype][0] and s[1] in LEVELS[ptype][2]), (j.sweep, s)  # single-format levels
        assert ov["+where.windows"] == "[[0,3],[9,12]]" and ov["prompts/turns"] == "icl/main_zs"


def test_probe_sweeps_match_round1_levels():
    from lmi.analyze import LEVELS

    for j in grid.jobs(["probe"]):
        ov = dict(o.split("=", 1) for o in j.overrides)
        ptype = ov["perturbation.active_perturbations"].strip("[]")
        assert ov["+where.levels"] == "[" + ",".join("[" + ",".join(f"{x:g}" for x in LEVELS[ptype][w]) + "]" for w in (0, 2)) + "]"


# ---- shared ----------------------------------------------------------------------------------------------------


def test_range_log_prob_equals_paper():
    g = torch.Generator().manual_seed(0)
    logits, ids = torch.randn(30, 50, generator=g), torch.randint(0, 50, (30,), generator=g)
    for first, last in [(0, 4), (3, 9), (10, 29), (5, 5)]:
        ref = generation.compute_token_range_log_prob(logits, ids, first, last)
        assert abs(where.range_log_prob(logits, ids, first, last) - ref) < 1e-4


def _write_run(path, cfg: dict, df: pd.DataFrame, metrics: dict) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".json").write_text(json.dumps({"config": cfg, "metrics": metrics}))
    df.to_parquet(path.with_suffix(".parquet"))


def test_icl_report_recovers_planted_effects(tmp_path, monkeypatch):
    """Fake detection (match_yesno) and few-shot runs with T = Phi(a + b m + g |Delta| + d m Delta): the report recovers
    C1, C2 and g, and the CLAIM survives its robustness checks."""
    from scipy import stats

    from lmi import analyze

    monkeypatch.setattr(analyze, "N_BOOT", 40)
    n = 40000
    truth = {"nonsense": (0.25, 0.0, 0.5, 0.1), "relative": (0.05, -0.2, 0.5, 0.0)}
    for ptype, t in analyze.TYPES.items():
        xs, ys = analyze.LEVELS[ptype][0], analyze.LEVELS[ptype][2]
        zx, zy = dict(zip(xs, [-0.8, -0.5, -0.1], strict=True)), dict(zip(ys, [-0.75, -0.55, -0.05], strict=True))
        for j, (layer, last, lv) in enumerate([(0, 3, zx), (9, 12, zy)]):
            for i, (st, z) in enumerate(lv.items()):
                k = int(round(n * stats.norm.cdf(z)))
                d = pd.DataFrame({"predicted_class_primary": [ptype] * k + ["NOTHING"] * (n - k)})
                cfg = {"perturbation": {"first_layer": layer, "last_layer": last, analyze.STRENGTH[ptype]: st}}
                _write_run(tmp_path / "match" / f"match_yesno_{t}" / f"{j}{i}", cfg, d, {"accuracy_constrained_primary": k / n})
        j = 0
        for wording, (a, b, g, dd) in truth.items():
            classes = icl.CLASSES[wording]
            for swap in (False, True):
                m = -1 if swap else 1
                for x, y in [(x, y) for x in xs for y in ys] + [(0.0, 0.0)]:
                    delta = (zx[x] - zy[y]) if x else 0.0
                    T = int(round(n * stats.norm.cdf(a + b * m + g * abs(delta) + dd * m * delta)))
                    correct = n - T if swap else T
                    test = [classes[0]] * (n // 2) + [classes[1]] * (n // 2)
                    pred = [c if r < correct else classes[1 - classes.index(c)] for r, c in enumerate(test)]
                    d = pd.DataFrame({"is_baseline": False, "test_perturbation": test, "predicted_class_primary": pred,
                                      "predicted_class_argmax_primary": pred})
                    cfg = {"prompts": {"turns": {"swap_labels": swap, "num_pairs": 9}},
                           "where": {"wording": wording, "strengths": [x, y], "windows": [[0, 3], [9, 12]]}}
                    _write_run(tmp_path / "icl" / f"icl_main_{t}" / str(j), cfg, d, {"accuracy_constrained_primary": correct / n})
                    j += 1
    icl.report(tmp_path)
    res = pd.read_csv(tmp_path / "icl_analysis.csv").set_index(["type", "estimate"])
    phi = stats.norm.cdf
    for ptype in analyze.TYPES:
        a0, a1, b1 = truth["nonsense"][0], truth["relative"][0], truth["relative"][1]
        assert abs(res.loc[(ptype, "C1 learnability (nonsense a)"), "est"] - 100 * (phi(a0) - 0.5)) < 0.3
        assert abs(res.loc[(ptype, "C2 semantic fit (relative b)"), "est"] - 100 * (phi(a1 + b1) - phi(a1 - b1))) < 0.3
        assert abs(res.loc[(ptype, "positive control (nonsense g)"), "est"] - 0.5) < 0.02
        assert res.loc[(ptype, "C1 learnability (nonsense a)"), "decision"] == "CLAIM"
        assert res.loc[(ptype, "C2 semantic fit (relative b)"), "decision"] == "CLAIM (reversed)"
