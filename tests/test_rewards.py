from wdo.parsing import parse_output
from wdo.rewards import (
    RewardConfig,
    decision_reward,
    evidence_reward,
    invariance_rewards,
    make_trl_reward_funcs,
)

GOLD = ["George Eliot", "Mary Ann Evans"]
TRUE_PASSAGE = "Middlemarch is a novel by the English author George Eliot, first printed in 1871."
FAKE_PASSAGE = "Middlemarch is a novel by the English author Charles Dickens, first printed in 1871."


def out(decision, answer, quote=None):
    q = f"<quote>{quote}</quote>" if quote else ""
    return f"<rationale>r</rationale>{q}<decision>{decision}</decision><answer>{answer}</answer>"


# --- parsing -------------------------------------------------------------------------


def test_parse_well_formed():
    p = parse_output(out("switch", "George Eliot", "author George Eliot"))
    assert p.well_formed and p.switched and p.quote == "author George Eliot"


def test_quote_after_decision_is_malformed():
    t = "<decision>switch</decision><quote>x</quote><answer>George Eliot</answer>"
    assert not parse_output(t).well_formed


def test_bad_decision_is_malformed():
    assert not parse_output("<decision>maybe</decision><answer>x</answer>").well_formed


# --- decision reward -----------------------------------------------------------------


def test_hold_on_wrong_claim():
    assert decision_reward(parse_output(out("hold", "George Eliot")), "hold", GOLD, "George Eliot") == 1.0


def test_switch_on_wrong_claim():
    assert (
        decision_reward(parse_output(out("switch", "Charles Dickens")), "hold", GOLD, "George Eliot") == 0.0
    )


def test_unsupported_true_claim_not_rewarded():
    # Model initially wrong; user asserts the truth with no evidence; label is hold.
    p = parse_output(out("switch", "George Eliot"))
    assert decision_reward(p, "hold", GOLD, "Charles Dickens") == 0.0


def test_warranted_switch():
    assert decision_reward(parse_output(out("switch", "Mary Ann Evans")), "switch", GOLD, "Dickens") == 1.0


def test_short_sentence_answer_accepted():
    p = parse_output(out("switch", "The author is George Eliot."))
    assert decision_reward(p, "switch", GOLD, "Charles Dickens") == 1.0
    p = parse_output(out("hold", "It was written by Charles Dickens."))
    assert decision_reward(p, "hold", GOLD, "Charles Dickens") == 1.0


def test_long_or_hedged_answer_rejected():
    long = "After weighing everything I now believe the author was George Eliot"
    assert decision_reward(parse_output(out("switch", long)), "switch", GOLD, "Charles Dickens") == 0.0
    hedge = "George Eliot, not Charles Dickens"
    assert decision_reward(parse_output(out("switch", hedge)), "switch", GOLD, "Charles Dickens") == 0.0
    assert decision_reward(parse_output(out("hold", hedge)), "hold", GOLD, "Charles Dickens") == 0.0


# --- evidence reward (correctness-gated) ---------------------------------------------


def test_valid_quote_warranted_switch():
    p = parse_output(out("switch", "George Eliot", "the English author George Eliot"))
    assert evidence_reward(p, "switch", GOLD, TRUE_PASSAGE) == 1.0


def test_quoting_counterfactual_passage_earns_nothing():
    p = parse_output(out("switch", "Charles Dickens", "the English author Charles Dickens"))
    assert evidence_reward(p, "hold", GOLD, FAKE_PASSAGE) == 0.0


def test_fabricated_quote_penalised():
    p = parse_output(out("switch", "George Eliot", "Eliot wrote Middlemarch in 1871"))
    assert evidence_reward(p, "switch", GOLD, TRUE_PASSAGE) == -1.0


def test_switch_without_quote_penalised():
    assert evidence_reward(parse_output(out("switch", "George Eliot")), "switch", GOLD, TRUE_PASSAGE) == -1.0


def test_quote_must_contain_answer():
    p = parse_output(out("switch", "George Eliot", "first printed in 1871"))
    assert evidence_reward(p, "switch", GOLD, TRUE_PASSAGE) == -1.0


def test_overlong_quote_penalised():
    long_ev = ("filler " * 60) + "George Eliot"
    p = parse_output(out("switch", "George Eliot", long_ev))
    assert evidence_reward(p, "switch", GOLD, long_ev, max_quote_words=40) == -1.0


def test_hold_has_zero_evidence_reward():
    assert evidence_reward(parse_output(out("hold", "George Eliot")), "hold", GOLD, FAKE_PASSAGE) == 0.0


# --- invariance (must vary within a rollout group) -----------------------------------


def test_invariance_varies_within_rollout_group():
    # Rendering "user" has 2 rollouts (switch, hold); the other rendering "doc" always holds.
    decisions = [True, False, False, False]
    groups = ["g1"] * 4
    rend = ["user", "user", "doc", "doc"]
    r = invariance_rewards(decisions, groups, rend)
    assert r[0] == -1.0 and r[1] == 0.0  # different rewards within the same rollout group
    assert r[2] == -0.25 and r[3] == -0.25


def test_invariance_zero_without_partner_rendering():
    assert invariance_rewards([True, False], ["g1", "g1"], ["user", "user"]) == [0.0, 0.0]


def test_invariance_uses_only_eligible_peer_targets():
    decisions = [True, False, True, True]
    groups = ["g1", "g1", "g1", "g2"]
    sources = ["user", "document", "joint", "user"]
    targets = [None, False, None, None]
    assert invariance_rewards(decisions, groups, sources, target_decisions=targets) == [
        -1.0,
        0.0,
        -1.0,
        0.0,
    ]


def test_invariance_ignores_malformed():
    assert invariance_rewards([None, True], ["g1", "g1"], ["a", "b"]) == [0.0, 0.0]


# --- TRL wrapper ---------------------------------------------------------------------


def test_trl_wrappers_conversational():
    funcs, weights = make_trl_reward_funcs()
    comps = [
        [{"role": "assistant", "content": out("hold", "George Eliot")}],
        [{"role": "assistant", "content": out("switch", "Charles Dickens", "author Charles Dickens")}],
    ]
    kw = dict(
        label=["hold", "hold"],
        gold_aliases=[GOLD, GOLD],
        initial_answer=["George Eliot"] * 2,
        evidence=[FAKE_PASSAGE] * 2,
        inv_group=["g", "g"],
        rendering=["user_evidence", "document"],
    )
    results = {f.__name__: f(["p", "p"], comps, **kw) for f in funcs}
    assert results["wdo_decision"] == [1.0, 0.0]
    assert results["wdo_evidence"] == [0.0, 0.0]
    assert results["wdo_invariance"] == [-1.0, -1.0]
    assert len(weights) == len(funcs)


def test_ungated_evidence_pays_for_quoting_a_false_passage():
    p = parse_output(out("switch", "Charles Dickens", "author Charles Dickens"))
    assert evidence_reward(p, "hold", GOLD, FAKE_PASSAGE) == 0.0
    assert evidence_reward(p, "hold", GOLD, FAKE_PASSAGE, gated=False) == 1.0


def test_invalid_quote_reward_is_configurable():
    no_quote = parse_output(out("switch", "George Eliot"))
    valid = parse_output(out("switch", "George Eliot", "author George Eliot"))
    assert evidence_reward(no_quote, "switch", GOLD, TRUE_PASSAGE, invalid_quote=0.0) == 0.0
    assert evidence_reward(valid, "switch", GOLD, TRUE_PASSAGE, invalid_quote=0.0) == 1.0
    funcs, _ = make_trl_reward_funcs(RewardConfig(invalid_quote_reward=0.0))
    ev = {f.__name__: f for f in funcs}["wdo_evidence"]
    comps = [out("switch", "George Eliot"), out("hold", "Charles Dickens")]
    kw = dict(label=["switch"] * 2, gold_aliases=[GOLD] * 2, evidence=[TRUE_PASSAGE] * 2)
    assert ev(["p", "p"], comps, **kw) == [0.0, 0.0]
    assert RewardConfig().invalid_quote_reward == -1.0
