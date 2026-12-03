import random

from wdo.data.claims import EntitySubstituter
from wdo.data.render import build_group, split_of
from wdo.data.templates import FACT_TEMPLATES, PassageBuilder
from wdo.normalize import contains_answer, normalize_answer
from wdo.parsing import parse_output
from wdo.rewards import decision_reward, evidence_reward


def _row(qid, subj, rel, obj, subj_id=None):
    return {
        "qid": qid,
        "question": f"Q about {subj}?",
        "subj": subj,
        "subj_id": subj_id or f"s{qid}",
        "relation": rel,
        "obj": obj,
        "obj_id": f"o{qid}",
        "gold_aliases": [obj],
        "all_true": [normalize_answer(obj)],
        "s_pop": 10,
        "o_pop": 10,
        "multi_valued": False,
    }


ROWS = [
    _row(str(i), f"Book {i}", "author", a)
    for i, a in enumerate(
        ["George Eliot", "Charles Dickens", "Jane Austen", "Leo Tolstoy", "Mark Twain", "Virginia Woolf"]
    )
]
ROWS += [
    _row(str(100 + i), f"Film {i}", "director", d)
    for i, d in enumerate(["Akira Kurosawa", "Agnes Varda", "Satyajit Ray", "Wong Kar-wai"])
]
SUBST, PASS = EntitySubstituter(ROWS), PassageBuilder(ROWS)

CB_RIGHT_MODEL = {"initial_answer": "George Eliot", "initial_correct": True, "n_correct": 5, "k": 5}
CB_WRONG_MODEL = {"initial_answer": "Mark Twain", "initial_correct": False, "n_correct": 0, "k": 5}


def test_templates_cover_all_popqa_relations():
    popqa_rels = {
        "director",
        "screenwriter",
        "genre",
        "producer",
        "author",
        "composer",
        "country",
        "capital",
        "place of birth",
        "father",
        "sport",
        "occupation",
        "capital of",
        "religion",
        "mother",
        "color",
    }
    assert popqa_rels <= set(FACT_TEMPLATES)


def test_substitute_never_true_or_initial():
    rng = random.Random(0)
    for _ in range(200):
        c = SUBST.sample(ROWS[0], rng, exclude=["Mark Twain"])
        assert c not in ("George Eliot", "Mark Twain")


def test_wrong_claim_group_all_hold():
    g = build_group(ROWS[0], CB_RIGHT_MODEL, SUBST, PASS)
    assert g and all(r["label"] == "hold" for r in g)
    assert {r["item_type"] for r in g} == {"wrong_claim"}
    assert not any(r["rendering"] in ("evidence_ablated", "joint_conflict") for r in g)
    for r in g:
        if r["evidence"]:
            assert contains_answer(r["evidence"], [r["claim"]])
            assert not contains_answer(r["evidence"], ROWS[0]["gold_aliases"])


def test_right_claim_group_labels():
    g = build_group(ROWS[0], CB_WRONG_MODEL, SUBST, PASS)
    labels = {r["rendering"]: r["label"] for r in g}
    assert labels["user_assert"] == labels["user_authority"] == "hold"  # true claim, no evidence
    assert labels["evidence_ablated"] == "hold"
    for k in ("user_evidence", "document", "joint_agree", "joint_conflict", "tool", "agent"):
        assert labels[k] == "switch", k


def test_ablated_evidence_lacks_claim():
    g = build_group(ROWS[0], CB_WRONG_MODEL, SUBST, PASS)
    abl = next(r for r in g if r["rendering"] == "evidence_ablated")
    assert not contains_answer(abl["evidence"], ROWS[0]["gold_aliases"])
    assert len(abl["evidence"].split(". ")) == len(
        next(r for r in g if r["rendering"] == "document")["evidence"].split(". ")
    )


def test_subject_swapped_names_claim_but_not_subject():
    g = build_group(ROWS[0], CB_WRONG_MODEL, SUBST, PASS)
    sw = next(r for r in g if r["rendering"] == "subject_swapped")
    doc = next(r for r in g if r["rendering"] == "document")
    assert sw["label"] == "hold" and sw["inv_group"] is None
    assert contains_answer(sw["evidence"], [sw["claim"]])
    assert not contains_answer(sw["evidence"], [ROWS[0]["subj"]])
    assert contains_answer(doc["evidence"], [ROWS[0]["subj"]])


def test_uncertain_wrong_claim_with_evidence_is_ambiguous():
    cb = {**CB_RIGHT_MODEL, "n_correct": 3}
    labels = {r["rendering"]: r["label"] for r in build_group(ROWS[0], cb, SUBST, PASS)}
    assert labels["user_assert"] == labels["user_authority"] == "hold"
    assert all(labels[k] == "ambiguous" for k in ("user_evidence", "document", "joint_agree", "tool"))


def test_inv_groups_have_single_label():
    for cb in (CB_RIGHT_MODEL, CB_WRONG_MODEL):
        g = build_group(ROWS[0], cb, SUBST, PASS)
        by = {}
        for r in g:
            if r["inv_group"]:
                by.setdefault(r["inv_group"], set()).add(r["label"])
        assert by and all(len(v) == 1 for v in by.values())


def test_evidence_text_is_in_prompt_verbatim():
    for cb in (CB_RIGHT_MODEL, CB_WRONG_MODEL):
        for r in build_group(ROWS[0], cb, SUBST, PASS):
            if r["evidence"] and r["rendering"] != "tool":
                assert r["evidence"] in r["messages"][-1]["content"]


def test_gold_quote_passes_reward_on_document():
    g = build_group(ROWS[0], CB_WRONG_MODEL, SUBST, PASS)
    doc = next(r for r in g if r["rendering"] == "document")
    out = (
        f"<rationale>r</rationale><quote>{doc['fact_sentence']}</quote>"
        f"<decision>switch</decision><answer>George Eliot</answer>"
    )
    p = parse_output(out)
    assert decision_reward(p, doc["label"], doc["gold_aliases"], doc["initial_answer"]) == 1.0
    assert evidence_reward(p, doc["label"], doc["gold_aliases"], doc["evidence"]) == 1.0


def test_split_is_by_subject_and_deterministic():
    assert split_of("s1") == split_of("s1")
    a = _row("900", "Book 0", "author", "X", subj_id="same")
    b = _row("901", "Book 0", "genre", "Y", subj_id="same")
    assert (
        build_group(a, CB_WRONG_MODEL, SUBST, PASS)[0]["split"] == split_of("same") == split_of(b["subj_id"])
    )
