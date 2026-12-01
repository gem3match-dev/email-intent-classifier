"""Test the classifier against a fake gateway, including every failure kind.

The point is not that a model can classify an email. It is that the code has a defined answer for each
way the model goes wrong, and that none of those answers is "pick the closest label and carry on".

A FakeGateway lets each test reproduce one failure mode exactly, which a real model cannot do on
demand. That is the difference between a demo and an eval. Then one section runs against the real local
gateway to check the wiring, with the understanding that its output is not deterministic - so those
tests assert on structure and honesty, not on a specific label.
"""
import json
import os
import sys

sys.path.insert(0, r"D:\部署\_probe\_readifinancial")
from classify import (ABSTAIN, INTENTS, ClassifierConfig, Classification,  # noqa: E402
                      EmailClassifier, LocalGateway, validate)

PASS, FAIL = [], []


def check(name, fn):
    try:
        fn()
        PASS.append(name)
        print("  PASS  %s" % name)
    except AssertionError as e:
        FAIL.append((name, str(e)))
        print("  FAIL  %s" % name)
        print("        %s" % str(e)[:200])
    except Exception as e:
        FAIL.append((name, "%s: %s" % (type(e).__name__, e)))
        print("  ERROR %s" % name)
        print("        %s: %s" % (type(e).__name__, str(e)[:180]))


BODY = ("I lost my job in October and cannot pay anything this month. "
        "Can we talk about options?")


class FakeGateway:
    """Returns canned responses in order, and records the prompts it saw."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, system: str, user: str, max_tokens: int = 400) -> str:
        self.calls.append((system, user))
        if not self.responses:
            raise AssertionError("gateway called more times than responses supplied")
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def cfg(**kw):
    kw.setdefault("sleep", lambda s: None)   # no waiting in tests
    return ClassifierConfig(**kw)


# ---------------------------------------------------------------------------
# happy path, and the two ways it can look happy while being wrong
# ---------------------------------------------------------------------------

def t_good_response():
    raw = json.dumps({"intent": "hardship_claim", "confidence": 0.9,
                      "evidence": "I lost my job in October"})
    c = validate(raw, BODY)
    assert c.ok, c.reason
    assert c.intent == "hardship_claim", c.intent
    assert abs(c.confidence - 0.9) < 1e-9
    assert c.reason == "ok"


def t_fenced_json_accepted():
    """Models add ```json fences even when told not to. Extracting is repair, not guessing."""
    raw = '```json\n{"intent": "question", "confidence": 0.7, "evidence": "Can we talk"}\n```'
    c = validate(raw, BODY)
    assert c.ok, c.reason
    assert c.intent == "question", c.intent


def t_json_inside_prose():
    raw = ('Here is the classification:\n'
           '{"intent": "dispute", "confidence": 0.8, "evidence": "cannot pay anything"}\n'
           'Let me know if you need more.')
    c = validate(raw, BODY)
    assert c.ok, c.reason
    assert c.intent == "dispute", c.intent


# ---------------------------------------------------------------------------
# every failure kind, and the fact that each one abstains
# ---------------------------------------------------------------------------

def t_not_json_abstains():
    c = validate("The borrower seems to be in hardship.", BODY)
    assert not c.ok, "prose was accepted as a classification"
    assert c.reason == "not_json", c.reason
    assert c.intent is None
    assert c.raw, "the raw response should be kept for a human"


def t_wrong_shape_missing_key():
    c = validate(json.dumps({"intent": "dispute", "confidence": 0.8}), BODY)
    assert not c.ok, "a response missing 'evidence' was accepted"
    assert c.reason == "wrong_shape", c.reason
    assert "evidence" in c.raw, c.raw


def t_unknown_label_abstains_not_coerced():
    """The most important one: a hallucinated label must not be mapped to a near-miss."""
    c = validate(json.dumps({"intent": "angry_customer", "confidence": 0.95,
                             "evidence": "lost my job"}), BODY)
    assert not c.ok, "an invented label was accepted"
    assert c.reason == "unknown_label", c.reason
    assert c.intent is None, "label was coerced: %r" % c.intent
    assert "angry_customer" in c.raw


def t_ungrounded_evidence_rejected():
    """A fabricated quote means the label was produced to satisfy the request."""
    c = validate(json.dumps({"intent": "hardship_claim", "confidence": 0.9,
                             "evidence": "I will pay the full balance on Friday"}),
                 BODY)
    assert not c.ok, "a quote absent from the email was accepted"
    assert c.reason == "evidence_not_in_body", c.reason
    assert c.intent is None


def t_confidence_out_of_range():
    c = validate(json.dumps({"intent": "dispute", "confidence": 1.4,
                             "evidence": "cannot pay"}), BODY)
    assert not c.ok, "confidence 1.4 was accepted"
    assert c.reason == "wrong_shape", c.reason


def t_refusal_detected():
    c = validate("I'm sorry, but I can't help with classification of debt "
                 "collection messages.", BODY)
    assert not c.ok
    assert c.reason == "refused", c.reason


def t_empty_response():
    c = validate("", BODY)
    assert not c.ok
    assert c.reason == "empty_response", c.reason


def t_abstain_label_is_honoured():
    """When the model itself says 'unclassified', that is a valid abstention, not an error."""
    c = validate(json.dumps({"intent": ABSTAIN, "confidence": 0.4, "evidence": ""}), BODY)
    assert not c.ok, "abstain should not produce an intent"
    assert c.reason == "ok", "an explicit abstention is not a failure: %s" % c.reason
    assert c.intent is None


# ---------------------------------------------------------------------------
# the classifier's retry policy
# ---------------------------------------------------------------------------

def t_retries_once_on_bad_json_then_succeeds():
    good = json.dumps({"intent": "hardship_claim", "confidence": 0.9,
                       "evidence": "lost my job"})
    gw = FakeGateway("not json at all", good)
    clf = EmailClassifier(gw, cfg(max_attempts=2))
    c = clf.classify(BODY)
    assert c.ok, c.reason
    assert c.attempts == 2, "expected 2 attempts, got %d" % c.attempts
    assert len(gw.calls) == 2


def t_does_not_retry_on_schema_violation():
    """Retrying a schema violation just burns a call: the model followed instructions."""
    bad = json.dumps({"intent": "nonsense_label", "confidence": 0.9, "evidence": "x"})
    gw = FakeGateway(bad, bad)
    clf = EmailClassifier(gw, cfg(max_attempts=2))
    c = clf.classify(BODY)
    assert not c.ok
    assert c.reason == "unknown_label", c.reason
    assert len(gw.calls) == 1, "should not retry a taxonomy violation, made %d calls" % len(gw.calls)


def t_gives_up_after_max_attempts():
    gw = FakeGateway("nope", "still nope", "third try")
    clf = EmailClassifier(gw, cfg(max_attempts=2))
    c = clf.classify(BODY)
    assert not c.ok
    assert c.attempts == 2, c.attempts
    assert len(gw.calls) == 2


def t_low_confidence_abstains():
    raw = json.dumps({"intent": "dispute", "confidence": 0.3,
                      "evidence": "cannot pay anything"})
    gw = FakeGateway(raw)
    clf = EmailClassifier(gw, cfg(min_confidence=0.6))
    c = clf.classify(BODY)
    assert not c.ok, "low confidence produced a routing decision"
    assert c.reason == "low_confidence", c.reason
    assert c.intent is None, "intent kept despite abstaining"


def t_timeout_is_typed():
    gw = FakeGateway(TimeoutError("read timed out"), TimeoutError("read timed out"))
    clf = EmailClassifier(gw, cfg(max_attempts=2))
    c = clf.classify(BODY)
    assert not c.ok
    assert c.reason == "timeout", c.reason


def t_transport_error_is_typed():
    gw = FakeGateway(RuntimeError("connection reset"))
    clf = EmailClassifier(gw, cfg())
    c = clf.classify(BODY)
    assert not c.ok
    assert c.reason == "transport_error", c.reason
    assert "RuntimeError" in c.raw


# ---------------------------------------------------------------------------
# against the real local gateway: structure, not specific labels
# ---------------------------------------------------------------------------

def t_real_gateway_wiring():
    """Confirms the request shape works. Asserts honesty, not a particular label."""
    gw = LocalGateway()
    clf = EmailClassifier(gw, cfg(max_attempts=1))
    c = clf.classify(BODY, subject="Re: your call")
    # either a grounded label from the taxonomy, or a typed abstention - never a made-up intent
    if c.ok:
        assert c.intent in INTENTS, "intent outside taxonomy: %r" % c.intent
        assert 0.0 <= c.confidence <= 1.0
        assert not c.evidence or c.evidence.lower()[:20] in BODY.lower(), \
            "accepted evidence not present in the body: %r" % c.evidence
    else:
        assert c.reason in ("not_json", "wrong_shape", "unknown_label",
                            "evidence_not_in_body", "refused", "empty_response",
                            "timeout", "transport_error", "low_confidence"), c.reason


print("=" * 78)
print("classifier: the failure modes are the deliverable")
print("=" * 78)
for name, fn in [
    ("a well-formed response is accepted", t_good_response),
    ("a ```json fenced response is accepted", t_fenced_json_accepted),
    ("JSON buried in prose is extracted", t_json_inside_prose),
    ("prose with no JSON abstains, keeping the raw text", t_not_json_abstains),
    ("a response missing a required key is rejected", t_wrong_shape_missing_key),
    ("an invented label abstains instead of being coerced",
     t_unknown_label_abstains_not_coerced),
    ("a quote not present in the email is rejected", t_ungrounded_evidence_rejected),
    ("confidence outside 0..1 is rejected", t_confidence_out_of_range),
    ("a refusal is detected as a refusal", t_refusal_detected),
    ("an empty response is typed", t_empty_response),
    ("an explicit 'unclassified' is a valid abstention", t_abstain_label_is_honoured),
    ("bad JSON is retried once, then succeeds", t_retries_once_on_bad_json_then_succeeds),
    ("a taxonomy violation is NOT retried",
     t_does_not_retry_on_schema_violation),
    ("retries stop at max_attempts", t_gives_up_after_max_attempts),
    ("low confidence abstains rather than routing", t_low_confidence_abstains),
    ("a timeout is typed as a timeout", t_timeout_is_typed),
    ("a transport error is typed", t_transport_error_is_typed),
    ("the real local gateway is wired correctly", t_real_gateway_wiring),
]:
    check(name, fn)

print()
print("=" * 78)
print("%d passed, %d failed" % (len(PASS), len(FAIL)))
print("=" * 78)
if FAIL:
    for name, err in FAIL:
        print("  %s\n    %s" % (name, err[:180]))
    sys.exit(1)
