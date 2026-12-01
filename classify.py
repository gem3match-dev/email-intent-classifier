"""Classify a borrower email reply into a fixed set of intents, with structured output.

Design constraints, in order of importance:

1. A wrong label costs more than no label. In a collections workflow the label decides which queue
   a case lands in, so the classifier is allowed to abstain and the caller must handle it.
2. The label set is closed. An open vocabulary lets the model always answer, which hides errors.
3. Every failure is typed. "The model did something unexpected" is not actionable; "valid JSON,
   unknown label" is.

Usage::

    clf = EmailClassifier(gateway=LocalGateway())
    result = clf.classify("I lost my job and can't pay this month")
    if result.intent is None:
        route_to_human(result.reason, result.raw)
    else:
        route(result.intent, result.confidence)
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol


# ---------------------------------------------------------------------------
# the taxonomy
# ---------------------------------------------------------------------------

INTENTS = (
    "promise_to_pay",      # a commitment with a date or amount
    "hardship_claim",      # unable to pay now, reasons given
    "dispute",             # contests the debt or the amount
    "wrong_party",         # not the borrower, wrong number, deceased, etc.
    "question",            # asks something, no commitment and no dispute
)
ABSTAIN = "unclassified"

# A short definition per label, because the difference between hardship_claim and
# promise_to_pay is exactly where a model will drift: "I can pay next month" is a promise,
# "I can't pay until I find work" is hardship.
LABEL_GUIDE = {
    "promise_to_pay": "the sender commits to paying, with a date, an amount, or both",
    "hardship_claim": "the sender says they cannot pay now, with a reason; no commitment",
    "dispute": "the sender contests that the debt, the amount, or the charge is correct",
    "wrong_party": "the sender says this is not their loan, not their number, or the "
                   "borrower is deceased or unreachable",
    "question": "the sender asks for information and does neither of the above",
}

SCHEMA_HINT = """Return JSON with exactly these keys and nothing else:
  "intent": one of %s, or "%s" if none of them fit
  "confidence": a number from 0 to 1
  "evidence": a verbatim substring of the email, at most 160 characters, that justifies
              the label; empty string if abstaining
Do not add commentary, markdown fences, or explanation.""" % (
    ", ".join(INTENTS), ABSTAIN)


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------

@dataclass
class Classification:
    """The outcome, including the failures.

    `intent` is None whenever the pipeline could not produce a trustworthy label.
    `reason` is then one of the failure kinds below, and `raw` holds whatever the model
    said so a human can see it without re-running anything.
    """
    intent: str | None
    confidence: float
    evidence: str
    reason: str = "ok"
    raw: str = ""
    attempts: int = 1

    @property
    def ok(self) -> bool:
        return self.intent is not None

    def as_row(self) -> dict:
        return {"intent": self.intent, "confidence": self.confidence,
                "evidence": self.evidence, "reason": self.reason,
                "attempts": self.attempts}


# failure kinds, each with a different recovery
REASON_OK = "ok"
REASON_NOT_JSON = "not_json"
REASON_WRONG_SHAPE = "wrong_shape"
REASON_UNKNOWN_LABEL = "unknown_label"
REASON_UNGROUNDED = "evidence_not_in_body"
REASON_REFUSED = "refused"
REASON_EMPTY = "empty_response"
REASON_TIMEOUT = "timeout"
REASON_TRANSPORT = "transport_error"


# ---------------------------------------------------------------------------
# the gateway
# ---------------------------------------------------------------------------

class ChatGateway(Protocol):
    def complete(self, system: str, user: str, max_tokens: int = 400) -> str:
        ...


class LocalGateway:
    """The local OpenAI-shaped gateway on 18899.

    Kept thin on purpose: the classifier should be testable against a fake gateway, so
    nothing here leaks into the logic under test.
    """

    def __init__(self, base: str = "http://127.0.0.1:18899",
                 key: str = "ofm-WLevBzucmn_yS4klOxDNdegJc7wjRQSi",
                 model: str = "kilo-auto/free", timeout: int = 90):
        self.base = base.rstrip("/")
        self.key = key
        self.model = model
        self.timeout = timeout
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}))

    def complete(self, system: str, user: str, max_tokens: int = 400) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(payload).encode(), method="POST",
            headers={"Authorization": "Bearer " + self.key,
                     "Content-Type": "application/json"})
        with self._opener.open(req, timeout=self.timeout) as r:
            d = json.loads(r.read())
        return ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


# ---------------------------------------------------------------------------
# parsing helpers
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$", re.I)


def _strip_fence(text: str) -> str:
    m = _FENCE.match(text or "")
    return m.group(1) if m else (text or "")


def _extract_object(text: str) -> str | None:
    """The outermost {...} in the response, if any.

    Models wrap JSON in prose even when told not to. Extracting the object is a repair, not
    a guess: if what is inside is valid JSON matching the schema, accepting it costs
    nothing. If it is not, the next check rejects it.
    """
    s = _strip_fence(text).strip()
    if s.startswith("{") and s.endswith("}"):
        return s
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


def validate(raw_text: str, body: str) -> Classification:
    """Turn a raw model response into a Classification, or a typed failure.

    Order matters. Structural problems are checked before semantic ones, because a
    semantically plausible answer inside a malformed object is still unusable - coercing
    it is how "the pipeline works" and "the data is wrong" end up in the same dashboard.
    """
    obj_text = _extract_object(raw_text)
    if obj_text is None:
        if not (raw_text or "").strip():
            return Classification(None, 0.0, "", REASON_EMPTY, raw_text)
        # a refusal reads as prose; detect the common shapes rather than guessing at intent
        low = (raw_text or "").lower()
        if any(k in low for k in ("i can't", "i cannot", "i'm unable", "sorry,",
                                  "as an ai", "i won't")):
            return Classification(None, 0.0, "", REASON_REFUSED, raw_text[:400])
        return Classification(None, 0.0, "", REASON_NOT_JSON, raw_text[:400])

    try:
        obj = json.loads(obj_text)
    except json.JSONDecodeError:
        return Classification(None, 0.0, "", REASON_NOT_JSON, raw_text[:400])

    if not isinstance(obj, dict):
        return Classification(None, 0.0, "", REASON_WRONG_SHAPE, raw_text[:400])

    missing = [k for k in ("intent", "confidence", "evidence") if k not in obj]
    extra = [k for k in obj if k not in ("intent", "confidence", "evidence")]
    if missing:
        return Classification(None, 0.0, "", REASON_WRONG_SHAPE,
                              "missing keys: %s | raw: %s"
                              % (",".join(missing), raw_text[:300]))

    intent = obj.get("intent")
    if not isinstance(intent, str):
        return Classification(None, 0.0, "", REASON_WRONG_SHAPE,
                              "intent is not a string: %r" % (intent,))
    intent_norm = intent.strip().lower().replace(" ", "_").replace("-", "_")
    if intent_norm != ABSTAIN and intent_norm not in INTENTS:
        # not coerced to the nearest label: a hallucinated category means the model did
        # not follow the taxonomy, and picking the closest one hides that
        return Classification(None, 0.0, "", REASON_UNKNOWN_LABEL,
                              "label %r not in taxonomy | extra=%s"
                              % (intent, ",".join(extra) or "-"))

    try:
        conf = float(obj.get("confidence"))
    except (TypeError, ValueError):
        return Classification(None, 0.0, "", REASON_WRONG_SHAPE,
                              "confidence not a number: %r" % (obj.get("confidence"),))
    if not (0.0 <= conf <= 1.0):
        return Classification(None, 0.0, "", REASON_WRONG_SHAPE,
                              "confidence out of range: %r" % (conf,))

    evidence = obj.get("evidence")
    if not isinstance(evidence, str):
        return Classification(None, 0.0, "", REASON_WRONG_SHAPE,
                              "evidence not a string: %r" % (evidence,))

    if intent_norm == ABSTAIN:
        return Classification(None, conf, "", REASON_OK, raw_text[:400])

    # grounding: if the model quotes something, it should be in the email. A fabricated
    # quote is the clearest signal that the label was invented to satisfy the request.
    ev = evidence.strip().strip('"').strip()
    if ev and not _grounded(ev, body):
        return Classification(None, conf, ev, REASON_UNGROUNDED,
                              "evidence not found in body: %r" % ev[:120])

    return Classification(intent_norm, conf, ev, REASON_OK, raw_text[:400])


def _grounded(evidence: str, body: str) -> bool:
    """Is the quote actually in the email, allowing for whitespace and case differences?"""
    def norm(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip().lower()
    return norm(evidence) in norm(body)


# ---------------------------------------------------------------------------
# the classifier
# ---------------------------------------------------------------------------

@dataclass
class ClassifierConfig:
    min_confidence: float = 0.6      # below this, abstain rather than route
    max_attempts: int = 2            # one repair attempt, then give up
    retry_on: tuple = (REASON_NOT_JSON, REASON_TIMEOUT, REASON_TRANSPORT)
    sleep: Callable[[float], None] = time.sleep


class EmailClassifier:
    def __init__(self, gateway: ChatGateway,
                 config: ClassifierConfig | None = None):
        self.gateway = gateway
        self.config = config or ClassifierConfig()
        self._system = (
            "You classify borrower email replies for a loan servicing team.\n"
            "Definitions:\n"
            + "\n".join("  %s: %s" % (k, v) for k, v in LABEL_GUIDE.items())
            + "\n\n" + SCHEMA_HINT)

    def classify(self, body: str, subject: str = "") -> Classification:
        user = ("Subject: %s\n\nBody:\n%s" % (subject or "(none)", body)).strip()
        last: Classification | None = None

        for attempt in range(1, self.config.max_attempts + 1):
            try:
                raw = self.gateway.complete(self._system, user)
            except (TimeoutError, urllib.error.URLError) as e:
                last = Classification(None, 0.0, "", REASON_TIMEOUT,
                                      str(e)[:200], attempt)
                if attempt < self.config.max_attempts:
                    self.config.sleep(1.5 * attempt)
                    continue
                return last
            except Exception as e:
                return Classification(None, 0.0, "", REASON_TRANSPORT,
                                      "%s: %s" % (type(e).__name__, e), attempt)

            result = validate(raw, body)
            result.attempts = attempt

            if result.reason == REASON_OK:
                if result.confidence < self.config.min_confidence:
                    result.reason = "low_confidence"
                    result.intent = None
                return result

            last = result
            if result.reason not in self.config.retry_on:
                return result          # retrying will not fix a schema violation
            if attempt < self.config.max_attempts:
                self.config.sleep(1.0)

        return last or Classification(None, 0.0, "", REASON_TRANSPORT, "", 0)
