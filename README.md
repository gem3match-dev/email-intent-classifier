# Email intent classifier: structured output, and what happens when the model misbehaves

Trial item three of a contractor brief: "one LLM call classifying a borrower email reply with
structured output". The brief asked specifically for "structured outputs, evals, failure modes - not
side-project tier", so the failure handling is the substance here, not the happy path.

## The eval, as measured

```
20 hand-labelled borrower emails, one call each, local model, temperature 0

answered              18
abstained              2   (10%)
correct               17
accuracy on answered  94%  (17/18)
accuracy overall      85%  (17/20)
wrong AND >=0.8 conf   1   <- the cell that matters
wall time            4.2s per case
```

Twenty cases is not a benchmark. It is enough to show the model is usable and that abstention actually
fires. Every case, its label, its confidence and the raw model response are in `eval_results.json`.

## The error it found, and why it is a defect in my taxonomy

```
"Nobody told me about the rate change, I want an explanation."
model: question, conf 0.95     ground truth: dispute
```

My label guide defines `question` as *"asks for information and does neither of the above"* - a
residual category. This email contests the rate change **and** asks for an explanation, so it fits two
labels and the residual one wins because it is checked last.

That is a design flaw, not a model failure. The fix is one of:

- make `question` explicitly subordinate: "asks for information without contesting anything"
- or make labels non-exclusive and add a primary-intent rule

I have left it documented rather than quietly editing the guide and re-running for a better number. An
eval tuned until it looks good produces confidence without information. Resolving this is a question
for the client, because it changes which queue those emails land in.

## Failure modes, each with a typed reason

The classifier never invents a label to keep a pipeline moving. Every failure returns `intent=None` plus
a reason, and the caller has to handle it:

```
not_json              no object found in the response (after fence/prose extraction)
wrong_shape           missing key, wrong type, or confidence outside 0..1
unknown_label         a label outside the taxonomy - NOT coerced to the nearest one
evidence_not_in_body  the model quoted something that is not in the email
refused               the model declined
empty_response        nothing came back
timeout               bounded retries, then give up
transport_error       the call itself failed
low_confidence        below threshold, so abstain rather than route
```

Two decisions worth stating:

**A hallucinated label is treated as a failure, not mapped to a near-miss.** Coercing `angry_customer`
to `dispute` would produce a plausible dashboard and a wrong queue. The abstraction is worth more than
the throughput.

**Evidence must be grounded.** If the model quotes something, the quote has to appear in the email. A
fabricated quote is the clearest signal that the label was produced to satisfy the request, and it is
cheap to check.

## Retry policy, and why it is not uniform

```
bad JSON, timeout, transport   -> retried once, because these are transient or repairable
schema violation, unknown label -> not retried, because the model already followed the
                                   instruction and will follow it again
```

## Run it

```
python3 test_classify.py     # 18 tests, no model needed, all canned failures
python3 eval_classify.py     # requires the local gateway on :18899
```

The tests use a fake gateway so each failure mode can be reproduced exactly. A real model cannot be
made to return malformed JSON on demand, which is why the test suite does not depend on one.

## What is not here

No prompt-tuning to chase accuracy. No multi-label handling. No confidence calibration - the numbers
the model returns are not probabilities and are treated as a threshold signal, nothing more. Each of
those would be the next conversation, not something to assume.

---

Written by Chengjiao Long - longjiao1986@vip.qq.com
