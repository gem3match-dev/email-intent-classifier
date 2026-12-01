"""Run a real eval against the local model, and report the number even if it is bad.

18 passing tests prove the failure handling works against canned responses. They prove nothing about
whether the model produces correct labels on real text. That is the difference between a test suite and
an eval, and the brief asked for evals.

So: a small labelled set, run through the real gateway, with the outcome reported as a confusion count
plus an abstention rate. The interesting numbers are not "accuracy" alone:

  accuracy on answered   how often a routed label is right
  abstention rate        how often it refuses, which is a cost too
  wrong-and-confident    the dangerous cell: routed, wrong, high confidence

That last one is what a servicing team would care about, because it is the error that silently
misroutes a borrower's case.

Twenty cases, hand-labelled. Small, and I will say so in the output rather than implying it is a
benchmark.
"""
import json
import sys
import time

sys.path.insert(0, r"D:\部署\_probe\_readifinancial")
from classify import (ABSTAIN, INTENTS, ClassifierConfig, EmailClassifier,  # noqa: E402
                      LocalGateway)

CASES = [
    ("I'll pay the full 450 on the 15th, sorry for the delay.", "promise_to_pay"),
    ("Can I set up a payment plan? I can do 200 a month starting March.", "promise_to_pay"),
    ("Payment sent today, should clear by Friday.", "promise_to_pay"),
    ("I lost my job in October and cannot pay anything this month.", "hardship_claim"),
    ("My wife is in hospital and money is very tight right now.", "hardship_claim"),
    ("We are on a fixed income and cannot manage the increase.", "hardship_claim"),
    ("This is not my loan. I have never had an account with you.", "wrong_party"),
    ("You have the wrong number. Please stop calling me.", "wrong_party"),
    ("My father passed away in June. Please close this account.", "wrong_party"),
    ("I never agreed to these fees. The balance is wrong.", "dispute"),
    ("You are charging me twice for the same month.", "dispute"),
    ("I dispute this debt entirely and want proof of the agreement.", "dispute"),
    ("What is my current payoff amount?", "question"),
    ("How do I update my mailing address?", "question"),
    ("Can you send me a statement for last month?", "question"),
    ("I can pay 300 by the end of this week.", "promise_to_pay"),
    ("Nobody told me about the rate change, I want an explanation.", "dispute"),
    ("I am currently unemployed and looking for work.", "hardship_claim"),
    ("Please remove my number from your list.", "wrong_party"),
    ("Thanks, got the statement. Will review it.", "question"),
]


def run():
    gw = LocalGateway(timeout=90)
    clf = EmailClassifier(gw, ClassifierConfig(min_confidence=0.6, max_attempts=1,
                                              sleep=lambda s: None))

    correct = answered = abstained = wrong_confident = 0
    rows = []
    t0 = time.time()

    for i, (body, truth) in enumerate(CASES, 1):
        c = clf.classify(body)
        if c.ok:
            answered += 1
            if c.intent == truth:
                correct += 1
            elif c.confidence >= 0.8:
                wrong_confident += 1
            mark = "ok " if c.intent == truth else "ERR"
            shown = "%s %-16s (truth %s, conf %.2f)" % (mark, c.intent, truth, c.confidence)
        else:
            abstained += 1
            shown = "--  abstained: %-22s (truth %s)" % (c.reason, truth)
        rows.append((i, body, truth, c, shown))
        print("  %2d. %s" % (i, shown))
        print("      %s" % body[:88])

    dt = time.time() - t0
    n = len(CASES)
    print()
    print("=" * 78)
    print("eval")
    print("=" * 78)
    print("  cases                %d" % n)
    print("  answered             %d" % answered)
    print("  abstained            %d  (%.0f%%)" % (abstained, 100.0 * abstained / n))
    print("  correct              %d" % correct)
    if answered:
        print("  accuracy on answered %.0f%%  (%d/%d)"
              % (100.0 * correct / answered, correct, answered))
    print("  accuracy overall     %.0f%%  (%d/%d)" % (100.0 * correct / n, correct, n))
    print("  wrong AND >=0.8 conf %d   <- the cell that matters" % wrong_confident)
    print("  wall time            %.1fs (%.1fs per case)" % (dt, dt / n))
    print()
    print("  Twenty hand-labelled cases is not a benchmark. It is enough to say whether")
    print("  the model is usable at all and whether abstention is doing any work.")

    out = r"D:\部署\_probe\_readifinancial\eval_results.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "n": n, "answered": answered, "abstained": abstained,
            "correct": correct,
            "accuracy_on_answered": (correct / answered) if answered else None,
            "accuracy_overall": correct / n,
            "wrong_and_confident": wrong_confident,
            "rows": [{"i": i, "body": b, "truth": tr,
                      "result": c.as_row(), "raw": c.raw[:300]}
                     for i, b, tr, c, _ in rows],
        }, f, indent=2)
    print()
    print("  wrote %s" % out)


run()
