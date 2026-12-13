"""Stage 13, task 3: compare the LLM judge with your own grading on 20 cases.

1. python eval/judge_agreement.py export stage10
   -> writes eval/hand_grades.csv with 20 answers and the judge's verdict.
2. Open the CSV and fill the column `my_grade` with 1 (correct) or 0 (wrong) for every row.
   Grade from the reference yourself before you look at judge_correct.
3. python eval/judge_agreement.py score
   -> prints agreement and where you and the judge disagree.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "eval" / "hand_grades.csv"
FIELDS = ["id", "input", "reference", "answer", "my_grade", "judge_correct", "judge_reason"]


def export(version, n=20):
    result = json.load(open(ROOT / "eval" / f"results_{version}.json"))
    refs = {json.loads(l)["id"]: json.loads(l)["reference"]
            for l in open(ROOT / "eval" / "testset.jsonl") if l.strip()}
    rows = result["per_run"][0]["rows"]
    step = max(1, len(rows) // n)               # spread the 20 cases over all routes
    picked = rows[::step][:n]
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in picked:
            w.writerow({"id": r["id"], "input": r["input"], "reference": refs[r["id"]],
                        "answer": r["answer"], "my_grade": "",
                        "judge_correct": int(r["correct"]), "judge_reason": r["judge_reason"]})
    print(f"Wrote {len(picked)} cases to {CSV}. Fill in my_grade (1/0), then run: score")


def score():
    rows = [r for r in csv.DictReader(open(CSV)) if r["my_grade"].strip() in {"0", "1"}]
    if not rows:
        sys.exit("No graded rows yet: fill the my_grade column with 1 or 0.")
    agree = [r for r in rows if r["my_grade"].strip() == r["judge_correct"]]
    both = lambda h, j: sum(r["my_grade"].strip() == h and r["judge_correct"] == j for r in rows)
    print(f"graded: {len(rows)}   agreement: {len(agree)}/{len(rows)} = {len(agree) / len(rows):.0%}")
    print(f"judge too lenient (you 0, judge 1): {both('0', '1')}")
    print(f"judge too strict  (you 1, judge 0): {both('1', '0')}")
    for r in rows:
        if r["my_grade"].strip() != r["judge_correct"]:
            print(f"  {r['id']}: you {r['my_grade']}, judge {r['judge_correct']} - {r['judge_reason'][:120]}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "export":
        export(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] == "score":
        score()
    else:
        sys.exit(__doc__)
