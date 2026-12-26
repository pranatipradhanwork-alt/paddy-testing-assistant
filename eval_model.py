"""Scores a model on the same questions before and after fine-tuning.

    python eval_model.py --model Qwen/Qwen2.5-1.5B-Instruct
    python eval_model.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter models/paddy-qlora

A right answer has exactly the accepted answer's numbers and mostly its words.
This is a strict automatic score. People must still grade a sample by hand.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import torch

from facts import DATA, NO_ANSWER, OUT_OF_SCOPE


def words(text):
    return re.findall(r"\d+(?:\.\d+)?|[a-z]+", text.lower())


def matches(answer, accepted):
    a, b = Counter(words(answer)), Counter(words(accepted))
    digits = lambda c: {w for w in c if w[0].isdigit()}
    overlap = sum((a & b).values())
    f1 = 2 * overlap / (sum(a.values()) + sum(b.values())) if a and b else 0
    return digits(a) == digits(b) and f1 >= 0.7


def is_refusal(answer):
    return answer.startswith((NO_ANSWER[:24], OUT_OF_SCOPE[:20]))


def grade(row, answer):
    """right, wrong, or unsure (sent the farmer to the officer when it could have answered)."""
    if row["kind"] != "answer":
        return "right" if is_refusal(answer) else "wrong"
    if is_refusal(answer):
        return "unsure"
    accepted = row.get("accepted") or [row["messages"][-1]["content"]]
    return "right" if any(matches(answer, a) for a in accepted) else "wrong"


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--sets", default="unseen,test")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--name")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32 if device == "cpu" else torch.float16)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.to(device).eval()

    report = {}
    for name in args.sets.split(","):
        rows = [json.loads(line) for line in (DATA / f"{name}.jsonl").open()]
        prompts = [r["messages"] if r["messages"][-1]["role"] == "user" else r["messages"][:-1] for r in rows]
        answers = []
        for i in range(0, len(rows), args.batch):
            texts = [tokenizer.apply_chat_template(p, add_generation_prompt=True, tokenize=False) for p in prompts[i:i + args.batch]]
            batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                out = model.generate(**batch, max_new_tokens=96, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            answers += [t.strip() for t in tokenizer.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)]
        grades = [grade(r, a) for r, a in zip(rows, answers)]
        report[name] = {
            "answerable": dict(Counter(g for r, g in zip(rows, grades) if r["kind"] == "answer")),
            "should_refuse": dict(Counter(g for r, g in zip(rows, grades) if r["kind"] != "answer")),
            "answers": [{"question": p[-1]["content"].split("Question: ")[-1], "answer": a, "grade": g}
                        for p, a, g in zip(prompts, answers, grades)]}
        print(name, {k: v for k, v in report[name].items() if k != "answers"}, flush=True)
    out = Path("reports")
    out.mkdir(exist_ok=True)
    label = args.name or ("tuned" if args.adapter else "base")
    (out / f"{label}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
