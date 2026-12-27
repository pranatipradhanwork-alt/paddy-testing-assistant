"""Writes the final answer from the facts that search found.

With PADDY_MODEL set to the fine-tuned adapter folder, our own model writes the
answer. Without it, the best fact is returned word for word.
"""
import os
import re
import threading
from functools import lru_cache

from facts import NO_ANSWER, OUT_OF_SCOPE, build_messages
from tracing import step


ONE_AT_A_TIME = threading.Lock()


def numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def is_safe(answer, facts):
    """Reject an empty answer, or one with a number that is not in the sources."""
    if answer in (NO_ANSWER, OUT_OF_SCOPE):
        return True
    return bool(answer) and numbers(answer) <= numbers(" ".join(f["answer"] for f in facts))


def source_of(answer, facts):
    """The fact that shares the most words with the answer, so the right source is shown."""
    words = lambda text: set(re.findall(r"[a-z0-9.]+", text.lower()))
    return max(facts, key=lambda f: len(words(answer) & words(f["answer"])) / len(words(answer) | words(f["answer"])))


@lru_cache(maxsize=1)
def load_model(path):
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = os.getenv("PADDY_DEVICE") or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float32 if device == "cpu" else torch.float16
    base = PeftConfig.from_pretrained(path).base_model_name_or_path
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(model, path, torch_device=device)
    model = model.merge_and_unload().eval()  # one set of weights is faster than base + adapter
    return model, AutoTokenizer.from_pretrained(path)


def generate(question, facts, path):
    with ONE_AT_A_TIME:  # two answers at once would slow each other down
        return _generate(question, facts, path)


def _generate(question, facts, path):
    model, tokenizer = load_model(path)
    inputs = tokenizer.apply_chat_template(
        build_messages(question, facts), add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    output = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def write_answer(question, facts):
    """Return (answer, who wrote it)."""
    path = os.getenv("PADDY_MODEL")
    if path:
        with step("Write the answer", "Our fine-tuned Qwen2.5-1.5B"):
            answer = generate(question, facts, path)
        with step("Number check") as s:
            safe = is_safe(answer, facts)
            s["detail"] = ("The model was not sure, so it sends the person to the officer" if answer in (NO_ANSWER, OUT_OF_SCOPE)
                           else "Every number is in the facts found" if safe
                           else "A number was not in the facts, so the fact itself is shown")
        if safe:
            return answer, "fine-tuned model"
    else:
        with step("Write the answer", "The best fact, word for word"):
            pass
    return facts[0]["answer"], "source text"
