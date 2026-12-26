"""QLoRA fine-tuning. On a CUDA GPU the base model is loaded in 4 bits.

On a Mac or CPU there is no 4-bit support, so it falls back to plain LoRA,
which is only meant for a small trial model.
"""
import argparse
import json

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainerCallback, TrainingArguments, set_seed)

from facts import DATA


def load_rows(name):
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").open()]


def encode(row, tokenizer):
    """Only the answer counts in the loss; the prompt is masked with -100."""
    prompt = tokenizer.apply_chat_template(row["messages"][:-1], add_generation_prompt=True, tokenize=False)
    answer = row["messages"][-1]["content"] + tokenizer.eos_token
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def collate(batch, pad):
    width = max(len(b["input_ids"]) for b in batch)
    fill = lambda values, value: values + [value] * (width - len(values))
    return {
        "input_ids": torch.tensor([fill(b["input_ids"], pad) for b in batch]),
        "attention_mask": torch.tensor([fill([1] * len(b["input_ids"]), 0) for b in batch]),
        "labels": torch.tensor([fill(b["labels"], -100) for b in batch]),
    }


class PrintLoss(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        shown = {k: round(v, 4) for k, v in (logs or {}).items() if k in ("loss", "eval_loss")}
        if shown:
            print(f"step {state.global_step}/{state.max_steps} {shown}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", default="models/paddy-qlora")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--steps", type=int, default=-1, help="stop early; used for a quick trial")
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()
    set_seed(7)

    cuda = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if cuda:
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        compute = torch.bfloat16 if bf16 else torch.float16
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map={"": 0}, dtype=compute,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute))
        model = prepare_model_for_kbit_training(model)
    else:
        bf16 = False
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()  # both save memory on a small machine
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()

    train, val = ([encode(r, tokenizer) for r in load_rows(n)] for n in ("train", "val"))
    trainer = Trainer(
        model=model, train_dataset=train, eval_dataset=val,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
        callbacks=[PrintLoss()],
        args=TrainingArguments(
            output_dir=f"{args.out}-checkpoints", num_train_epochs=args.epochs, max_steps=args.steps, learning_rate=args.lr,
            per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
            warmup_steps=10, logging_steps=10, eval_strategy="no" if args.steps > 0 else "epoch", save_strategy="no",
            bf16=cuda and bf16, fp16=cuda and not bf16, remove_unused_columns=False, dataloader_pin_memory=cuda,
            report_to="none", disable_tqdm=True, seed=7))
    trainer.train()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
