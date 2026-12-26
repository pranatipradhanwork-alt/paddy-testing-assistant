"""Writes notebooks/finetune.ipynb with the project files packed inside it.

Packing them avoids uploads, which are unreliable when VS Code uses a Colab GPU.
Run it again whenever the facts or the training code change.
"""
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent
FILES = ["facts.py", "train.py", "eval_model.py", "data/facts.yaml", "data/out_of_scope.yaml",
         "data/train.jsonl", "data/val.jsonl", "data/unseen.jsonl", "data/test.jsonl"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def main():
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(ROOT / name, name)
    blob = base64.b64encode(packed.getvalue()).decode()
    cells = [
        md("# Fine-tune the paddy testing model with QLoRA\n\nNeeds a **T4 GPU** from Colab. Run the cells from top "
           "to bottom.\n\nThe base model is scored first, then trained, then scored again on the same questions. "
           "That comparison is the result of the project."),
        code("import torch\nassert torch.cuda.is_available(), 'Choose a T4 GPU first'\n"
             "print(torch.cuda.get_device_name(0))\n%pip install -q -U peft bitsandbytes accelerate pyyaml"),
        md("The next cell unpacks the project files, so there is nothing to upload."),
        code("import base64, io, os, zipfile\n"
             f"PACKED = '{blob}'\n"
             "os.makedirs('/content/paddy', exist_ok=True)\n"
             "zipfile.ZipFile(io.BytesIO(base64.b64decode(PACKED))).extractall('/content/paddy')\n"
             "os.chdir('/content/paddy')\nprint(os.listdir('.'))"),
        md("**Before:** score the base model."),
        code("MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'\n!python eval_model.py --model {MODEL} --name base"),
        md("**Train.** The model is loaded in 4 bits and only the small LoRA layers learn."),
        code("!python train.py --model {MODEL} --epochs 3 --out models/paddy-qlora"),
        md("**After:** score the fine-tuned model on the same questions."),
        code("!python eval_model.py --model {MODEL} --adapter models/paddy-qlora --name tuned"),
        code("import json\nfor name in ('base', 'tuned'):\n    report = json.load(open(f'reports/{name}.json'))\n"
             "    for part, r in report.items():\n        print(name, part, r['answerable'], r['should_refuse'])\n\n"
             "for a in json.load(open('reports/tuned.json'))['test']['answers']:\n    if a['grade'] != 'right':\n"
             "        print(a['grade'], '|', a['question'], '->', a['answer'])"),
        md("**Save the result.** If no download starts (it may not in VS Code), get "
           "`/content/paddy-result.zip` from the Colab files panel. The server is temporary, so do this before closing."),
        code("!zip -qr /content/paddy-result.zip models/paddy-qlora reports && ls -lh /content/paddy-result.zip\n"
             "try:\n    from google.colab import files\n    files.download('/content/paddy-result.zip')\n"
             "except Exception as error:\n    print('Use the files panel:', error)"),
    ]
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 0, "metadata": {
        "accelerator": "GPU", "colab": {"gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"}}}
    out = ROOT / "notebooks" / "finetune.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(notebook, indent=1))
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
