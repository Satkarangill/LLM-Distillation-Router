"""LoRA fine-tuning of the student model with Unsloth.

This is the only part of the project that needs a GPU, and it is designed to
run on a free Colab or Kaggle T4 rather than paid hardware. Nothing else in the
repo imports it, so the offline demo, the tests, and CI stay GPU-free.

Run on a free GPU:
    python -m llm_distillation_router.train.finetune

Config lives in config/train.yaml.
"""

from __future__ import annotations

import argparse
import json

from llm_distillation_router.config import load_train_config
from llm_distillation_router.paths import ROOT, TRAIN_JSONL


def _require_gpu() -> None:
    """Fail loudly and early rather than after a long download."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - GPU-only path
        raise SystemExit(
            "Fine-tuning needs the training extras. Uncomment the training block in "
            "requirements.txt, or run this in the Colab notebook (notebooks/train_colab.ipynb)."
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA GPU detected. This step is meant for a free Colab/Kaggle T4.\n"
            "The rest of the project runs fine on CPU without it."
        )


def load_dataset_for_sft():
    """Load the prepared conversational split as a Hugging Face dataset."""
    from datasets import Dataset

    if not TRAIN_JSONL.exists():
        raise SystemExit(
            "No training split found. Run `python -m llm_distillation_router.cli "
            "prepare-data` first."
        )

    rows = []
    with TRAIN_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    return Dataset.from_list([{"messages": r["messages"]} for r in rows])


def main() -> None:  # pragma: no cover - requires a GPU
    parser = argparse.ArgumentParser(description="LoRA fine-tune the student router.")
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs.")
    args = parser.parse_args()

    _require_gpu()
    cfg = load_train_config()

    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["base_model"],
        max_seq_length=cfg["max_seq_length"],
        load_in_4bit=cfg["load_in_4bit"],
    )

    lora = cfg["lora"]
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora["r"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"],
        use_gradient_checkpointing="unsloth",
        random_state=cfg["seed"],
    )

    sft = cfg["sft"]
    adapter_dir = ROOT / cfg["output"]["adapter_dir"]

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=load_dataset_for_sft(),
        args=SFTConfig(
            output_dir=str(adapter_dir),
            num_train_epochs=args.epochs or sft["epochs"],
            learning_rate=sft["learning_rate"],
            per_device_train_batch_size=sft["batch_size"],
            gradient_accumulation_steps=sft["gradient_accumulation_steps"],
            warmup_ratio=sft["warmup_ratio"],
            logging_steps=sft["logging_steps"],
            seed=cfg["seed"],
            report_to="none",
        ),
    )

    trainer.train()

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved LoRA adapter -> {adapter_dir}")

    # Merge and export to GGUF so the student can be served on CPU for $0.
    gguf_quant = cfg["output"]["gguf_quant"]
    merged_dir = ROOT / cfg["output"]["merged_dir"]
    try:
        model.save_pretrained_gguf(
            str(merged_dir), tokenizer, quantization_method=gguf_quant.lower()
        )
        print(f"Exported {gguf_quant} GGUF -> {merged_dir}")
        print("Copy the .gguf into artifacts/ and the API will pick it up automatically.")
    except Exception as exc:
        print(f"GGUF export failed ({exc}). The adapter is still saved and usable.")


if __name__ == "__main__":
    main()
