"""Дообучение Qwen/Qwen3.5-0.8B на data/sft/*.jsonl (scripts/build_sft_dataset.py).

Режимы:
  --mode full  (по умолчанию) — полное SFT: веса fp32 + autocast fp16 (T4 не умеет bf16),
               8-битный AdamW (bitsandbytes), gradient checkpointing; vision-часть заморожена.
  --mode lora  — LoRA r=64 на все линейные слои текстовой модели (если не хватает памяти).

Loss считается только по токенам ответа ассистента (+ <|im_end|>). Промпт строится тем же
chat-шаблоном с enable_thinking=False, что использует llama-server в проде, а ответ
приклеивается токенами после него — ровно как при генерации.

2×T4:  torchrun --nproc_per_node=2 kaggle/train_sft.py --out /kaggle/working/merged
Проверка на CPU/Mac: python kaggle/train_sft.py --mode lora --max_steps 2 --limit 16 --cpu
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "Qwen/Qwen3.5-0.8B"
AUX_FILES = ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja",
             "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt")


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return rows[:limit] if limit else rows


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_len: int):
        self.items = []
        end = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
        dropped = 0
        for r in rows:
            prompt = tokenizer.apply_chat_template(r["messages"], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            p_ids = tokenizer.encode(prompt, add_special_tokens=False)
            t_ids = tokenizer.encode(r["target"], add_special_tokens=False) + end
            if len(p_ids) + len(t_ids) > max_len:
                dropped += 1
                continue
            self.items.append((p_ids + t_ids, [-100] * len(p_ids) + t_ids))
        lens = sorted(len(x[0]) for x in self.items)
        print(f"примеров: {len(self.items)} (длиннее {max_len} отброшено: {dropped}); "
              f"длина медиана {lens[len(lens) // 2]}, max {lens[-1]}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id: int):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), n), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def make_trainer_cls(base):
    """Trainer, который считает logits только там, где есть метка.

    Словарь Qwen3.5 ~248k: полные logits fp32 для батча 4×850 занимают ~3.4 ГБ (+ копии в
    cross_entropy) — это и давало OOM на T4. Ответ — ~150 последних токенов, поэтому проецируем
    в словарь только позиции, предсказывающие токены ответа (logits_to_keep = 1D индексы)."""

    class SFTTrainer(base):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            shift = labels[:, 1:]
            keep = (shift != -100).any(0).nonzero().squeeze(-1)
            out = model(**inputs, logits_to_keep=keep)
            logits = out.logits
            tgt = shift[:, keep]
            loss = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
            return (loss, out) if return_outputs else loss

    return SFTTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--data", default=str(ROOT / "data" / "sft"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "merged"))
    ap.add_argument("--mode", choices=["full", "lora"], default="full")
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=None, help="по умолчанию 1e-5 (full) / 2e-4 (lora)")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1536)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cpu", action="store_true", help="локальная проверка без GPU")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from transformers import (AutoModelForImageTextToText, AutoTokenizer, Trainer,
                              TrainingArguments, set_seed)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Тот же класс, что у опубликованной модели, — чтобы convert_hf_to_gguf.py принял результат
    # так же, как базовые веса в workflow организатора.
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float32)
    model.config.use_cache = False

    if args.mode == "lora":
        # в образе Kaggle старый torchao (0.10), peft падает при его проверке — он нам не нужен
        import peft.import_utils as _iu
        _iu.is_torchao_available = lambda: False
        try:
            import peft.tuners.lora.torchao as _ta
            _ta.is_torchao_available = lambda: False
        except Exception:
            pass
        from peft import LoraConfig, get_peft_model
        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                   "in_proj_qkvz", "in_proj_ba", "in_proj_qkv", "in_proj_z", "in_proj_b",
                   "in_proj_a", "out_proj"]
        present = {n.split(".")[-1] for n, m in model.named_modules()
                   if isinstance(m, torch.nn.Linear) and "visual" not in n}
        cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r, lora_dropout=0.05,
                         target_modules=[t for t in targets if t in present],
                         exclude_modules=r".*visual.*", task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    else:
        for name, p in model.named_parameters():
            # учим только текстовую часть; эмбеддинги (248k×1024, связаны с lm_head) заморожены:
            # их fp32-градиенты + AdamW + буферы DDP — лишние ~2.5 ГБ, на T4 это OOM
            p.requires_grad = "visual" not in name and "embed_tokens" not in name and "lm_head" not in name
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"обучаемых параметров: {n_train / 1e6:.0f} M")

    train = SFTDataset(load_jsonl(Path(args.data) / "train.jsonl", args.limit), tokenizer, args.max_len)
    val_path = Path(args.data) / "val.jsonl"
    val = SFTDataset(load_jsonl(val_path, args.limit), tokenizer, args.max_len) if val_path.exists() else None

    try:
        import bitsandbytes  # noqa: F401
        optim = "adamw_bnb_8bit" if args.mode == "full" and not args.cpu else "adamw_torch"
    except ImportError:
        optim = "adafactor" if args.mode == "full" else "adamw_torch"

    # набор аргументов TrainingArguments меняется между версиями transformers: передаём только известные
    import inspect
    known = set(inspect.signature(TrainingArguments.__init__).parameters)
    targs_kw = dict(
        output_dir=str(Path(args.out).parent / "checkpoints"),
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr or (1e-5 if args.mode == "full" else 2e-4),
        lr_scheduler_type="cosine", warmup_ratio=0.03, warmup_steps=20, weight_decay=0.0,
        fp16=not args.cpu and torch.cuda.is_available(), bf16=False,
        gradient_checkpointing=not args.cpu,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=optim, logging_steps=10, save_strategy="no",
        eval_strategy="epoch" if val is not None and args.max_steps < 0 else "no",
        report_to=[], seed=args.seed, remove_unused_columns=False,
        ddp_find_unused_parameters=False, dataloader_num_workers=2 if not args.cpu else 0,
        use_cpu=args.cpu,
    )
    if "warmup_ratio" in known:
        targs_kw.pop("warmup_steps")
    skipped = [k for k in targs_kw if k not in known]
    if skipped:
        print("пропущены аргументы, которых нет в этой версии transformers:", skipped)
    targs = TrainingArguments(**{k: v for k, v in targs_kw.items() if k in known})
    trainer = make_trainer_cls(Trainer)(model=model, args=targs, train_dataset=train, eval_dataset=val,
                      data_collator=partial(collate, pad_id=pad_id))
    trainer.model_accepts_loss_kwargs = False  # loss — среднее по батчу, делим на grad_accum сами
    trainer.train()

    if trainer.is_world_process_zero():
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        final = trainer.model
        if args.mode == "lora":
            final = final.merge_and_unload()
        final.config.use_cache = True
        final.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
        tokenizer.save_pretrained(out)
        # файлы процессора нужны convert_hf_to_gguf.py так же, как у оригинального снапшота
        from huggingface_hub import snapshot_download
        src = Path(args.model) if Path(args.model).exists() else Path(snapshot_download(args.model))
        for name in AUX_FILES:
            if (src / name).exists() and not (out / name).exists():
                shutil.copy(src / name, out / name)
        print(f"модель сохранена: {out}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
