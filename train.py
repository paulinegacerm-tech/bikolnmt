"""Fine-tune NLLB-200-distilled-600M with LoRA on the Viga/Baras <-> English corpus."""
import argparse
import json
import os
import random

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          EarlyStoppingCallback, Seq2SeqTrainer, Seq2SeqTrainingArguments)

from common import BASE_MODEL, DIRECTIONS, build_pairs, check_no_leakage, load_corpus


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="group_3_Bikol_NMT_Corpus.xlsx")
    p.add_argument("--out", default="bikol_lora_adapter")
    p.add_argument("--directions", nargs="+", default=list(DIRECTIONS))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--max_len", type=int, default=64)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    a = parse()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)

    df = load_corpus(a.corpus)
    check_no_leakage(df)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)

    def encode(rows):
        feats = []
        for r in rows:
            tok.src_lang, tok.tgt_lang = r["src_code"], r["tgt_code"]
            e = tok(r["src"], text_target=r["tgt"], max_length=a.max_len, truncation=True)
            feats.append({"input_ids": e["input_ids"], "attention_mask": e["attention_mask"], "labels": e["labels"]})
        return Dataset.from_list(feats)

    train_ds = encode(build_pairs(df, "Train", a.directions))
    val_ds = encode(build_pairs(df, "Validation", a.directions))
    print(f"train examples: {len(train_ds)} | validation examples: {len(val_ds)}")

    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL)
    cfg = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout,
                     target_modules=["q_proj", "v_proj"], bias="none")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.config.use_cache = False

    args = Seq2SeqTrainingArguments(
        output_dir="checkpoints", num_train_epochs=a.epochs, learning_rate=a.lr, optim="adamw_torch",
        lr_scheduler_type="linear", weight_decay=0.01,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch * 2,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_strategy="epoch", fp16=torch.cuda.is_available(), label_names=["labels"],
        report_to="none", seed=a.seed,
    )
    trainer = Seq2SeqTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=a.patience)],
    )
    trainer.train()

    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out)  # LoRA adapter only (~10-50 MB)
    with open(os.path.join(a.out, "training_log.json"), "w") as f:
        json.dump({"args": vars(a), "log_history": trainer.state.log_history}, f, indent=2)
    print("Saved adapter to", a.out)


if __name__ == "__main__":
    main()
