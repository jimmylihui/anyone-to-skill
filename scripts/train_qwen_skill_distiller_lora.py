#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def log(msg):
    print(msg, flush=True)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


class CausalCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id
    def __call__(self, features):
        input_ids=[torch.tensor(f['input_ids'], dtype=torch.long) for f in features]
        attention=[torch.tensor(f['attention_mask'], dtype=torch.long) for f in features]
        labels=[torch.tensor(f['labels'], dtype=torch.long) for f in features]
        return {
            'input_ids': pad_sequence(input_ids, batch_first=True, padding_value=self.pad_token_id),
            'attention_mask': pad_sequence(attention, batch_first=True, padding_value=0),
            'labels': pad_sequence(labels, batch_first=True, padding_value=-100),
        }


def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen3.5-4B')
    ap.add_argument('--train-jsonl', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--max-seq-length', type=int, default=8192)
    ap.add_argument('--epochs', type=float, default=30)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--grad-accum', type=int, default=4)
    ap.add_argument('--lora-r', type=int, default=32)
    ap.add_argument('--lora-alpha', type=int, default=64)
    args=ap.parse_args()

    log('[start] train_qwen_skill_distiller_lora')
    rows=read_jsonl(args.train_jsonl)
    log(f'[data] rows={len(rows)} model={args.model}')

    log('[load] tokenizer')
    tok=AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token=tok.eos_token

    def encode(r):
        prompt_messages=[
            {'role':'system','content':'You distill interview Q&A into concise SKILL.md files.'},
            {'role':'user','content':r['prompt']},
        ]
        full_messages=prompt_messages + [{'role':'assistant','content':r['completion']}]
        prompt_text=tok.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        full_text=tok.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
        prompt_ids=tok(prompt_text, add_special_tokens=False)['input_ids']
        full=tok(full_text, add_special_tokens=False, truncation=True, max_length=args.max_seq_length)
        input_ids=full['input_ids']
        labels=input_ids.copy()
        prompt_len=min(len(prompt_ids), len(labels))
        labels[:prompt_len]=[-100]*prompt_len
        return {'input_ids':input_ids, 'attention_mask':[1]*len(input_ids), 'labels':labels}

    log('[data] tokenize')
    ds=Dataset.from_list(rows).map(encode, remove_columns=list(rows[0].keys()))

    log('[load] model 4bit')
    bnb=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model=AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map='auto', trust_remote_code=True, local_files_only=True)
    model=prepare_model_for_kbit_training(model)
    model.config.use_cache=False
    peft_config=LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias='none',
        task_type='CAUSAL_LM',
        target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    )
    model=get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    targs=TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=1,
        save_strategy='epoch',
        save_total_limit=2,
        optim='paged_adamw_8bit',
        report_to=[],
        gradient_checkpointing=True,
        warmup_ratio=0.05,
        remove_unused_columns=False,
    )
    trainer=Trainer(model=model, args=targs, train_dataset=ds, data_collator=CausalCollator(tok.pad_token_id))
    log('[train] start')
    trainer.train()
    final=args.output_dir/'final'
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    log(json.dumps({'output':str(final), 'train_examples':len(rows)}, indent=2))

if __name__=='__main__':
    main()
