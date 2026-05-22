#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def read_jsonl(p): return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',default='Qwen/Qwen3.5-0.8B')
    ap.add_argument('--train-jsonl',type=Path,required=True)
    ap.add_argument('--val-jsonl',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--max-seq-length',type=int,default=1536)
    ap.add_argument('--epochs',type=float,default=1)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--batch-size',type=int,default=2)
    ap.add_argument('--grad-accum',type=int,default=8)
    ap.add_argument('--lora-r',type=int,default=8)
    ap.add_argument('--lora-alpha',type=int,default=16)
    ap.add_argument('--max-train',type=int,default=0)
    args=ap.parse_args()
    train=read_jsonl(args.train_jsonl); val=read_jsonl(args.val_jsonl)
    if args.max_train: train=train[:args.max_train]
    print(json.dumps({'stage':'data','train':len(train),'val':len(val),'model':args.model}),flush=True)
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    def enc(r):
        x=tok(r['prompt'],truncation=True,max_length=args.max_seq_length)
        x['labels']=0 if r['label']=='A' else 1
        return x
    train_ds=Dataset.from_list(train).map(enc,remove_columns=list(train[0].keys()))
    val_ds=Dataset.from_list(val).map(enc,remove_columns=list(val[0].keys()))
    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
    print(json.dumps({'stage':'load_cls_model_4bit'}),flush=True)
    model=AutoModelForSequenceClassification.from_pretrained(args.model,num_labels=2,quantization_config=bnb,device_map='auto',trust_remote_code=True,local_files_only=True)
    model.config.pad_token_id=tok.pad_token_id
    model=prepare_model_for_kbit_training(model)
    peft=LoraConfig(r=args.lora_r,lora_alpha=args.lora_alpha,lora_dropout=0.05,bias='none',task_type='SEQ_CLS',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])
    model=get_peft_model(model,peft); model.print_trainable_parameters()
    def metrics(eval_pred):
        logits,labels=eval_pred
        pred=np.argmax(logits,axis=-1)
        return {'accuracy':float((pred==labels).mean())}
    targs=TrainingArguments(output_dir=str(args.output_dir),num_train_epochs=args.epochs,per_device_train_batch_size=args.batch_size,per_device_eval_batch_size=args.batch_size,gradient_accumulation_steps=args.grad_accum,learning_rate=args.lr,bf16=True,logging_steps=5,eval_strategy='epoch',save_strategy='epoch',save_total_limit=2,optim='paged_adamw_8bit',report_to=[],gradient_checkpointing=True,warmup_ratio=0.03,remove_unused_columns=False)
    trainer=Trainer(model=model,args=targs,train_dataset=train_ds,eval_dataset=val_ds,processing_class=tok,compute_metrics=metrics)
    print(json.dumps({'stage':'train_start'}),flush=True)
    trainer.train()
    final=args.output_dir/'final'; trainer.save_model(str(final)); tok.save_pretrained(str(final))
    print(json.dumps({'stage':'done','output':str(final)},indent=2),flush=True)
if __name__=='__main__': main()
