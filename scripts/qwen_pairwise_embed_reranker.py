#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,re
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def read_jsonl(p): return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',default='Qwen/Qwen3.5-0.8B')
    ap.add_argument('--train-jsonl',type=Path,required=True)
    ap.add_argument('--val-jsonl',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--max-seq-length',type=int,default=1024)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--max-train',type=int,default=0)
    args=ap.parse_args(); args.out_dir.mkdir(parents=True,exist_ok=True)
    train=read_jsonl(args.train_jsonl); val=read_jsonl(args.val_jsonl)
    if args.max_train: train=train[:args.max_train]
    rows=train+val
    print(json.dumps({'train':len(train),'val':len(val),'total':len(rows)}),flush=True)
    tok=AutoTokenizer.from_pretrained(args.model,trust_remote_code=True,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
    model=AutoModel.from_pretrained(args.model,quantization_config=bnb,device_map='auto',trust_remote_code=True,local_files_only=True)
    model.eval()
    embs=[]
    with torch.no_grad():
        for i in tqdm(range(0,len(rows),args.batch_size)):
            batch=rows[i:i+args.batch_size]
            enc=tok([r['prompt'] for r in batch],return_tensors='pt',padding=True,truncation=True,max_length=args.max_seq_length)
            enc={k:v.to(model.device) for k,v in enc.items()}
            out=model(**enc,output_hidden_states=False)
            h=out.last_hidden_state
            mask=enc['attention_mask'].unsqueeze(-1)
            pooled=(h*mask).sum(dim=1)/mask.sum(dim=1).clamp_min(1)
            embs.append(pooled.float().cpu().numpy())
    X=np.concatenate(embs,axis=0); y=np.array([0 if r['label']=='A' else 1 for r in rows])
    Xtr,Xv=X[:len(train)],X[len(train):]; ytr,yv=y[:len(train)],y[len(train):]
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,C=1.0,class_weight='balanced'))
    clf.fit(Xtr,ytr); pred=clf.predict(Xv); acc=accuracy_score(yv,pred)
    np.save(args.out_dir/'train_val_embeddings.npy',X); (args.out_dir/'labels.json').write_text(json.dumps({'y':y.tolist(),'train_n':len(train),'val_n':len(val)}))
    import joblib; joblib.dump(clf,args.out_dir/'qwen_embedding_logreg.joblib')
    print(json.dumps({'val_accuracy':acc,'output':str(args.out_dir)},indent=2),flush=True)
if __name__=='__main__': main()
