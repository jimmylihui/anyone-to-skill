#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-model', default='Qwen/Qwen3.5-4B')
    ap.add_argument('--adapter', type=Path, required=True)
    ap.add_argument('--input-jsonl', type=Path, required=True)
    ap.add_argument('--output-jsonl', type=Path, required=True)
    ap.add_argument('--max-new-tokens', type=int, default=3500)
    args=ap.parse_args()
    rows=read_jsonl(args.input_jsonl)
    tok=AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True, local_files_only=True)
    bnb=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model=AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=bnb, device_map='auto', trust_remote_code=True, local_files_only=True)
    model=PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    out=[]
    for i,r in enumerate(rows,1):
        messages=[
            {'role':'system','content':'You distill interview Q&A into concise SKILL.md files.'},
            {'role':'user','content':r['prompt']},
        ]
        text=tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs=tok(text, return_tensors='pt').to(model.device)
        with torch.no_grad():
            gen=model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None, top_p=None, pad_token_id=tok.eos_token_id)
        pred=tok.decode(gen[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        rec={k:r[k] for k in ['subject_id','target','train_qa_count','test_qa_count','oracle_skill_path'] if k in r}
        rec['generated_skill']=pred
        rec['oracle_skill']=r['completion']
        out.append(rec)
        args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        args.output_jsonl.write_text('\n'.join(json.dumps(x,ensure_ascii=False) for x in out)+'\n', encoding='utf-8')
        print(f'generated {i}/{len(rows)} {r.get("target")}', flush=True)

if __name__=='__main__':
    main()
