from pathlib import Path
import pyarrow.parquet as pq
import json, subprocess, random, hashlib, gzip
from collections import Counter
root=Path('results/planner--math-adaptation-v1'); parent=Path('results/analysis--teal-gsm8k-v1/runs/qwen')
read=lambda p:json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
parts=read(parent/'partitions.json'); forbidden=set().union(*parts.values())
records=[]
for r in pq.read_table('/private/tmp/nt-qwen-math50/train.parquet').to_pylist():
 q=r['question'];h=hashlib.sha256(json.dumps(q,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
 if h in forbidden: continue
 forbidden.add(h)
 records.append(dict(hash=h,prompt='Question: '+q+'\nAnswer:',answer=' '+r['answer']+'\n'))
random.Random(20261203).shuffle(records)
script="""from tokenizers import Tokenizer
from pathlib import Path
import json,sys
items=json.load(sys.stdin); output={}
for key,name in [('qwen','Qwen--Qwen3-1.7B-Base'),('smollm3','HuggingFaceTB--SmolLM3-3B-Base')]:
 tok=Tokenizer.from_file(str(next((Path.home()/'.cache/huggingface/hub'/('models--'+name)).glob('snapshots/*/tokenizer.json'))))
 enc=tok.encode_batch([r['prompt']+r['answer'] for r in items],add_special_tokens=False)
 output[key]=[dict(ids=e.ids,first=next(j for j,(a,b) in enumerate(e.offsets) if b>len(r['prompt']))-1) for e,r in zip(enc,items)]
print(json.dumps(output))"""
both=json.loads(subprocess.run([str(Path.home()/'.venvs/pathpred-tests/bin/python'),'-c',script],input=json.dumps(records),capture_output=True,text=True,check=True).stdout)
eligible=[i for i in range(len(records)) if all(0<ls[i]['first']<len(ls[i]['ids'])-1 and len(ls[i]['ids'])<=512 for ls in both.values())]
train,dev=eligible[:6000],eligible[6000:6512]
assert len(dev)==512
write(root/'split.json',dict(train=[records[i]['hash'] for i in train],development=[records[i]['hash'] for i in dev],excluded=parts,seed=20261203,source_revision='740312add88f781978c0658806c59bc2815b9866'))
for model,ls in both.items():
 rows=[dict(doc=records[i]['hash'],**ls[i]) for i in train]
 (root/(model+'-math.jsonl.gz')).write_bytes(gzip.compress(('\n'.join(map(json.dumps,rows))+'\n').encode(),mtime=0))
 write(root/(model+'-counts.json'),dict(examples=len(rows),input_tokens=sum(len(r['ids']) for r in rows),supervised_positions=sum(len(r['ids'])-1-r['first'] for r in rows)))
 print(model,read(root/(model+'-counts.json')))
