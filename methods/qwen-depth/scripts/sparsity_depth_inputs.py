import gzip
import hashlib
import json

def load_samples(inputs,tok):
    pinned=json.loads((inputs/'inputs.json').read_text())
    result={};seen=set()
    for split in ('test','fit','confirm'):
        path=inputs/(split+'.jsonl.gz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==pinned[split]
        with gzip.open(path,'rt') as f:rows=[json.loads(s) for s in f]
        if split=='test':
            seen.update(h for row in rows for h in row['fewshot_sha256'])
            assert len(seen)==8
        hashes={r['document_sha256'] for r in rows}
        assert len(rows)==len(hashes)==(1319 if split=='test' else 64) and not hashes&seen
        seen.update(hashes)
        for r in rows:
            ids=tok.encode(r['prompt'],add_special_tokens=False)
            if split=='test':assert ids==r['prompt_ids']
            r['prompt_ids']=ids
        result[split]=rows
    return result
