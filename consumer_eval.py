"""Release evaluation using labelled, held-out PHONE recordings.

python consumer_eval.py benchmark/manifest.json --output artifacts/recognition-report.json
Manifest entries: path, split (reference/calibration/heldout), actor_id,
character_id, language, negative_category. Negatives have null actor/character.
No calibration or reference clip contributes to the held-out release metrics.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

CATEGORIES={'unfamiliar','english_dub','silence','music','noise'}

def validate_manifest(manifest,root):
    seen={}; counts=Counter()
    for item in manifest['clips']:
        path=(root/item['path']).resolve()
        if not path.is_relative_to(root.resolve()): raise ValueError('Clip path escapes benchmark directory')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen: raise ValueError(f'Duplicate audio across benchmark entries: {item["path"]}')
        seen[digest]=item['split']
        if item['split'] not in {'reference','calibration','heldout'}: raise ValueError('Invalid split')
        if item['split']=='heldout' and item.get('character_id') is not None:
            if item.get('language')!='ja': raise ValueError('Supported positives must be Japanese')
            if item.get('actor_id') is None: raise ValueError('Positive needs actor and character labels')
            counts[item['character_id']]+=1
    return counts

def metrics(records,advertised_characters):
    positives=[r for r in records if r['expected_character'] is not None]
    negatives=[r for r in records if r['expected_character'] is None]
    strong=[r for r in records if r['level']=='confident']
    def ratio(n,d): return n/d if d else None
    counts=Counter(r['expected_character'] for r in positives)
    actor_accuracy=ratio(sum(r['actor_correct'] for r in positives),len(positives))
    character_accuracy=ratio(sum(r['character_correct'] for r in positives),len(positives))
    joint_accuracy=ratio(sum(r['actor_correct'] and r['character_correct'] for r in positives),len(positives))
    precision=ratio(sum(r['actor_correct'] and r['character_correct'] for r in strong),len(strong))
    false_positive=ratio(sum(r['level']=='confident' for r in negatives),len(negatives))
    elapsed=sorted(r['seconds'] for r in records)
    p95=elapsed[max(0,__import__('math').ceil(len(elapsed)*.95)-1)] if elapsed else None
    categories={r.get('negative_category') for r in negatives}
    gates={'at_least_100_positives':len(positives)>=100,'at_least_100_negatives':len(negatives)>=100,
           'five_per_advertised_character':bool(advertised_characters) and all(counts[c]>=5 for c in advertised_characters),
           'negative_categories':CATEGORIES<=categories,'joint_top1_80_percent':joint_accuracy is not None and joint_accuracy>=.8,
           'strong_precision_95_percent':precision is not None and precision>=.95,
           'strong_false_positive_max_2_percent':false_positive is not None and false_positive<=.02,
           'unloaded_p95_max_45_seconds':p95 is not None and p95<=45}
    return {'positive_count':len(positives),'negative_count':len(negatives),'actor_top1':actor_accuracy,
            'character_top1':character_accuracy,'joint_top1':joint_accuracy,'strong_precision':precision,
            'strong_false_positive_rate':false_positive,'p95_seconds':p95,'gates':gates,'passed':all(gates.values())}

def run(manifest,root,pipeline):
    validate_manifest(manifest,root)
    records=[]
    for item in manifest['clips']:
        if item['split']!='heldout': continue
        start=time.monotonic()
        matches=pipeline.identify(str(root/item['path']),isolate=True,verify=True,top_k=5)
        top=matches[0].to_dict() if matches else {}
        actor=item.get('actor_id'); character=item.get('character_id')
        records.append({'path':item['path'],'expected_actor':actor,'expected_character':character,
            'actor_correct':actor is not None and top.get('actor_id')==actor,
            'character_correct':character is not None and top.get('character_id')==character,
            'level':top.get('match_level','none'),'negative_category':item.get('negative_category'),
            'seconds':time.monotonic()-start,'predicted_actor':top.get('actor_id'),'predicted_character':top.get('character_id')})
    return {'metrics':metrics(records,manifest['advertised_character_ids']),'records':records}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('manifest',type=Path); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); manifest=json.loads(args.manifest.read_text()); validate_manifest(manifest,args.manifest.parent)
    from dotenv import load_dotenv
    load_dotenv()
    import os
    from db import VazamDB
    from pipeline import VazamPipeline
    pipeline=VazamPipeline(db=VazamDB(),hf_token=os.getenv('HF_TOKEN',''),device=os.getenv('DEVICE','cpu'))
    report=run(manifest,args.manifest.parent,pipeline)
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report['metrics'],indent=2))
    raise SystemExit(0 if report['metrics']['passed'] else 1)
