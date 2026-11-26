"""Export reference provenance for human review; never exports embeddings or audio."""
import csv
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv
from db import VazamDB
load_dotenv()
client=VazamDB()._client
rows=client.table('vazam_embeddings').select('id,actor_id,character_id,source_url,audio_source,duration_s,verified').order('id').execute().data
output=Path(sys.argv[1] if len(sys.argv)>1 else 'artifacts/reference-audit.csv')
output.parent.mkdir(parents=True,exist_ok=True)
with output.open('w',newline='') as handle:
    fields=['id','actor_id','character_id','source_url','audio_source','duration_s','verified','reference_language','language_reviewed_by','permitted_use','permission_evidence','reviewed_at']
    writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
    for row in rows:writer.writerow({**row,'reference_language':'unreviewed','permitted_use':'unreviewed'})
print(f'Exported {len(rows)} reference records to {output}; language and permission require human review.')
