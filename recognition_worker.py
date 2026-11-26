"""Single leased consumer worker. Query audio lives on the private shared volume.

Run `python recognition_worker.py`; child mode isolates each inference so timeout
and cancellation terminate Demucs/ML work, not merely the HTTP wait.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import threading
from datetime import datetime, timezone, timedelta
from uuid import UUID, uuid4
from db import VazamDB

ROOT=Path(os.getenv('VAZAM_QUERY_DIR','/tmp/vazam-jobs'))
TERMINAL={'completed','failed','cancelled'}

def timestamp(): return datetime.now(timezone.utc).isoformat()

def infer(job_id):
    directory=ROOT/str(UUID(job_id))
    options=json.loads((directory/'options.json').read_text())
    def stage(value): (directory/'stage.txt').write_text(value)
    stage('loading_models')
    from pipeline import VazamPipeline, isolate_vocals
    db=VazamDB()
    pipeline=VazamPipeline(db=db,hf_token=os.getenv('HF_TOKEN',''),device=os.getenv('DEVICE','cpu'),use_vad=bool(os.getenv('HF_TOKEN')),use_diarization=bool(os.getenv('HF_TOKEN')))
    path=str(directory/'query.wav')
    if not db.get_embedding_count(): raise RuntimeError('empty_catalogue')
    if options.get('isolate',True):
        stage('separating_audio')
        path=isolate_vocals(path,output_dir=str(directory/'stems'))
    stage('matching_voices')
    def usable(matches): return [m.to_dict() for m in matches if m.to_dict()['match_level']!='none']
    if options.get('mode')=='scene' and options.get('show_id') is None:
        show,speakers=pipeline.identify_show(path,isolate=False,top_k=5)
        result={'results':None,'speakers':{k:usable(v) for k,v in speakers.items()},'show':None if show is None else {'show_id':show.show_id,'title':show.show_title,'speakers_matched':show.speakers_matched,'speakers_total':show.speakers_total,'score':show.score}}
    else:
        result={'results':usable(pipeline.identify(path,show_id=options.get('show_id'),isolate=False,verify=True,top_k=5)),'speakers':None,'show':None}
    (directory/'result.json').write_text(json.dumps(result))

def terminate(child):
    if child.poll() is None:
        os.killpg(child.pid,signal.SIGKILL)
        child.wait(timeout=5)

def process(client,job):
    job_id=str(UUID(job['id'])); directory=ROOT/job_id
    child=None
    watchdog=None
    timed_out=threading.Event()
    def finish(status,**extra):
        client.table('vazam_jobs').update({'status':status,'stage':status,'lease_until':None,'updated_at':timestamp(),**extra}).eq('id',job_id).eq('lease_token',job['lease_token']).eq('status','processing').execute()
    try:
        if not (directory/'query.wav').is_file():
            finish('failed',error_code='audio_unavailable',charged=False); return
        (directory/'options.json').write_text(json.dumps(job['options']))
        # No audio, model output or user identifiers in runtime telemetry.
        child=subprocess.Popen([sys.executable,__file__,'--infer',job_id],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        def expire():
            timed_out.set()
            terminate(child)
        watchdog=threading.Timer(120,expire)
        watchdog.daemon=True
        watchdog.start()
        deadline=time.monotonic()+120
        last_stage=None
        while child.poll() is None:
            stage_file=directory/'stage.txt'
            stage=stage_file.read_text() if stage_file.exists() else 'loading_models'
            if stage in {'loading_models','separating_audio','matching_voices'} and stage!=last_stage:
                client.table('vazam_jobs').update({'stage':stage,'updated_at':timestamp()}).eq('id',job_id).eq('status','processing').eq('lease_token',job['lease_token']).execute()
                last_stage=stage
            if time.monotonic()>=deadline:
                terminate(child); finish('failed',error_code='recognition_timeout',charged=False); return
            rows=client.table('vazam_jobs').select('status,lease_token').eq('id',job_id).execute().data
            if not rows or rows[0]['status']!='processing' or rows[0]['lease_token']!=job['lease_token']:
                terminate(child); return
            time.sleep(1)
        if child.returncode!=0:
            finish('failed',error_code='recognition_timeout' if timed_out.is_set() else 'recognition_unavailable',charged=False); return
        result=json.loads((directory/'result.json').read_text())
        finish('completed',result=result)
    except Exception:
        if child: terminate(child)
        # A lost DB connection leaves the lease to expire and refunds the job.
        try: finish('failed',error_code='worker_interrupted',charged=False)
        except Exception: pass
    finally:
        if watchdog: watchdog.cancel()
        if child: terminate(child)
        shutil.rmtree(directory,ignore_errors=True)

def sweep_audio():
    ROOT.mkdir(parents=True,exist_ok=True,mode=0o700)
    for directory in ROOT.iterdir():
        try:
            UUID(directory.name)
            if directory.is_dir() and time.time()-directory.stat().st_mtime>900:
                shutil.rmtree(directory,ignore_errors=True)
        except (ValueError,FileNotFoundError): pass

def cleanup_loop():
    while True:
        try: sweep_audio()
        except OSError: pass
        time.sleep(30)

def sweep(client):
    sweep_audio()
    ROOT.mkdir(parents=True,exist_ok=True,mode=0o700)
    for directory in ROOT.iterdir():
        if not directory.is_dir(): continue
        try: job_id=str(UUID(directory.name))
        except ValueError: continue
        old=time.time()-directory.stat().st_mtime>900
        if old: shutil.rmtree(directory,ignore_errors=True)
        rows=client.table('vazam_jobs').select('status').eq('id',job_id).execute().data
        if (rows and rows[0]['status'] in TERMINAL) or old:
            if old and rows and rows[0]['status'] not in TERMINAL:
                client.table('vazam_jobs').update({'status':'failed','stage':'failed','error_code':'worker_interrupted','charged':False,'updated_at':timestamp()}).eq('id',job_id).in_('status',['queued','processing']).execute()
            shutil.rmtree(directory,ignore_errors=True)
    cutoff=(datetime.now(timezone.utc)-timedelta(hours=24)).isoformat()
    client.table('vazam_jobs').delete().lt('created_at',cutoff).in_('status',list(TERMINAL)).execute()

def main():
    client=VazamDB()._client
    threading.Thread(target=cleanup_loop,daemon=True).start()
    while True:
        try:
            sweep(client)
            job=client.rpc('vazam_claim_job',{'p_token':str(uuid4())}).execute().data
            if job: process(client,job)
            else: time.sleep(2)
        except Exception:
            print('Worker temporarily unavailable; retrying.',flush=True)
            time.sleep(5)

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--infer': infer(sys.argv[2])
    else: main()
