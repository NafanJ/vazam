"""Versioned consumer API. No reference audio or privileged credentials leave here."""
from __future__ import annotations
import asyncio
import os
from pathlib import Path
import shutil
import time
from uuid import UUID, uuid4
from typing import Literal
from datetime import datetime, timezone
import threading
from collections import deque
import httpx
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse
from beta_api import MAX_BODY_BYTES, normalize_audio

QUERY_ROOT = Path(os.getenv('VAZAM_QUERY_DIR', '/tmp/vazam-jobs'))
DECODE_LOCK = threading.Lock()
PUBLIC_KEY = os.getenv('SUPABASE_PUBLISHABLE_KEY', '')

def public_job(job):
    return {key: job.get(key) for key in ('id','status','stage','result','error_code','created_at','updated_at')}

class ConsumerBoundary:
    """Bound every consumer body before FastAPI multipart/JSON parsing."""
    def __init__(self, app):
        self.app = app
        self.uploads = deque()
        self.requests = deque()
        self.inflight = 0
    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or not scope['path'].startswith('/v1/'):
            return await self.app(scope, receive, send)
        now=time.monotonic()
        while self.requests and self.requests[0]<now-60: self.requests.popleft()
        if self.inflight>=8 or len(self.requests)>=300:
            return await JSONResponse({'detail':'Vazam is busy. Please try again shortly.'},429,headers={'Retry-After':'10'})(scope,receive,send)
        self.requests.append(now)
        self.inflight+=1
        try:
            return await self.bounded(scope,receive,send)
        finally:
            self.inflight-=1

    async def bounded(self,scope,receive,send):
        if scope['method'] == 'POST' and scope['path'] == '/v1/jobs':
            now=time.monotonic()
            while self.uploads and self.uploads[0]<now-60: self.uploads.popleft()
            if len(self.uploads)>=20:
                return await JSONResponse({'detail':'Too many uploads. Try again in a minute.'},429,headers={'Retry-After':'60'})(scope,receive,send)
            self.uploads.append(now)
        body = bytearray()
        try:
            async with asyncio.timeout(30):
                while True:
                    message = await receive()
                    if message['type'] == 'http.disconnect': return
                    body.extend(message.get('body', b''))
                    if len(body) > MAX_BODY_BYTES:
                        return await JSONResponse({'detail':'Use a clip smaller than 8 MB.'},413)(scope,receive,send)
                    if not message.get('more_body'): break
        except TimeoutError:
            return await JSONResponse({'detail':'Upload timed out. Try again.'},408)(scope,receive,send)
        delivered = False
        async def replay():
            nonlocal delivered
            if not delivered:
                delivered=True
                return {'type':'http.request','body':bytes(body),'more_body':False}
            return await receive()
        return await self.app(scope,replay,send)

class LibraryItem(BaseModel):
    id: UUID
    body: dict
    deleted: bool = False
    updated_at: datetime
class SyncRequest(BaseModel):
    items: list[LibraryItem] = Field(default_factory=list,max_length=100)
class Feedback(BaseModel):
    discovery_id: UUID
    verdict: Literal['right','wrong','unsure']

def create_consumer_router(get_services):
    router=APIRouter(prefix='/v1',tags=['Consumer'])
    def client(): return get_services()[0]._client

    async def identity(authorization: str = Header('')):
        if not authorization.startswith('Bearer ') or len(authorization)>8192:
            raise HTTPException(401,'Please reconnect to Vazam.')
        # Auth server validation also rejects deleted users immediately; never trust client claims.
        try:
            async with httpx.AsyncClient(timeout=10) as transport:
                response=await transport.get(os.environ['SUPABASE_URL']+'/auth/v1/user', headers={'apikey':PUBLIC_KEY,'Authorization':authorization})
            if response.status_code != 200: raise HTTPException(401,'Your session expired. Please reconnect.')
            user=response.json()
            UUID(user['id'])
            return user
        except HTTPException: raise
        except Exception: raise HTTPException(503,'Account verification is unavailable. Try again.') from None

    def permanent(user):
        if user.get('is_anonymous',True): raise HTTPException(403,'Sign in with email to sync your library.')

    @router.get('/config')
    def config():
        return {'version':'0.4.0','guest_enabled':os.getenv('VAZAM_CONSUMER_ENABLED')=='1' and bool(PUBLIC_KEY),
                'supabase_url':os.getenv('SUPABASE_URL',''),'publishable_key':PUBLIC_KEY,
                'daily_limit':int(os.getenv('VAZAM_DAILY_LIMIT','10')),'max_recording_seconds':15,
                'support_email':os.getenv('VAZAM_SUPPORT_EMAIL',''),'accounts_enabled':os.getenv('VAZAM_EMAIL_ENABLED')=='1'}

    @router.get('/catalogue')
    def catalogue(kind: Literal['shows','characters','actors']='shows',q: str=Query('',max_length=100),offset:int=Query(0,ge=0),limit:int=Query(24,ge=1,le=50)):
        db,_=get_services()
        chars=db.list_characters()
        if kind=='characters':
            rows=[{**{k:c.get(k) for k in ('id','name','image_url','actor_id','actor_name','show_id','show_title')},'has_references':bool(c['samples'])} for c in chars]
        elif kind=='shows':
            rows=[{**s,'characters':[c['name'] for c in chars if c['show_id']==s['id'] and c['samples']], 'reference_count':sum(bool(c['samples']) for c in chars if c['show_id']==s['id'])} for s in db.list_shows(limit=1000)]
        else: rows=db.list_actors(limit=1000)
        rows=[r for r in rows if q.casefold() in ' '.join(str(r.get(k,'')) for k in ('name','title','actor_name','show_title','characters')).casefold()]
        return {'items':rows[offset:offset+limit],'next_offset':offset+limit if offset+limit<len(rows) else None}

    @router.get('/characters/{character_id}')
    def character(character_id:int):
        c=get_services()[0].get_character(character_id)
        if not c: raise HTTPException(404,'Character not found.')
        return {k:c.get(k) for k in ('id','name','image_url','actor_id','actor_name','show_id','show_title')} | {'has_references':bool(c.get('embeddings'))}

    @router.get('/shows/{show_id}')
    def show(show_id:int):
        db,_=get_services(); row=db.get_show(show_id)
        if not row: raise HTTPException(404,'Show not found.')
        return {**row,'cast':[{k:c.get(k) for k in ('id','name','image_url','actor_id','actor_name','samples')} for c in db.list_characters() if c['show_id']==show_id]}

    @router.get('/actors/{actor_id}')
    def actor(actor_id:int):
        db,_=get_services(); row=db.get_actor(actor_id)
        if not row: raise HTTPException(404,'Actor not found.')
        return {**row,'filmography':db.get_actor_filmography(actor_id)}

    @router.post('/jobs',status_code=202)
    def submit(audio:UploadFile=File(...),idempotency_key:UUID=Form(...),show_id:int|None=Form(None), mode:Literal['single','scene']=Form('single'),isolate:bool=Form(True),user=Depends(identity)):
        if os.getenv('VAZAM_CONSUMER_ENABLED')!='1': raise HTTPException(503,'Guest recognition is not enabled yet.')
        existing=client().table('vazam_jobs').select('*').eq('user_id',user['id']).eq('idempotency_key',str(idempotency_key)).execute().data
        if existing: return public_job(existing[0])
        suffix=Path(audio.filename or '').suffix.lower()
        if suffix not in {'.wav','.m4a','.mp3','.ogg','.flac'}: raise HTTPException(415,'Choose WAV, M4A, MP3, OGG or FLAC audio.')
        job_id=str(uuid4()); directory=QUERY_ROOT/job_id
        directory.mkdir(parents=True,mode=0o700)
        admitted=False
        uncertain=False
        acquired=False
        try:
            acquired=DECODE_LOCK.acquire(blocking=False)
            if not acquired: raise HTTPException(429,'An upload is being checked. Try again shortly.',headers={'Retry-After':'5'})
            active=client().table('vazam_jobs').select('id').eq('user_id',user['id']).in_('status',['queued','processing']).limit(1).execute().data
            if active: raise HTTPException(429,'You already have a recognition in progress.',headers={'Retry-After':'5'})
            allowance=usage(user=user)
            if allowance['used']>=allowance['limit']: raise HTTPException(429,'Your daily listening limit resets at midnight UTC.',headers={'Retry-After':'3600'})
            source=directory/('upload'+suffix)
            with source.open('wb') as output: shutil.copyfileobj(audio.file,output)
            normalize_audio(str(source),str(directory)); source.unlink()
            if show_id is not None and not any(c['show_id']==show_id and c['samples'] for c in get_services()[0].list_characters()): raise HTTPException(422,'This show has no reference voices.')
            try:
                row=client().rpc('vazam_admit_job',{'p_id':job_id,'p_user':user['id'],'p_key':str(idempotency_key),'p_options':{'show_id':show_id,'mode':mode,'isolate':isolate},'p_daily':int(os.getenv('VAZAM_DAILY_LIMIT','10')),'p_hourly':int(os.getenv('VAZAM_HOURLY_LIMIT','60'))}).execute().data
            except Exception as error:
                uncertain=True  # RPC transport errors can follow a committed transaction.
                message=str(error)
                for code,detail,retry in [('active_job','You already have a recognition in progress.',5),('daily_limit','Your daily listening limit resets at midnight UTC.',3600),('hourly_limit','Vazam is at its hourly limit. Try later.',3600),('queue_full','Vazam is busy. Try again shortly.',15)]:
                    if code in message:
                        uncertain=False
                        raise HTTPException(429,detail,headers={'Retry-After':str(retry)}) from None
                raise HTTPException(503,'Could not queue this recording. Please try again.') from None
            admitted=row['id']==job_id
            return public_job(row)
        finally:
            audio.file.close()
            if acquired: DECODE_LOCK.release()
            if not admitted and not uncertain: shutil.rmtree(directory,ignore_errors=True)

    @router.get('/jobs')
    def jobs(user=Depends(identity)):
        rows=client().table('vazam_jobs').select('*').eq('user_id',user['id']).order('created_at',desc=True).limit(10).execute().data
        return [public_job(row) for row in rows]

    @router.get('/jobs/key/{key}')
    def job_by_key(key:UUID,user=Depends(identity)):
        rows=client().table('vazam_jobs').select('*').eq('idempotency_key',str(key)).eq('user_id',user['id']).execute().data
        return public_job(rows[0]) if rows else None

    @router.get('/jobs/{job_id}')
    def job(job_id:UUID,user=Depends(identity)):
        rows=client().table('vazam_jobs').select('*').eq('id',str(job_id)).eq('user_id',user['id']).execute().data
        if not rows: raise HTTPException(404,'This result expired or is unavailable.')
        return public_job(rows[0])

    @router.delete('/jobs/{job_id}')
    def cancel(job_id:UUID,user=Depends(identity)):
        client().table('vazam_jobs').update({'status':'cancelled','stage':'cancelled','updated_at':datetime.now(timezone.utc).isoformat()}).eq('id',str(job_id)).eq('user_id',user['id']).in_('status',['queued','processing']).execute()
        return {'cancelled':True}

    @router.get('/usage')
    def usage(user=Depends(identity)):
        from datetime import timedelta
        now=datetime.now(timezone.utc); start=now.replace(hour=0,minute=0,second=0,microsecond=0)
        rows=client().table('vazam_jobs').select('id',count='exact').eq('user_id',user['id']).eq('charged',True).gte('created_at',start.isoformat()).execute()
        return {'used':rows.count or 0,'limit':int(os.getenv('VAZAM_DAILY_LIMIT','10')),'resets_at':(start+timedelta(days=1)).isoformat()}

    @router.post('/library/sync')
    def sync(payload:SyncRequest,user=Depends(identity)):
        permanent(user)
        import json
        for item in payload.items:
            if len(json.dumps(item.body))>32768: raise HTTPException(422,'Discovery is too large.')
            client().rpc('vazam_sync_item',{'p_user':user['id'],'p_id':str(item.id),'p_body':{} if item.deleted else item.body,'p_deleted':item.deleted,'p_updated':item.updated_at.isoformat()}).execute()
        return {'synced':len(payload.items)}

    @router.get('/library')
    def library(offset:int=Query(0,ge=0),user=Depends(identity)):
        permanent(user)
        return client().table('vazam_library').select('*').eq('user_id',user['id']).order('id').range(offset,offset+99).execute().data

    @router.post('/feedback')
    def feedback(payload:Feedback,user=Depends(identity)):
        client().table('vazam_feedback').upsert({'user_id':user['id'],'discovery_id':str(payload.discovery_id),'verdict':payload.verdict,'updated_at':datetime.now(timezone.utc).isoformat()}).execute()
        return {'saved':True}

    @router.delete('/account')
    def delete_account(user=Depends(identity)):
        permanent(user)
        # Auth deletion cascades metadata; worker notices missing/cancelled jobs and kills processing.
        rows=client().table('vazam_jobs').select('id').eq('user_id',user['id']).execute().data
        client().auth.admin.delete_user(user['id'])
        for row in rows: shutil.rmtree(QUERY_ROOT/str(UUID(row['id'])),ignore_errors=True)
        return {'deleted':True}
    return router
