"""Consumer API boundary regression tests; no real users, DB or model calls."""
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4
import os
import time
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
import consumer_api
from tests.conftest import make_wav_bytes

USER=str(uuid4())

@pytest.fixture
def consumer(monkeypatch,tmp_path):
    db=MagicMock(); chain=db._client.table.return_value
    for method in ('select','eq','in_','order','limit','gte','range','update'):
        getattr(chain,method).return_value=chain
    chain.execute.return_value=SimpleNamespace(data=[],count=0)
    app=FastAPI(); router=consumer_api.create_consumer_router(lambda:(db,None)); app.include_router(router); app.add_middleware(consumer_api.ConsumerBoundary)
    dependency=next(route for route in router.routes if route.path=='/v1/usage').dependant.dependencies[0].call
    app.dependency_overrides[dependency]=lambda:{'id':USER,'is_anonymous':False}
    monkeypatch.setenv('VAZAM_CONSUMER_ENABLED','1'); monkeypatch.setattr(consumer_api,'QUERY_ROOT',tmp_path)
    return TestClient(app),db,tmp_path,app,dependency


def test_unauthenticated_and_deleted_user_fail_closed(consumer):
    client,db,_,app,dependency=consumer
    app.dependency_overrides.clear()
    assert client.get('/v1/jobs').status_code==401
    db._client.table.assert_not_called()


def test_job_lookup_and_cancel_are_owner_scoped(consumer):
    client,db,_,_,_=consumer
    job=str(uuid4())
    assert client.get('/v1/jobs/'+job).status_code==404
    assert client.delete('/v1/jobs/'+job).status_code==200
    calls=db._client.table.return_value.eq.call_args_list
    assert sum(call.args==('user_id',USER) for call in calls)==2


def test_anonymous_identity_cannot_sync_or_delete_account(consumer):
    client,db,_,app,dependency=consumer
    app.dependency_overrides[dependency]=lambda:{'id':USER,'is_anonymous':True}
    assert client.post('/v1/library/sync',json={'items':[]}).status_code==403
    assert client.delete('/v1/account').status_code==403
    db._client.auth.admin.delete_user.assert_not_called()


def test_oversized_body_rejected_before_route(consumer,monkeypatch):
    client,db,_,_,_=consumer
    monkeypatch.setattr(consumer_api,'MAX_BODY_BYTES',128)
    assert client.post('/v1/jobs',content=b'x'*129).status_code==413
    db._client.table.assert_not_called()


def test_invalid_audio_is_not_admitted_and_is_deleted(consumer):
    client,db,root,_,_=consumer
    result=client.post('/v1/jobs',data={'idempotency_key':str(uuid4())},files={'audio':('clip.wav',make_wav_bytes(.1),'audio/wav')})
    assert result.status_code==422,result.text
    db._client.rpc.assert_not_called()
    assert list(root.iterdir())==[]


def test_ambiguous_commit_preserves_audio_for_recovery(consumer):
    client,db,root,_,_=consumer
    db._client.rpc.return_value.execute.side_effect=TimeoutError('response lost after commit')
    result=client.post('/v1/jobs',data={'idempotency_key':str(uuid4())},files={'audio':('clip.wav',make_wav_bytes(2),'audio/wav')})
    assert result.status_code==503,result.text
    assert len(list(root.glob('*/query.wav')))==1
    assert not list(root.glob('*/upload*'))


def test_daily_quota_rejects_before_decode(consumer,monkeypatch):
    client,db,root,_,_=consumer
    db._client.table.return_value.execute.return_value=SimpleNamespace(data=[],count=10)
    normalize=MagicMock(); monkeypatch.setattr(consumer_api,'normalize_audio',normalize)
    result=client.post('/v1/jobs',data={'idempotency_key':str(uuid4())},files={'audio':('clip.wav',make_wav_bytes(2),'audio/wav')})
    assert result.status_code==429
    normalize.assert_not_called()
    assert list(root.iterdir())==[]


def test_audio_sweep_works_without_database(tmp_path,monkeypatch):
    import recognition_worker as worker
    monkeypatch.setattr(worker,'ROOT',tmp_path)
    old=tmp_path/str(uuid4()); old.mkdir(); (old/'query.wav').write_bytes(b'private audio')
    os.utime(old,(time.time()-901,time.time()-901))
    fresh=tmp_path/str(uuid4()); fresh.mkdir()
    worker.sweep_audio()
    assert not old.exists()
    assert fresh.exists()
