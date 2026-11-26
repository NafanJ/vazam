"""Private mobile boundary tests; real audio decoding, mocked ML/database."""
import asyncio
from pathlib import Path
import threading
from unittest.mock import MagicMock

import pytest

from tests.conftest import make_wav_bytes

TOKEN = 'beta-test-code-with-more-than-32-characters'
HEADERS = {'Authorization': 'Bearer ' + TOKEN}


def enable(monkeypatch):
    monkeypatch.setenv('VAZAM_BETA_TOKEN', TOKEN)


def test_beta_disabled_without_valid_token(api_client, monkeypatch):
    monkeypatch.delenv('VAZAM_BETA_TOKEN', raising=False)
    assert api_client.get('/beta/status').status_code == 503
    monkeypatch.setenv('VAZAM_BETA_TOKEN', 'short')
    assert api_client.get('/beta/status', headers=HEADERS).status_code == 503


def test_beta_credentials_do_not_grant_admin_access(api_client, monkeypatch):
    import api
    enable(monkeypatch)
    monkeypatch.setattr(api, 'AUTH_USER', 'admin')
    monkeypatch.setattr(api, 'AUTH_PASS', 'admin-only-password')
    assert api_client.get('/beta/status', headers=HEADERS).status_code == 200
    assert api_client.get('/beta/status').status_code == 401
    for method, path in [('get', '/characters'), ('get', '/embeddings/1/audio'),
                         ('post', '/enroll'), ('post', '/shows/import'),
                         ('delete', '/embeddings/1'), ('post', '/identify/url')]:
        assert getattr(api_client, method)(path, headers=HEADERS).status_code == 401
    assert api_client.post('/beta/enroll', headers=HEADERS).status_code == 404


def test_partial_admin_config_fails_closed(api_client, monkeypatch):
    import api
    monkeypatch.setattr(api, 'AUTH_USER', 'admin')
    monkeypatch.setattr(api, 'AUTH_PASS', '')
    assert api_client.get('/actors').status_code == 401


def test_chunked_oversize_is_rejected_before_form_parsing(api_client, monkeypatch):
    import beta_api
    enable(monkeypatch)
    monkeypatch.setattr(beta_api, 'MAX_BODY_BYTES', 128)
    response = api_client.post('/beta/identify', headers=HEADERS,
                               content=iter([b'a' * 100, b'b' * 100]))
    assert response.status_code == 413
    assert api_client.get('/beta/status', headers=HEADERS).status_code == 200


def test_catalogue_excludes_metadata_without_voices(api_client, monkeypatch):
    import api
    enable(monkeypatch)
    monkeypatch.setattr(api.db, 'list_characters', lambda: [
        {'name': 'Eren', 'show_id': 1, 'show_title': 'Attack on Titan', 'samples': 3},
        {'name': 'Spike', 'show_id': 2, 'show_title': 'Cowboy Bebop', 'samples': 0},
    ])
    response = api_client.get('/beta/catalogue', headers=HEADERS)
    assert response.status_code == 200
    assert [s['title'] for s in response.json()] == ['Attack on Titan']
    assert response.json()[0]['characters'] == ['Eren']


def test_identify_preserves_metadata_and_removes_all_audio(api_client, monkeypatch):
    import api
    import pipeline
    enable(monkeypatch)
    monkeypatch.setattr(api.db, 'get_embedding_count', lambda: 1)
    monkeypatch.setattr(api.db, 'list_characters', lambda: [{'show_id': 1, 'samples': 1}])
    directories = []

    def isolate(path, output_dir):
        directories.append(Path(path).parent)
        stem = Path(output_dir) / 'vocals.wav'
        stem.parent.mkdir()
        stem.write_bytes(make_wav_bytes())
        return str(stem)

    monkeypatch.setattr(pipeline, 'isolate_vocals', isolate)
    match = pipeline.IdentificationResult(1, 'Actor', 'Character', .8,
        character_id=2, image_url='https://example.com/art.png', show_title='Show')
    weak = pipeline.IdentificationResult(3, 'Wrong', 'Wrong', .2)
    identify = MagicMock(return_value=[match, weak])
    monkeypatch.setattr(api.pipeline, 'identify', identify)
    response = api_client.post('/beta/identify', headers=HEADERS, data={'show_id': '1'},
        files={'audio': ('clip.wav', make_wav_bytes(2), 'audio/wav')})
    assert response.status_code == 200, response.text
    assert len(response.json()['results']) == 1
    assert response.json()['results'][0]['character_id'] == 2
    assert response.json()['results'][0]['show_title'] == 'Show'
    assert identify.call_args.kwargs['show_id'] == 1
    assert directories and all(not p.exists() for p in directories)


@pytest.mark.parametrize('duration', [.1, 22])
def test_decoded_duration_is_enforced(api_client, monkeypatch, duration):
    import api
    enable(monkeypatch)
    monkeypatch.setattr(api.db, 'get_embedding_count', lambda: 1)
    response = api_client.post('/beta/identify', headers=HEADERS,
        files={'audio': ('clip.wav', make_wav_bytes(duration), 'audio/wav')})
    assert response.status_code == 422


def test_invalid_audio_is_recoverable(api_client, monkeypatch):
    import api
    enable(monkeypatch)
    monkeypatch.setattr(api.db, 'get_embedding_count', lambda: 1)
    response = api_client.post('/beta/identify', headers=HEADERS,
        files={'audio': ('clip.m4a', b'not audio', 'audio/mp4')})
    assert response.status_code == 422


def test_inference_keeps_status_responsive_and_rejects_overlapping_work(api_client, monkeypatch):
    import api
    import pipeline
    enable(monkeypatch)
    monkeypatch.setattr(api.db, 'get_embedding_count', lambda: 1)
    entered, release = threading.Event(), threading.Event()
    def infer(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return None, {}
    monkeypatch.setattr(api.pipeline, 'identify_show', infer)
    result = []
    def send():
        result.append(api_client.post('/beta/identify', headers=HEADERS, data={'mode': 'scene'},
            files={'audio': ('clip.wav', make_wav_bytes(2), 'audio/wav')}))
    thread = threading.Thread(target=send)
    thread.start()
    try:
        assert entered.wait(5)
        assert api_client.get('/beta/status', headers=HEADERS).status_code == 200
        busy = api_client.post('/beta/identify', headers=HEADERS, data={'mode': 'scene'},
            files={'audio': ('clip.wav', make_wav_bytes(2), 'audio/wav')})
        assert busy.status_code == 503
        assert busy.headers['retry-after'] == '10'
    finally:
        release.set()
        thread.join(5)
    assert result[0].status_code == 200


def test_request_quota(api_client, monkeypatch):
    enable(monkeypatch)
    for _ in range(60):
        assert api_client.get('/beta/status', headers=HEADERS).status_code == 200
    assert api_client.get('/beta/status', headers=HEADERS).status_code == 429


def test_beta_enabled_without_admin_credentials_fails_closed(api_client, monkeypatch):
    import api
    enable(monkeypatch)
    monkeypatch.setattr(api, 'AUTH_USER', '')
    monkeypatch.setattr(api, 'AUTH_PASS', '')
    assert api_client.get('/beta/status', headers=HEADERS).status_code == 200
    assert api_client.get('/actors', headers=HEADERS).status_code == 401
    assert api_client.post('/enroll').status_code == 401


def test_single_mode_without_show_and_disabled_isolation(api_client, monkeypatch):
    import api
    import pipeline
    enable(monkeypatch)
    monkeypatch.setattr(api.db, 'get_embedding_count', lambda: 1)
    isolate = MagicMock()
    monkeypatch.setattr(pipeline, 'isolate_vocals', isolate)
    identify = MagicMock(return_value=[])
    scene = MagicMock()
    monkeypatch.setattr(api.pipeline, 'identify', identify)
    monkeypatch.setattr(api.pipeline, 'identify_show', scene)
    response = api_client.post('/beta/identify', headers=HEADERS,
        data={'mode': 'single', 'isolate': 'false'},
        files={'audio': ('clip.wav', make_wav_bytes(2), 'audio/wav')})
    assert response.status_code == 200
    assert response.json()['results'] == []
    identify.assert_called_once()
    assert identify.call_args.kwargs['show_id'] is None
    isolate.assert_not_called()
    scene.assert_not_called()
