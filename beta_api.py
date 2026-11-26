"""Small, invitation-only mobile API. No catalogue mutation or audio playback.

The limits below are per process, suitable for the single-worker private beta.
Public/multi-worker deployment needs shared quotas and a dedicated inference queue.
"""
from __future__ import annotations

import asyncio
from collections import deque
import logging
import os
from pathlib import Path
from typing import Literal
import secrets
import subprocess
import tempfile
import threading
import time
import wave

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

log = logging.getLogger(__name__)
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_AUDIO_SECONDS = 20


class BetaBoundary:
    """Authenticate and bound request bodies *before* multipart parsing."""

    def __init__(self, app):
        self.app = app
        self.requests = deque()
        self.identifications = deque()
        self.inference_lock = threading.Lock()

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or not (
            scope['path'] == '/beta' or scope['path'].startswith('/beta/')
        ):
            return await self.app(scope, receive, send)

        async def reject(status, detail, headers=None):
            await JSONResponse({'detail': detail}, status_code=status,
                               headers=headers)(scope, receive, send)

        token = os.getenv('VAZAM_BETA_TOKEN', '')
        if len(token) < 32:
            return await reject(503, 'The private beta is not configured yet.')
        headers = dict(scope.get('headers', []))
        supplied = headers.get(b'authorization', b'')
        if not secrets.compare_digest(supplied, ('Bearer ' + token).encode()):
            return await reject(401, 'Check your beta access code.',
                                {'WWW-Authenticate': 'Bearer'})

        now = time.monotonic()
        while self.requests and self.requests[0] <= now - 60:
            self.requests.popleft()
        if len(self.requests) >= 60:
            return await reject(429, 'Too many requests. Try again in a minute.',
                                {'Retry-After': '60'})
        self.requests.append(now)
        inference = scope['method'] == 'POST' and scope['path'] == '/beta/identify'
        acquired = False
        if inference:
            while self.identifications and self.identifications[0] <= now - 3600:
                self.identifications.popleft()
            if len(self.identifications) >= 60:
                return await reject(429, 'The beta has reached its hourly listening limit.',
                                    {'Retry-After': '3600'})
            acquired = self.inference_lock.acquire(blocking=False)
            if not acquired:
                return await reject(503, 'Vazam is identifying another clip. Try again shortly.',
                                    {'Retry-After': '10'})
            self.identifications.append(now)

        try:
            # Checking Content-Length alone would allow oversized chunked uploads.
            try:
                if int(headers.get(b'content-length', b'0')) > MAX_BODY_BYTES:
                    return await reject(413, 'Use an audio clip smaller than 8 MB.')
            except ValueError:
                return await reject(400, 'Invalid request size.')
            body = bytearray()
            deadline = time.monotonic() + 30
            while True:
                try:
                    message = await asyncio.wait_for(receive(), max(0.01, deadline - time.monotonic()))
                except asyncio.TimeoutError:
                    return await reject(408, 'Audio upload timed out. Please try again.')
                if message['type'] == 'http.disconnect':
                    return
                body.extend(message.get('body', b''))
                if len(body) > MAX_BODY_BYTES:
                    return await reject(413, 'Use an audio clip smaller than 8 MB.')
                if not message.get('more_body', False):
                    break
            delivered = False

            async def bounded_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {'type': 'http.request', 'body': bytes(body), 'more_body': False}
                return await receive()

            await self.app(scope, bounded_receive, send)
        finally:
            if acquired:
                self.inference_lock.release()


def normalize_audio(source: str, destination: str) -> str:
    """Bound decode cost, reject oversized duration, and strip container metadata."""
    output = str(Path(destination) / 'query.wav')
    try:
        subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-protocol_whitelist', 'file,pipe',
            '-i', source, '-t', str(MAX_AUDIO_SECONDS + 1), '-vn', '-ac', '1',
            '-ar', '16000', '-c:a', 'pcm_s16le', '-map_metadata', '-1', '-y', output,
        ], check=True, capture_output=True, timeout=15)
        with wave.open(output, 'rb') as audio:
            seconds = audio.getnframes() / audio.getframerate()
        if not 1 <= seconds <= MAX_AUDIO_SECONDS:
            raise HTTPException(422, 'Record between 1 and 20 seconds of speech.')
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, wave.Error, EOFError):
        raise HTTPException(422, 'This audio could not be read. Please record another clip.') from None
    except FileNotFoundError:
        raise HTTPException(503, 'Audio processing is unavailable.') from None
    return output


def create_beta_router(get_services):
    router = APIRouter(prefix='/beta', tags=['Private beta'])

    @router.get('/status')
    def status():
        return {'ready': True, 'max_recording_seconds': 15, 'version': '0.3.0'}

    @router.get('/catalogue')
    def catalogue():
        db, _ = get_services()
        shows = {}
        for character in db.list_characters():
            if not character['samples'] or character.get('show_id') is None:
                continue
            sid = character['show_id']
            show = shows.setdefault(sid, {
                'id': sid, 'title': character['show_title'], 'media_type': 'anime',
                'year': None, 'image_url': None, 'characters': [],
            })
            show['characters'].append(character['name'])
        for show in shows.values():
            show['characters'].sort()
        return sorted(shows.values(), key=lambda show: show['title'])

    @router.get('/actors/{actor_id}')
    def actor_profile(actor_id: int):
        db, _ = get_services()
        actor = db.get_actor(actor_id)
        if not actor:
            raise HTTPException(404, 'Actor not found.')
        return {key: actor.get(key) for key in ('id', 'name', 'bio', 'image_url', 'anilist_id')} | {
            'filmography': db.get_actor_filmography(actor_id),
        }

    @router.post('/identify')
    async def identify(audio: UploadFile = File(...), show_id: int | None = Form(None),
                       mode: Literal['single', 'scene'] = Form('single'),
                       isolate: bool = Form(True)):
        db, pipeline = get_services()
        suffix = Path(audio.filename or '').suffix.lower()
        if suffix not in {'.wav', '.m4a', '.mp3', '.ogg', '.flac'}:
            raise HTTPException(415, 'Use a WAV, M4A, MP3, OGG or FLAC recording.')

        def run(source, directory):
            if db.get_embedding_count() == 0:
                raise HTTPException(503, 'The voice catalogue is not ready yet.')
            if show_id is not None:
                supported = any(c['show_id'] == show_id and c['samples']
                                for c in db.list_characters())
                if not supported:
                    raise HTTPException(422, 'This show has no voice references yet.')
            path = normalize_audio(source, directory)
            # Keep derived vocal stems inside this request's temporary directory.
            from pipeline import isolate_vocals
            if isolate:
                path = isolate_vocals(path, output_dir=str(Path(directory) / 'stems'))

            def usable(matches):
                return [r.to_dict() for r in matches if r.to_dict()['match_level'] != 'none']

            if mode == 'single' or show_id is not None:
                return {'results': usable(pipeline.identify(
                    path, show_id=show_id, isolate=False, verify=True, top_k=5,
                )), 'speakers': None, 'show': None}
            inferred, speakers = pipeline.identify_show(path, isolate=False, top_k=5)
            return {
                'results': None,
                'speakers': {key: usable(value) for key, value in speakers.items()},
                'show': None if inferred is None else {
                    'show_id': inferred.show_id, 'title': inferred.show_title,
                    'speakers_matched': inferred.speakers_matched,
                    'speakers_total': inferred.speakers_total, 'score': inferred.score,
                },
            }

        # Ordinary recognition never writes to enrollment storage or the database.
        with tempfile.TemporaryDirectory(prefix='vazam-query-') as directory:
            source = str(Path(directory) / ('upload' + suffix))
            with open(source, 'wb') as output:
                while chunk := await audio.read(64 * 1024):
                    output.write(chunk)
            try:
                return await run_in_threadpool(run, source, directory)
            except HTTPException:
                raise
            except Exception:
                log.exception('Beta identification failed')
                raise HTTPException(503, 'Vazam could not identify this clip. Please try again.') from None
            finally:
                await audio.close()

    return router
