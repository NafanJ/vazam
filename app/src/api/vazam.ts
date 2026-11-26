import { consumerReady, consumerRequest, submitJob } from './consumer';
import axios, { create, isAxiosError, isCancel } from 'axios';
import type { ActorProfile, BetaResult, Show } from '../types';

export function normalizeServer(value: string): string {
  const url = new URL(value.trim());
  if (url.protocol !== 'https:' || url.username || url.password || url.search || url.hash || !['/', '/beta', '/beta/'].includes(url.pathname)) {
    throw new Error('Enter the HTTPS address from your beta invitation, without a username, password or extra path.');
  }
  return url.origin;
}

const client = create({ timeout: 120_000 });
let configured = false;
export function configureClient(connection: {server: string; token: string} | null) {
  configured = Boolean(connection);
  client.defaults.baseURL = connection ? `${normalizeServer(connection.server)}/beta` : undefined;
  if (connection) { client.defaults.headers.common.Authorization = `Bearer ${connection.token}`; }
  else { delete client.defaults.headers.common.Authorization; }
}

export function errorMessage(error: unknown): string {
  if (isAxiosError(error)) {
    if (error.code === 'ECONNABORTED') { return 'Vazam took too long to respond. Please try again shortly.'; }
    if (error.response?.status === 401) { return 'Your beta code was not accepted. Check Connection settings.'; }
    const detail = error.response?.data?.detail;
    if (typeof detail === 'string') { return detail; }
    return 'Could not reach Vazam. Check your internet connection and try again.';
  }
  return error instanceof Error ? error.message : 'Something went wrong. Please try again.';
}

export async function checkConnection(connection: {server: string; token: string}) {
  if (connection.token.length < 32) { throw new Error('Enter the full access code from your beta invitation.'); }
  try {
    const { data } = await axios.get(`${normalizeServer(connection.server)}/beta/status`, {
      headers: { Authorization: `Bearer ${connection.token}` }, timeout: 10_000,
    });
    if (data?.ready !== true) { throw new Error('This address is not a ready Vazam beta server.'); }
  } catch (error) { throw new Error(errorMessage(error)); }
}

function requireConnection() { if (!configured && !consumerReady()) { throw new Error('Connect using your beta invitation first.'); } }

export async function identify(opts: {audioPath: string; showId?: number; mode?: 'single' | 'scene'; isolate?: boolean; signal?: AbortSignal; onStage?: (stage: string) => void}): Promise<BetaResult> {
  requireConnection();
  const form = new FormData();
  // expo-audio uses an AAC/MPEG-4 recording on Android and iOS.
  const extension = opts.audioPath.split('?')[0].split('.').pop()?.toLowerCase() ?? 'm4a';
  const mime: Record<string, string> = { wav: 'audio/wav', m4a: 'audio/mp4', mp3: 'audio/mpeg', ogg: 'audio/ogg', flac: 'audio/flac' };
  form.append('audio', { uri: opts.audioPath, name: `recording.${extension}`, type: mime[extension] ?? 'application/octet-stream' } as unknown as Blob);
  form.append('mode', opts.mode ?? 'single');
  form.append('isolate', String(opts.isolate ?? true));
  if (opts.showId != null) { form.append('show_id', String(opts.showId)); }
  if (consumerReady()) { return submitJob(form, opts.signal, opts.audioPath, opts.onStage); }
  try {
    const { data } = await client.post<BetaResult>('/identify', form, { signal: opts.signal });
    return data;
  } catch (error) {
    if (isCancel(error)) { throw error; }
    throw new Error(errorMessage(error));
  }
}

export async function listShows(): Promise<Show[]> {
  if (consumerReady()) {
    const page = await consumerRequest<{items: Show[]}>('get', '/catalogue?kind=shows&limit=50');
    return page.items.filter(show => show.characters.length > 0);
  }
  requireConnection();
  try { return (await client.get<Show[]>('/catalogue')).data; }
  catch (error) { throw new Error(errorMessage(error)); }
}

export async function getActorProfile(actorId: number): Promise<ActorProfile> {
  try { return await consumerRequest<ActorProfile>('get', `/actors/${actorId}`); }
  catch (error) { if (!configured) { throw error; } }
  requireConnection();
  try { return (await client.get<ActorProfile>(`/actors/${actorId}`)).data; }
  catch (error) { throw new Error(errorMessage(error)); }
}
