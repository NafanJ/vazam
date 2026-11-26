import { create, isAxiosError } from 'axios';
import { createClient, type SupabaseClient } from '@supabase/supabase-js';
import { AppState, Platform } from 'react-native';
import * as SecureStore from 'expo-secure-store';
import { randomUUID } from 'expo-crypto';
import { preference } from '../storage/library';
import type { BetaResult } from '../types';

export const API_ORIGIN = process.env.EXPO_PUBLIC_API_URL ?? 'https://vazam.nathanjoel.com';
export interface PublicConfig { guest_enabled: boolean; accounts_enabled: boolean; supabase_url: string; publishable_key: string; support_email: string; daily_limit: number }
export interface Job { id: string; status: 'queued' | 'processing' | 'completed' | 'failed' | 'cancelled'; stage: string; result: BetaResult | null; error_code: string | null }
export let auth: SupabaseClient | null = null;
const transport = create({ baseURL: `${API_ORIGIN}/v1`, timeout: 30000 });
let bearer: string | null = null;
export function setConsumerToken(token: string | null) { bearer = token; }
export function consumerReady() { return Boolean(bearer); }
transport.interceptors.request.use(async config => {
  if (auth && bearer) {
    const { data, error } = await auth.auth.getSession();
    if (error || !data.session) { throw new Error('Please reconnect to Vazam.'); }
    bearer = data.session.access_token;
  }
  if (bearer) { config.headers.Authorization = `Bearer ${bearer}`; }
  return config;
});
export async function publicConfig() { return (await transport.get<PublicConfig>('/config')).data; }
export function initializeAuth(config: PublicConfig) {
  if (auth) { return auth; }
  auth = createClient(config.supabase_url, config.publishable_key, { auth: {
    persistSession: true, detectSessionInUrl: false, autoRefreshToken: true,
    storage: {
      getItem: key => Platform.OS === 'web' ? Promise.resolve(localStorage.getItem(key)) : SecureStore.getItemAsync(key),
      setItem: (key, value) => Platform.OS === 'web' ? Promise.resolve(localStorage.setItem(key, value)) : SecureStore.setItemAsync(key, value),
      removeItem: key => Platform.OS === 'web' ? Promise.resolve(localStorage.removeItem(key)) : SecureStore.deleteItemAsync(key),
    },
  } });
  if (Platform.OS !== 'web') { AppState.addEventListener('change', state => { if (state === 'active') { auth?.auth.startAutoRefresh(); } else { auth?.auth.stopAutoRefresh(); } }); }
  return auth;
}
export function failureMessage(error: unknown) {
  if (isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    if (typeof detail === 'string') { return detail; }
    return 'Could not reach Vazam. Check your connection and try again.';
  }
  return error instanceof Error ? error.message : 'Something went wrong. Please try again.';
}
export async function consumerRequest<T>(method: 'get' | 'post' | 'delete', path: string, data?: unknown): Promise<T> {
  try { return (await transport.request<T>({ method, url: path, data })).data; }
  catch (error) { throw new Error(failureMessage(error)); }
}
export async function pendingJob(): Promise<Job | null> {
  if (!bearer) { return null; }
  const id = await preference('pending-job');
  if (!id) {
    const key = await preference('upload-key');
    if (!key) { return null; }
    const job = await consumerRequest<Job | null>('get', `/jobs/key/${key}`);
    if (job) { await preference('pending-job', job.id); await preference('upload-key', ''); }
    return job;
  }
  try { return await consumerRequest<Job>('get', `/jobs/${id}`); }
  catch (error) { if (error instanceof Error && error.message.includes('expired or is unavailable')) { await forgetJob(); } throw error; }
}
export async function forgetJob() { await preference('pending-job', ''); }
export async function cancelPendingJob() {
  const job = await pendingJob();
  const id = job?.id;
  if (id) { await consumerRequest('delete', `/jobs/${id}`); await forgetJob(); }
}
const errors: Record<string, string> = { worker_interrupted: 'Recognition was interrupted. Please try again; this attempt was refunded.', audio_unavailable: 'This recording expired. Please record again.', recognition_timeout: 'Recognition took too long. Please try a clearer clip; this attempt was refunded.', recognition_unavailable: 'Vazam could not process this clip. Please try again; this attempt was refunded.' };
export async function waitForJob(id: string, signal?: AbortSignal, onStage?: (stage: string) => void): Promise<BetaResult> {
  for (;;) {
    if (signal?.aborted) { throw new Error('Recognition is saved. Reopen Listen to check its progress.'); }
    const job = await consumerRequest<Job>('get', `/jobs/${id}`);
    onStage?.(job.stage);
    if (job.status === 'completed' && job.result) { return { ...job.result, job_id: job.id }; }
    if (job.status === 'failed' || job.status === 'cancelled') { await forgetJob(); throw new Error(errors[job.error_code ?? ''] ?? 'Recognition was cancelled.'); }
    await new Promise(resolve => setTimeout(resolve, 1500));
  }
}
export async function submitJob(form: FormData, signal?: AbortSignal, audioPath = '', onStage?: (stage: string) => void) {
  // Preserve the same key across retries until the server confirms admission.
  const previousPath = await preference('upload-path');
  const key = previousPath === audioPath ? await preference('upload-key') || randomUUID() : randomUUID();
  await preference('upload-path', audioPath);
  await preference('upload-key', key);
  form.append('idempotency_key', key);
  try {
    const { data } = await transport.post<Job>('/jobs', form, { signal });
    await preference('pending-job', data.id);
    await preference('upload-key', '');
    return await waitForJob(data.id, signal, onStage);
  } catch (error) { throw new Error(failureMessage(error)); }
}
