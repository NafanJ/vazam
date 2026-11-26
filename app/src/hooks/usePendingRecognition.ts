import { useCallback, useEffect, useRef, useState } from 'react';
import { useConnection } from '../connection';
import { useFocusEffect } from '@react-navigation/native';
import { pendingJob, waitForJob, cancelPendingJob, consumerReady, forgetJob } from '../api/consumer';
import type { BetaResult } from '../types';

export function usePendingRecognition(onResult: (result: BetaResult) => void, recordingBusy: boolean) {
  const { session } = useConnection();
  const identity = session?.user.id;
  const callback = useRef(onResult);
  useEffect(() => { callback.current = onResult; }, [onResult]);
  const [stage, setStage] = useState<string | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useFocusEffect(useCallback(() => {
    void attempt;
    void identity;
    if (!consumerReady() || recordingBusy) { return; }
    const controller = new AbortController();
    void (async () => {
      try {
        const job = await pendingJob();
        if (!job || controller.signal.aborted) { return; }
        setStage(job.status === 'queued' ? 'Waiting for a free recognition slot…' : 'Identifying your recording…');
        const result = await waitForJob(job.id, controller.signal, value => { if (!controller.signal.aborted) { setStage(({ queued: 'Waiting for a free recognition slot…', loading_models: 'Preparing voice recognition…', separating_audio: 'Separating dialogue from music…', matching_voices: 'Comparing reference voices…', completed: 'Your discovery is ready' } as Record<string, string>)[value] ?? 'Identifying…'); } });
        if (!controller.signal.aborted) { callback.current(result); }
      } catch (reason) { if (!controller.signal.aborted) { setError(reason instanceof Error ? reason.message : 'Could not recover this recognition.'); } }
      finally { if (!controller.signal.aborted) { setStage(null); } }
    })();
    return () => { controller.abort(); };
  }, [recordingBusy, attempt, identity]));
  return { stage, error, retry: () => { setError(''); setAttempt(value => value + 1); }, cancel: async () => {
    try { await cancelPendingJob(); await forgetJob(); setStage(null); setError(''); }
    catch { setError('Could not cancel while offline. Reconnect and try again.'); }
  } };
}
