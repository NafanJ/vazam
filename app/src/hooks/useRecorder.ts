import { useCallback, useEffect, useRef, useState } from 'react';
import { AppState, Platform } from 'react-native';
import { AudioModule, RecordingPresets, requestRecordingPermissionsAsync, setAudioModeAsync } from 'expo-audio';
import * as DocumentPicker from 'expo-document-picker';
import { File } from 'expo-file-system';
import { ListeningSession, type ListenState } from '../recording/ListeningSession';
import { identify } from '../api/vazam';
import type { BetaResult } from '../types';

const OPTIONS = { ...RecordingPresets.HIGH_QUALITY, isMeteringEnabled: true, numberOfChannels: 1, sampleRate: 16000, bitRate: 64000 };

export function useRecorder(showId: number | undefined, onResult: (result: BetaResult) => void, options: { mode: 'single' | 'scene'; isolate: boolean; review?: boolean } = { mode: 'single', isolate: true }) {
  const pickerGeneration = useRef(0);
  const sessionRef = useRef<ListeningSession<BetaResult> | null>(null);
  const callbacks = useRef({ showId, onResult, options });
  const [state, setState] = useState<ListenState>({ phase: 'idle', duration: 0, error: null });
  const [metering, setMetering] = useState<number | undefined>();
  useEffect(() => { callbacks.current = { showId, onResult, options }; }, [showId, onResult, options]);

  useEffect(() => {
    if (Platform.OS === 'web') { return; }
    let active = true;
    // Own native lifetime so cancellation/cleanup finishes before release().
    // Expo exposes this constructor dynamically through its native module.
    // eslint-disable-next-line import/namespace
    const recorder = new AudioModule.AudioRecorder({ ...OPTIONS, ...(Platform.OS === 'android' ? OPTIONS.android : OPTIONS.ios) });
    const session = new ListeningSession<BetaResult>({
      requestPermission: async () => {
        const permission = await requestRecordingPermissionsAsync();
        if (!permission.granted) { return false; }
        // Android's permission activity can briefly background the React activity.
        if (AppState.currentState !== 'active') {
          await new Promise<void>((resolve, reject) => {
            const subscription = AppState.addEventListener('change', next => {
              if (next === 'active') { clearTimeout(timer); subscription.remove(); resolve(); }
            });
            const timer = setTimeout(() => { subscription.remove(); reject(new Error('Return to Vazam and tap record again.')); }, 10000);
          });
        }
        return true;
      },
      prepare: async () => {
        await setAudioModeAsync({ allowsRecording: true, playsInSilentMode: true, allowsBackgroundRecording: false });
        await recorder.prepareToRecordAsync();
      },
      record: () => recorder.record({ forDuration: 15 }),
      stop: async () => {
        const uri = recorder.uri;
        if (recorder.getStatus().canRecord) { await recorder.stop(); }
        await setAudioModeAsync({ allowsRecording: false });
        return recorder.uri ?? uri;
      },
      remove: async uri => { const file = new File(uri); if (file.exists) { file.delete(); } },
      submit: (uri, signal) => identify({ audioPath: uri, showId: callbacks.current.showId, ...callbacks.current.options, signal, onStage: stage => { if (active) { setState(value => ({ ...value, stage })); } } }),
      changed: next => { if (active) { setState({ ...next, audioUri: session.clipUri }); } },
      result: result => { if (active) { callbacks.current.onResult(result); } },
    }, () => !callbacks.current.options.review);
    sessionRef.current = session;
    const meterTimer = setInterval(() => {
      if (session.state.phase !== 'recording') { return; }
      const value = recorder.getStatus().metering;
      if (active) { setMetering(Number.isFinite(value) ? value : undefined); }
    }, 150);
    const statusSubscription = recorder.addListener('recordingStatusUpdate', status => {
      if (session.state.phase !== 'recording') { return; }
      if (status.hasError) { void session.interrupt('Recording was interrupted. Please try again.'); }
      else if (status.isFinished) {
        if (session.elapsed >= 14000) { void session.finish(); }
        else { void session.interrupt('Recording stopped unexpectedly. Please try again.'); }
      }
    });
    const appSubscription = AppState.addEventListener('change', next => {
      if (next !== 'active' && ['recording', 'preparing', 'processing', 'staged'].includes(session.state.phase)) { void session.cancel(); }
    });
    return () => {
      active = false;
      clearInterval(meterTimer);
      pickerGeneration.current += 1;
      statusSubscription.remove();
      appSubscription.remove();
      sessionRef.current = null;
      void session.cancel().finally(() => recorder.release());
    };
  }, []);

  const start = useCallback(async () => { setMetering(undefined); await sessionRef.current?.start(); }, []);
  const stop = useCallback(async () => { await sessionRef.current?.finish(); }, []);
  const cancel = useCallback(async () => { pickerGeneration.current += 1; await sessionRef.current?.cancel(); }, []);
  const submit = useCallback(async () => { await sessionRef.current?.submit(); }, []);
  const upload = useCallback(async () => {
    const session = sessionRef.current;
    if (!session) { return; }
    const generation = ++pickerGeneration.current;
    try {
      const picked = await DocumentPicker.getDocumentAsync({ type: ['audio/*'], copyToCacheDirectory: true });
      if (picked.canceled) { return; }
      const asset = picked.assets[0];
      const file = new File(asset.uri);
      if (generation !== pickerGeneration.current || sessionRef.current !== session) {
        if (file.exists) { file.delete(); }
        return;
      }
      if (!/\.(m4a|mp3|wav|ogg|flac)$/i.test(asset.name) || (asset.size ?? 0) > 8 * 1024 * 1024) {
        if (file.exists) { file.delete(); }
        throw new Error('Choose a WAV, M4A, MP3, OGG or FLAC clip under 8 MB and 20 seconds.');
      }
      await session.stageFile(asset.uri);
    } catch (error) {
      if (generation === pickerGeneration.current && sessionRef.current === session) {
        setState(value => ({ ...value, error: error instanceof Error ? error.message : 'Could not open that file.' }));
      }
    }
  }, []);
  return { ...state, metering: state.phase === 'recording' ? metering : undefined, start, stop, cancel, submit, upload };
}
