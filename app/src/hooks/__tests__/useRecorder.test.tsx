import { act, renderHook } from '@testing-library/react-native';
import { AppState } from 'react-native';
import { useRecorder } from '../useRecorder';
import { getDocumentAsync, type DocumentPickerResult } from 'expo-document-picker';
import { File } from 'expo-file-system';
import { requestRecordingPermissionsAsync } from 'expo-audio';

const mockRecorder = { prepareToRecordAsync: jest.fn(async () => {}), record: jest.fn(), stop: jest.fn(async () => {}), getStatus: () => ({ canRecord: true, metering: -24 }), uri: 'file:///clip.m4a', release: jest.fn(), addListener: () => ({ remove: jest.fn() }) };
jest.mock('expo-audio', () => ({ AudioModule: { AudioRecorder: jest.fn(() => mockRecorder) }, RecordingPresets: { HIGH_QUALITY: { android: {}, ios: {} } }, requestRecordingPermissionsAsync: jest.fn(), setAudioModeAsync: jest.fn(async () => {}) }));
jest.mock('expo-file-system', () => ({ File: jest.fn(() => ({ exists: true, delete: jest.fn() })) }));
jest.mock('expo-document-picker', () => ({ getDocumentAsync: jest.fn() }));
jest.mock('../../api/vazam', () => ({ identify: jest.fn() }));

test('Android permission activity does not cancel first recording; leaving during recording does', async () => {
  jest.useFakeTimers();
  const listeners = new Set<(state: string) => void>();
  const subscription = jest.spyOn(AppState, 'addEventListener').mockImplementation((_event, listener) => {
    listeners.add(listener as (state: string) => void);
    return { remove: () => { listeners.delete(listener as (state: string) => void); } };
  });
  let grant!: (permission: { granted: boolean }) => void;
  jest.mocked(requestRecordingPermissionsAsync).mockImplementation(() => new Promise(resolve => { grant = resolve as typeof grant; }));
  Object.defineProperty(AppState, 'currentState', { configurable: true, writable: true, value: 'active' });
  const hook = renderHook(() => useRecorder(undefined, jest.fn()));
  let starting!: Promise<void>;
  await act(async () => { starting = hook.result.current.start(); });
  expect(hook.result.current.phase).toBe('permission');
  await act(async () => {
    AppState.currentState = 'background';
    listeners.forEach(listener => listener('background'));
    grant({ granted: true });
  });
  expect(hook.result.current.phase).toBe('permission');
  expect(mockRecorder.record).not.toHaveBeenCalled();
  await act(async () => {
    AppState.currentState = 'active';
    listeners.forEach(listener => listener('active'));
    await starting;
  });
  expect(hook.result.current.phase).toBe('recording');
  expect(mockRecorder.record).toHaveBeenCalledTimes(1);
  await act(async () => { jest.advanceTimersByTime(150); });
  expect(hook.result.current.metering).toBe(-24);
  await act(async () => { listeners.forEach(listener => listener('background')); });
  expect(hook.result.current.phase).toBe('idle');
  expect(hook.result.current.metering).toBeUndefined();
  expect(mockRecorder.stop).toHaveBeenCalledTimes(1);
  hook.unmount();
  subscription.mockRestore();
  jest.useRealTimers();
});


test('picker completion after navigation cancellation removes the orphan cache copy', async () => {
  const subscription = jest.spyOn(AppState, 'addEventListener').mockReturnValue({ remove: jest.fn() });
  let complete!: (value: DocumentPickerResult) => void;
  jest.mocked(getDocumentAsync).mockImplementation(() => new Promise(resolve => { complete = resolve; }));
  const hook = renderHook(() => useRecorder(undefined, jest.fn()));
  let picking!: Promise<void>;
  await act(async () => { picking = hook.result.current.upload(); });
  await act(async () => { await hook.result.current.cancel(); });
  await act(async () => { complete({ canceled: false, assets: [{ uri: 'file:///picked.mp3', name: 'picked.mp3', size: 1000, lastModified: 0 }] }); await picking; });
  expect(hook.result.current.phase).toBe('idle');
  const file = jest.mocked(File).mock.results.at(-1)?.value;
  expect(file.delete).toHaveBeenCalledTimes(1);
  hook.unmount();
  subscription.mockRestore();
});
