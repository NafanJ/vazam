import { ListeningSession, type RecorderAdapter } from '../ListeningSession';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
let adapter: jest.Mocked<RecorderAdapter<string>>;
let session: ListeningSession<string>;
beforeEach(() => {
  jest.useFakeTimers();
  adapter = {
    requestPermission: jest.fn(async () => true), prepare: jest.fn(async () => {}),
    record: jest.fn(), stop: jest.fn(async () => 'file:///clip.m4a'),
    remove: jest.fn<Promise<void>, [string]>(async () => {}), submit: jest.fn<Promise<string>, [string, AbortSignal]>(async () => 'result'),
    changed: jest.fn(), result: jest.fn(),
  };
  session = new ListeningSession(adapter);
});
afterEach(async () => { await session.cancel(); jest.useRealTimers(); });

test('manual stop submits once even after repeated taps', async () => {
  await session.start();
  await jest.advanceTimersByTimeAsync(1500);
  await Promise.all([session.finish(), session.finish()]);
  expect(adapter.submit).toHaveBeenCalledTimes(1);
  expect(adapter.stop).toHaveBeenCalledTimes(1);
  expect(adapter.remove).toHaveBeenCalledWith('file:///clip.m4a');
  expect(adapter.result).toHaveBeenCalledWith('result');
  expect(session.state.phase).toBe('done');
});

test('15-second cutoff follows the same submit path as manual stop', async () => {
  await session.start();
  await jest.advanceTimersByTimeAsync(15000);
  await session.finish();
  expect(adapter.submit).toHaveBeenCalledTimes(1);
  expect(adapter.result).toHaveBeenCalledWith('result');
});

test('permission denial records and uploads nothing', async () => {
  adapter.requestPermission.mockResolvedValue(false);
  await session.start();
  expect(session.state.error).toContain('Microphone');
  expect(adapter.prepare).not.toHaveBeenCalled();
  expect(adapter.submit).not.toHaveBeenCalled();
});

test('cancellation during preparation closes the recorder without starting it', async () => {
  const preparation = deferred<void>();
  adapter.prepare.mockReturnValue(preparation.promise);
  const starting = session.start();
  await jest.advanceTimersByTimeAsync(0);
  const cancelling = session.cancel();
  preparation.resolve();
  await Promise.all([starting, cancelling]);
  expect(adapter.record).not.toHaveBeenCalled();
  expect(adapter.stop).toHaveBeenCalledTimes(1);
  expect(adapter.submit).not.toHaveBeenCalled();
  expect(session.state.phase).toBe('idle');
});

test('cancellation aborts a request and ignores a late answer', async () => {
  const response = deferred<string>();
  adapter.submit.mockReturnValue(response.promise);
  await session.start();
  await jest.advanceTimersByTimeAsync(1500);
  const finishing = session.finish();
  await jest.advanceTimersByTimeAsync(0);
  await session.cancel();
  expect(adapter.submit.mock.calls[0][1].aborted).toBe(true);
  response.resolve('too late');
  await finishing;
  expect(adapter.result).not.toHaveBeenCalled();
  expect(session.state.phase).toBe('idle');
});

test('network failure clears the clip and permits a new recording', async () => {
  adapter.submit.mockRejectedValueOnce(new Error('Offline'));
  await session.start();
  await jest.advanceTimersByTimeAsync(1500);
  await session.finish();
  expect(session.state.error).toBe('Offline');
  expect(adapter.remove).toHaveBeenCalledWith('file:///clip.m4a');
  await session.start();
  expect(session.state.phase).toBe('recording');
});

test('very short recordings get a useful error without an upload', async () => {
  await session.start();
  await session.finish();
  expect(adapter.submit).not.toHaveBeenCalled();
  expect(session.state.error).toContain('at least a second');
});

test('cancelling a recording never uploads and clears the timer', async () => {
  await session.start();
  await session.cancel();
  await jest.advanceTimersByTimeAsync(20000);
  expect(adapter.submit).not.toHaveBeenCalled();
  expect(adapter.remove).toHaveBeenCalledWith('file:///clip.m4a');
});


test('failed native stop is retried and the clip is removed before reuse', async () => {
  adapter.stop.mockRejectedValueOnce(new Error('Native stop failed'));
  await session.start();
  await jest.advanceTimersByTimeAsync(1500);
  await session.finish();
  expect(adapter.stop).toHaveBeenCalledTimes(2);
  expect(adapter.remove).toHaveBeenCalledWith('file:///clip.m4a');
  expect(adapter.submit).not.toHaveBeenCalled();
  await session.start();
  expect(session.state.phase).toBe('recording');
});

test('native cutoff can use elapsed time even when JS timer callbacks were stalled', async () => {
  await session.start();
  jest.setSystemTime(Date.now() + 15000);
  expect(session.state.duration).toBe(0);
  expect(session.elapsed).toBe(15000);
  await session.finish();
  expect(adapter.submit).toHaveBeenCalledTimes(1);
});


test('permission prompt has a distinct state before native preparation', async () => {
  const permission = deferred<boolean>();
  adapter.requestPermission.mockReturnValue(permission.promise);
  const starting = session.start();
  await jest.advanceTimersByTimeAsync(0);
  expect(session.state.phase).toBe('permission');
  expect(adapter.prepare).not.toHaveBeenCalled();
  permission.resolve(true);
  await starting;
  expect(session.state.phase).toBe('recording');
});

test('staged recording waits for Identify and retries an upload without rerecording', async () => {
  session = new ListeningSession(adapter, false);
  await session.start();
  await jest.advanceTimersByTimeAsync(15000);
  expect(session.state.phase).toBe('staged');
  expect(adapter.submit).not.toHaveBeenCalled();
  adapter.submit.mockRejectedValueOnce(new Error('Offline'));
  await session.submit();
  expect(session.state.phase).toBe('staged');
  expect(adapter.remove).not.toHaveBeenCalled();
  await session.submit();
  expect(adapter.result).toHaveBeenCalledWith('result');
  expect(adapter.remove).toHaveBeenCalledWith('file:///clip.m4a');
});

test('discarding a staged upload deletes its cache copy without sending it', async () => {
  session = new ListeningSession(adapter, false);
  await session.stageFile('file:///selected.mp3');
  await session.cancel();
  expect(adapter.remove).toHaveBeenCalledWith('file:///selected.mp3');
  expect(adapter.submit).not.toHaveBeenCalled();
});


test('failed cleanup preserves old clip ownership and rejects incoming upload', async () => {
  session = new ListeningSession(adapter, false);
  await session.stageFile('file:///old.mp3');
  adapter.remove.mockImplementation(async uri => { if (uri === 'file:///old.mp3') { throw new Error('Disk error'); } });
  await session.cancel();
  expect(session.state.phase).toBe('error');
  await session.stageFile('file:///new.mp3');
  expect(session.state.phase).toBe('error');
  expect(adapter.remove).toHaveBeenCalledWith('file:///new.mp3');
  adapter.remove.mockResolvedValue(undefined);
  adapter.remove.mockClear();
  await session.cancel();
  expect(adapter.remove).toHaveBeenCalledWith('file:///old.mp3');
});
