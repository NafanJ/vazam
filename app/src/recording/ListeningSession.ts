export type ListenPhase = 'idle' | 'permission' | 'staged' | 'preparing' | 'recording' | 'processing' | 'cancelling' | 'done' | 'error';
export interface ListenState { audioUri?: string | null; stage?: string; phase: ListenPhase; duration: number; error: string | null }
export interface RecorderAdapter<T> {
  requestPermission(): Promise<boolean>;
  prepare(): Promise<void>;
  record(): void;
  stop(): Promise<string | null>;
  remove(uri: string): Promise<void>;
  submit(uri: string, signal: AbortSignal): Promise<T>;
  changed(state: ListenState): void;
  result(value: T): void;
}

/** One owner for manual stop, native cutoff, cancellation and late responses. */
export class ListeningSession<T> {
  state: ListenState = { phase: 'idle', duration: 0, error: null };
  private generation = 0;
  private prepared = false;
  private nativeQueue: Promise<unknown> = Promise.resolve();
  private timer: ReturnType<typeof setInterval> | undefined;
  private request: AbortController | undefined;
  private uri: string | null = null;
  private started = 0;

  get clipUri() { return this.uri; }
  get elapsed() { return Math.max(0, Date.now() - this.started); }

  constructor(private adapter: RecorderAdapter<T>, private autoSubmit: boolean | (() => boolean) = true) {}

  private update(patch: Partial<ListenState>) {
    this.state = { ...this.state, ...patch };
    this.adapter.changed(this.state);
  }

  private native<R>(operation: () => Promise<R>): Promise<R> {
    const pending = this.nativeQueue.then(operation, operation);
    this.nativeQueue = pending.catch(() => undefined);
    return pending;
  }

  private clearTimer() { if (this.timer) { clearInterval(this.timer); this.timer = undefined; } }

  private async stopNative() {
    if (this.prepared) {
      this.uri = await this.adapter.stop();
      this.prepared = false;
    }
    return this.uri;
  }

  private async remove(uri: string | null) {
    if (uri) { await this.adapter.remove(uri); }
  }

  async start() {
    if (!['idle', 'done', 'error'].includes(this.state.phase)) { return; }
    const generation = ++this.generation;
    this.update({ phase: 'permission', duration: 0, error: null });
    try {
      await this.native(async () => {
        if (!await this.adapter.requestPermission()) {
          throw new Error('Microphone access is off. Allow it in Android Settings, then try again.');
        }
        if (generation !== this.generation) { return; }
        this.update({ phase: 'preparing' });
        // Retry any previous failed stop/deletion before acquiring a new clip.
        await this.remove(await this.stopNative());
        this.uri = null;
        await this.adapter.prepare();
        this.prepared = true;
        if (generation !== this.generation) { return; }
        this.adapter.record();
        this.started = Date.now();
        this.update({ phase: 'recording' });
        this.timer = setInterval(() => {
          if (this.state.phase !== 'recording') { return; }
          this.update({ duration: Math.min(15000, Date.now() - this.started) });
          if (this.state.duration >= 15000) { void this.finish(); }
        }, 100);
      });
    } catch (error) {
      if (generation === this.generation) {
        await this.cancel();
        this.update({ phase: 'error', error: error instanceof Error ? error.message : 'Could not start the microphone.' });
      }
    }
  }

  async finish() {
    if (this.state.phase !== 'recording') { return; }
    const generation = this.generation;
    this.clearTimer();
    this.update({ phase: 'processing' });
    let uri: string | null = null;
    try {
      uri = await this.native(() => this.stopNative());
      if (generation !== this.generation) { return; }
      if (!uri) { throw new Error('No recording was saved. Please try again.'); }
      if (Date.now() - this.started < 1000) { throw new Error('Listen for at least a second before stopping.'); }
      if (!(typeof this.autoSubmit === 'function' ? this.autoSubmit() : this.autoSubmit)) {
        this.update({ phase: 'staged' });
        uri = null; // Session owns the clip until Identify or Discard.
        return;
      }
      const controller = new AbortController();
      this.request = controller;
      const result = await this.adapter.submit(uri, controller.signal);
      await this.remove(uri);
      uri = null;
      if (generation !== this.generation) { return; }
      this.request = undefined;
      this.update({ phase: 'done' });
      this.adapter.result(result);
    } catch (error) {
      if (generation === this.generation) {
        if (this.prepared) {
          try { await this.native(async () => { await this.remove(await this.stopNative()); }); } catch { /* Retain ownership for cancel/retry. */ }
        }
        this.request = undefined;
        this.update({ phase: 'error', error: error instanceof Error ? error.message : 'Identification failed. Please try again.' });
      }
    } finally {
      try { await this.remove(uri); } catch {
        if (generation === this.generation) {
          this.update({ phase: 'error', error: 'Could not clear the temporary recording. Restart Vazam before listening again.' });
        }
      }
    }
  }

  async stageFile(uri: string) {
    if (!['idle', 'done', 'error'].includes(this.state.phase)) { await this.remove(uri); return; }
    const generation = this.generation + 1;
    await this.cancel();
    if (this.state.phase !== 'idle' || this.generation !== generation) { await this.remove(uri); return; }
    this.uri = uri;
    this.update({ phase: 'staged', duration: 0, error: null });
  }

  async submit() {
    if (this.state.phase !== 'staged' || !this.uri) { return; }
    const generation = this.generation;
    const uri = this.uri;
    this.update({ phase: 'processing', error: null });
    const controller = new AbortController();
    this.request = controller;
    try {
      const result = await this.adapter.submit(uri, controller.signal);
      await this.remove(uri);
      if (generation !== this.generation) { return; }
      this.uri = null;
      this.request = undefined;
      this.update({ phase: 'done' });
      this.adapter.result(result);
    } catch (error) {
      if (generation === this.generation) {
        this.request = undefined;
        // Keep the clip so a temporary network failure can be retried.
        this.update({ phase: 'staged', error: error instanceof Error ? error.message : 'Identification failed. Try again.' });
      }
    }
  }

  async cancel() {
    const generation = ++this.generation;
    this.clearTimer();
    this.request?.abort();
    this.request = undefined;
    this.update({ phase: 'cancelling', error: null });
    try {
      await this.native(async () => {
        const uri = await this.stopNative();
        await this.remove(uri);
        this.uri = null;
      });
      if (generation === this.generation) { this.update({ phase: 'idle', duration: 0 }); }
    } catch {
      if (generation === this.generation) {
        this.update({ phase: 'error', error: 'Could not close the recording. Restart Vazam before listening again.' });
      }
    }
  }

  async interrupt(message: string) {
    await this.cancel();
    this.update({ phase: 'error', error: message });
  }
}
