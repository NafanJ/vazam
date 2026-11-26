import axios, { create } from 'axios';
import { checkConnection, configureClient, identify, listShows, normalizeServer } from '../vazam';

jest.mock('../consumer', () => ({ consumerReady: () => false }));

jest.mock('axios', () => {
  const actual = jest.requireActual('axios');
  return { ...actual, get: jest.fn(), create: jest.fn(() => ({
    post: jest.fn(), get: jest.fn(), defaults: { baseURL: '', headers: { common: {} } },
  })) };
});
const client = (create as jest.Mock).mock.results[0].value;
const token = 'test-invitation-code-with-32-characters';
beforeEach(() => { jest.clearAllMocks(); configureClient(null); });

test.each(['http://example.com', 'https://user:pass@example.com', 'https://example.com/admin', 'https://example.com/?code=secret'])('rejects an unsafe server address: %s', address => {
  expect(() => normalizeServer(address)).toThrow();
});
test('normalizes the HTTPS beta address', () => {
  expect(normalizeServer('https://example.com/beta/')).toBe('https://example.com');
});
test('unconfigured clients cannot make accidental localhost requests', async () => {
  await expect(identify({ audioPath: 'file:///clip.m4a' })).rejects.toThrow('Connect');
  expect(client.post).not.toHaveBeenCalled();
});
test('sends AAC/MPEG-4 audio, selected show, bearer code and cancellation', async () => {
  configureClient({ server: 'https://example.com', token });
  client.post.mockResolvedValue({ data: { results: [], speakers: null, show: null } });
  const append = jest.spyOn(FormData.prototype, 'append');
  const controller = new AbortController();
  await identify({ audioPath: 'file:///clip.m4a', showId: 4, signal: controller.signal });
  const [path, form, options] = client.post.mock.calls[0];
  expect(path).toBe('/identify');
  expect(form).toBeInstanceOf(FormData);
  expect(append).toHaveBeenCalledWith('audio', { uri: 'file:///clip.m4a', name: 'recording.m4a', type: 'audio/mp4' });
  expect(append).toHaveBeenCalledWith('show_id', '4');
  append.mockRestore();
  expect(options.signal).toBe(controller.signal);
  expect(client.defaults.baseURL).toBe('https://example.com/beta');
  expect(client.defaults.headers.common.Authorization).toBe(`Bearer ${token}`);
  configureClient(null);
  expect(client.defaults.headers.common.Authorization).toBeUndefined();
});
test('catalogue only uses the restricted beta route', async () => {
  configureClient({ server: 'https://example.com', token });
  client.get.mockResolvedValue({ data: [] });
  expect(await listShows()).toEqual([]);
  expect(client.get).toHaveBeenCalledWith('/catalogue');
});
test('validates an invitation without replacing the active client', async () => {
  configureClient({ server: 'https://existing.example', token });
  (axios.get as jest.Mock).mockResolvedValue({ data: { ready: true } });
  await checkConnection({ server: 'https://new.example', token });
  expect(client.defaults.baseURL).toBe('https://existing.example/beta');
});
