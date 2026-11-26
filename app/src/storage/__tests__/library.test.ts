import { Platform } from 'react-native';
import { addDiscovery, readLibrary, updateDiscovery, clearLibrary, removeOwner, setLibraryOwner } from '../library';
jest.mock('expo-crypto', () => ({ randomUUID: jest.fn(() => 'stable-id') }));
const values = new Map<string, string>();
beforeAll(() => {
  Object.defineProperty(Platform, 'OS', { value: 'web', configurable: true });
  Object.defineProperty(global, 'localStorage', { value: { getItem: (key: string) => values.get(key) ?? null, setItem: (key: string, value: string) => values.set(key, value), removeItem: (key: string) => values.delete(key) }, configurable: true });
});
beforeEach(() => { values.clear(); setLibraryOwner('guest'); });
test('resumed job is saved once and keeps favourite state', async () => {
  const first = await addDiscovery({ results: [] }, 'guest', 'job-id');
  await updateDiscovery(first, { favourite: true });
  const repeated = await addDiscovery({ results: [] }, 'guest', 'job-id');
  expect(repeated.favourite).toBe(true);
  expect(await readLibrary()).toHaveLength(1);
});
test('account copies are isolated and signout removes only that owner', async () => {
  await addDiscovery({ results: [] }, 'alice', 'one');
  await addDiscovery({ results: [] }, 'bob', 'one');
  expect(await readLibrary()).toHaveLength(0);
  setLibraryOwner('alice');
  expect(await readLibrary()).toHaveLength(1);
  await removeOwner('alice');
  expect(await readLibrary('alice')).toHaveLength(0);
  expect(await readLibrary('bob')).toHaveLength(1);
});
test('delete and clear preserve tombstones without discovery metadata', async () => {
  const row = await addDiscovery({ inferredShow: { show_id: 1, title: 'Private history', speakers_matched: 1, speakers_total: 1, score: .9 } });
  await updateDiscovery(row, { favourite: true });
  await clearLibrary();
  const deleted = (await readLibrary())[0];
  expect(deleted.deleted).toBe(true);
  expect(deleted.result).toEqual({});
  expect(deleted.favourite).toBe(false);
});
