import { syncLibrary, mergeGuestLibrary } from '../sync';
import { consumerRequest } from '../../api/consumer';
import { readLibrary, writeDiscovery, removeOwner, type Discovery } from '../library';
jest.mock('../../api/consumer', () => ({ auth: { auth: { getSession: jest.fn(async () => ({ data: { session: { user: { id: 'alice' } } } })) } }, consumerRequest: jest.fn() }));
jest.mock('../library', () => ({ readLibrary: jest.fn(), writeDiscovery: jest.fn(), removeOwner: jest.fn() }));
const row = (id: string, owner: string): Discovery => ({ id, owner, createdAt: '2026-10-11T00:00:00Z', updatedAt: '2026-10-11T00:00:00Z', result: {}, favourite: false, feedback: null, deleted: false });
test('merge waits for a new sync pass before removing guest discoveries', async () => {
  const rows: Record<string, Discovery[]> = { alice: [row('old', 'alice')], guest: [row('new', 'guest')] };
  jest.mocked(readLibrary).mockImplementation(async owner => [...rows[owner ?? 'guest']]);
  jest.mocked(writeDiscovery).mockImplementation(async value => { rows[value.owner] = [...rows[value.owner].filter(item => item.id !== value.id), value]; });
  jest.mocked(removeOwner).mockImplementation(async owner => { rows[owner] = []; });
  let release!: () => void;
  let entered!: () => void;
  const blocked = new Promise<void>(resolve => { release = resolve; });
  const started = new Promise<void>(resolve => { entered = resolve; });
  const uploaded: string[] = [];
  let first = true;
  jest.mocked(consumerRequest).mockImplementation(async (method, _path, data) => {
    if (method === 'post') {
      if (first) { first = false; entered(); await blocked; }
      uploaded.push(...(data as { items: { id: string }[] }).items.map(item => item.id));
      return {} as never;
    }
    return [] as never;
  });
  const automatic = syncLibrary('alice');
  await started;
  const merging = mergeGuestLibrary('alice');
  await Promise.resolve();
  expect(removeOwner).not.toHaveBeenCalled();
  release();
  await Promise.all([automatic, merging]);
  expect(uploaded).toContain('new');
  expect(rows.guest).toEqual([]);
});
