import { auth, consumerRequest } from '../api/consumer';
import { readLibrary, writeDiscovery, removeOwner, type Discovery } from './library';

let ongoing: Promise<void> | null = null;
export async function syncLibrary(owner: string) {
  if (owner === 'guest') { return; }
  if (ongoing) { await ongoing; return syncLibrary(owner); }
  const checkOwner = async () => {
    const session = await auth?.auth.getSession();
    if (session?.data.session?.user.id !== owner) { throw new Error('Account changed. Please sync again.'); }
  };
  ongoing = (async () => {
    await checkOwner();
    const local = await readLibrary(owner);
    for (let offset = 0; offset < local.length; offset += 100) {
      await checkOwner();
      await consumerRequest('post', '/library/sync', { items: local.slice(offset, offset + 100).map(row => ({ id: row.id, body: { result: row.result, favourite: row.favourite, feedback: row.feedback, createdAt: row.createdAt }, deleted: row.deleted, updated_at: row.updatedAt })) });
    }
    for (let offset = 0; ; offset += 100) {
      await checkOwner();
      const rows = await consumerRequest<{id: string; body: Partial<Pick<Discovery, 'result' | 'favourite' | 'feedback' | 'createdAt'>>; deleted: boolean; updated_at: string}[]>('get', `/library?offset=${offset}`);
      await checkOwner();
      // Re-read after network: do not overwrite a local edit made while syncing.
      const current = new Map((await readLibrary(owner)).map(row => [row.id, row]));
      for (const row of rows) {
        const existing = current.get(row.id);
        if (!existing || row.deleted || (!existing.deleted && Date.parse(row.updated_at) >= Date.parse(existing.updatedAt))) {
          await writeDiscovery({ result: {}, favourite: false, feedback: null, createdAt: row.updated_at, ...row.body, id: row.id, owner, deleted: row.deleted, updatedAt: row.updated_at });
        }
      }
      if (rows.length < 100) { break; }
    }
  })();
  try { await ongoing; } finally { ongoing = null; }
}
export async function mergeGuestLibrary(owner: string) {
  if (owner === 'guest') { return; }
  const existing = new Map((await readLibrary(owner)).map(row => [row.id, row]));
  for (const row of await readLibrary('guest')) {
    const prior = existing.get(row.id);
    if (!row.deleted && !prior?.deleted && (!prior || row.updatedAt > prior.updatedAt)) { await writeDiscovery({ ...row, owner }); }
  }
  await syncLibrary(owner);
  await removeOwner('guest');
}
export async function finishSync() { await ongoing?.catch(() => undefined); }
