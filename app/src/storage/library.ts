import { cacheArtwork } from './artwork';
import { Platform } from 'react-native';
import { randomUUID } from 'expo-crypto';
import type { RootStackParamList } from '../types';

export interface Discovery {
  id: string; owner: string; createdAt: string; updatedAt: string;
  favourite: boolean; deleted: boolean; feedback: 'right' | 'wrong' | 'unsure' | null;
  result: RootStackParamList['Results'];
}
let ownerId = 'guest';
export function libraryOwner() { return ownerId; }
export function setLibraryOwner(owner: string) { ownerId = owner; }
let database: Promise<import('expo-sqlite').SQLiteDatabase> | undefined;
async function db() {
  if (!database) {
    database = import('./database').then(async ({ openDatabaseAsync }) => {
      const connection = await openDatabaseAsync('vazam-library.db');
      await connection.execAsync(`PRAGMA journal_mode = WAL;
        CREATE TABLE IF NOT EXISTS discoveries (id TEXT NOT NULL, owner TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY(owner,id));
        CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        PRAGMA user_version = 1;`);
      return connection;
    }).catch(error => { database = undefined; throw error; });
  }
  return database;
}
// Browser preview uses localStorage; installed Android uses SQLite.
export async function readLibrary(owner = libraryOwner()): Promise<Discovery[]> {
  const rows = Platform.OS === 'web'
    ? JSON.parse(localStorage.getItem(`vazam.library.${owner}`) ?? '[]') as Discovery[]
    : (await (await db()).getAllAsync<{body: string}>('SELECT body FROM discoveries WHERE owner = ?', owner)).map(row => JSON.parse(row.body) as Discovery);
  return rows.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}
export async function writeDiscovery(row: Discovery) {
  if (Platform.OS === 'web') {
    const rows = await readLibrary(row.owner);
    localStorage.setItem(`vazam.library.${row.owner}`, JSON.stringify([...rows.filter(item => item.id !== row.id), row]));
  } else {
    await (await db()).runAsync('INSERT INTO discoveries (id,owner,body) VALUES (?,?,?) ON CONFLICT(owner,id) DO UPDATE SET body=excluded.body', row.id, row.owner, JSON.stringify(row));
  }
}
export async function addDiscovery(result: RootStackParamList['Results'], owner = libraryOwner(), id = randomUUID()) {
  const existing = (await readLibrary(owner)).find(row => row.id === id);
  if (existing) { return existing; }
  const now = new Date().toISOString();
  const row: Discovery = { id, owner, createdAt: now, updatedAt: now, favourite: false, deleted: false, feedback: null, result };
  await writeDiscovery(row);
  const matches = result.results ?? Object.values(result.speakers ?? {}).flat();
  for (const match of matches) { if (match.image_url) { void cacheArtwork(match.image_url); } }
  return row;
}
export async function updateDiscovery(row: Discovery, changes: Partial<Pick<Discovery, 'favourite' | 'deleted' | 'feedback'>>) {
  const next = { ...row, ...changes, updatedAt: new Date().toISOString() };
  if (next.deleted) { next.result = {}; next.favourite = false; next.feedback = null; }
  await writeDiscovery(next);
  return next;
}
export async function clearLibrary(owner = libraryOwner()) {
  for (const row of await readLibrary(owner)) { await updateDiscovery(row, { deleted: true }); }
}
export async function removeOwner(owner: string) {
  if (Platform.OS === 'web') { localStorage.removeItem(`vazam.library.${owner}`); }
  else { await (await db()).runAsync('DELETE FROM discoveries WHERE owner = ?', owner); }
}
export async function preference(key: string, value?: string): Promise<string | null> {
  if (Platform.OS === 'web') {
    if (value !== undefined) { localStorage.setItem(`vazam.${key}`, value); }
    return localStorage.getItem(`vazam.${key}`);
  }
  const connection = await db();
  if (value !== undefined) { await connection.runAsync('INSERT INTO preferences (key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value', key, value); }
  return (await connection.getFirstAsync<{value: string}>('SELECT value FROM preferences WHERE key = ?', key))?.value ?? null;
}
