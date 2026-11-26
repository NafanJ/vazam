// The web preview uses localStorage; do not bundle the native SQLite worker.
export async function openDatabaseAsync(): Promise<import('expo-sqlite').SQLiteDatabase> {
  throw new Error('SQLite is only used by the installed mobile app.');
}
