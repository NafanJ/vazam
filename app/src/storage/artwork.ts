import { Platform } from 'react-native';
import { digestStringAsync, CryptoDigestAlgorithm } from 'expo-crypto';
const inflight = new Map<string, Promise<string>>();
export function cacheArtwork(uri: string): Promise<string> {
  if (Platform.OS === 'web' || !uri.startsWith('https://')) { return Promise.resolve(uri); }
  const existing = inflight.get(uri);
  if (existing) { return existing; }
  const operation = (async () => {
    const { File, Directory, Paths } = await import('expo-file-system');
    const directory = new Directory(Paths.cache, 'vazam-artwork');
    directory.create({ idempotent: true, intermediates: true });
    const hash = await digestStringAsync(CryptoDigestAlgorithm.SHA256, uri);
    const file = new File(directory, hash);
    if (!file.exists) { await File.downloadFileAsync(uri, file, { idempotent: true }); }
    return file.uri;
  })().catch(() => uri).finally(() => inflight.delete(uri));
  inflight.set(uri, operation);
  return operation;
}
