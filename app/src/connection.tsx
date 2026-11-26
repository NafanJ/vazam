import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import * as SecureStore from 'expo-secure-store';
import { Platform } from 'react-native';
import type { Session } from '@supabase/supabase-js';
import { configureClient, normalizeServer, checkConnection } from './api/vazam';
import { API_ORIGIN, initializeAuth, publicConfig, setConsumerToken, type PublicConfig } from './api/consumer';
import { syncLibrary } from './storage/sync';
import { preference, setLibraryOwner } from './storage/library';

export interface Connection { server: string; token: string }
interface ConnectionState {
  ready: boolean; connection: Connection | null; session: Session | null; config: PublicConfig | null; accountError: string;
  connect: (connection: Connection) => Promise<void>; disconnect: () => Promise<void>; reconnect: () => Promise<void>;
}
const Context = createContext<ConnectionState | null>(null);
const KEY = 'vazam.beta.connection.v1';
export function ConnectionProvider({ children }: { children: React.ReactNode }) {
  const authSubscription = useRef<(() => void) | null>(null);
  const [ready, setReady] = useState(false);
  const [connection, setConnection] = useState<Connection | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [config, setConfig] = useState<PublicConfig | null>(null);
  const [accountError, setAccountError] = useState('');
  const acceptSession = useCallback((next: Session | null) => {
    setSession(next);
    if (!next) { setConnection(null); }
    setConsumerToken(next?.access_token ?? null);
    setLibraryOwner(next && !next.user.is_anonymous ? next.user.id : 'guest');
    if (next) { setConnection({ server: API_ORIGIN, token: next.access_token }); }
  }, []);
  const subscribeAuth = useCallback((client: ReturnType<typeof initializeAuth>) => {
    authSubscription.current?.();
    const { data } = client.auth.onAuthStateChange((_event, value) => acceptSession(value));
    authSubscription.current = () => data.subscription.unsubscribe();
  }, [acceptSession]);
  const reconnect = async () => {
    const next = await publicConfig(); setConfig(next);
    if (!next.guest_enabled) { return; }
    const client = initializeAuth(next);
    subscribeAuth(client);
    const current = await client.auth.getSession();
    if (current.error) { throw current.error; }
    const response = current.data.session ? current : await client.auth.signInAnonymously();
    if (response.error) { throw response.error; }
    acceptSession(response.data.session); setAccountError('');
  };
  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const saved = Platform.OS === 'web' ? null : await SecureStore.getItemAsync(KEY);
        if (saved && active) {
          const parsed = JSON.parse(saved) as Connection;
          if (typeof parsed.token === 'string' && parsed.token.length >= 32) {
            const valid = { server: normalizeServer(parsed.server), token: parsed.token };
            configureClient(valid); setConnection(valid);
          }
        }
        const cached = await preference('public-config');
        let next: PublicConfig;
        try { next = await publicConfig(); await preference('public-config', JSON.stringify(next)); }
        catch (error) { if (!cached) { throw error; } next = JSON.parse(cached) as PublicConfig; }
        if (!active) { return; }
        setConfig(next);
        if (next.guest_enabled) {
          const client = initializeAuth(next);
          subscribeAuth(client);
          const current = await client.auth.getSession();
          if (!current.data.session) {
            const response = await client.auth.signInAnonymously();
            if (response.error) { throw response.error; }
          } else { acceptSession(current.data.session); }
        }
      } catch (error) { if (active) { setAccountError(error instanceof Error ? error.message : 'Could not connect. Try again.'); } }
      finally { if (active) { setReady(true); } }
    })();
    return () => { active = false; authSubscription.current?.(); };
  }, [subscribeAuth, acceptSession]);
  const accountOwner = session && !session.user.is_anonymous ? session.user.id : null;
  useEffect(() => {
    if (!accountOwner) { return; }
    const owner = accountOwner;
    const sync = () => { void syncLibrary(owner).catch(() => undefined); };
    sync();
    const timer = setInterval(sync, 30000);
    return () => clearInterval(timer);
  }, [accountOwner]);
  const connect = async (next: Connection) => {
    const valid = { server: normalizeServer(next.server), token: next.token.trim() };
    await checkConnection(valid);
    if (Platform.OS !== 'web') { await SecureStore.setItemAsync(KEY, JSON.stringify(valid)); }
    setConsumerToken(null); configureClient(valid); setConnection(valid);
  };
  const disconnect = async () => {
    if (Platform.OS !== 'web') { await SecureStore.deleteItemAsync(KEY); }
    configureClient(null); setConnection(null);
  };
  return <Context.Provider value={{ ready, connection, session, config, accountError, connect, disconnect, reconnect }}>{children}</Context.Provider>;
}
export function useConnection() {
  const context = useContext(Context);
  if (!context) { throw new Error('ConnectionProvider is required'); }
  return context;
}
