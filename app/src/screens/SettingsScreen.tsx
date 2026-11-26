import React, { useState } from 'react';
import { ActivityIndicator, Alert, Linking, Pressable, ScrollView, Text, TextInput, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { BUILD_LABEL } from '../buildInfo';
import { useConnection } from '../connection';
import { auth, cancelPendingJob, consumerRequest, failureMessage } from '../api/consumer';
import { removeOwner } from '../storage/library';
import { finishSync, mergeGuestLibrary, syncLibrary } from '../storage/sync';
import { colors, ui } from '../ui';
import type { RootStackParamList } from '../types';

export default function SettingsScreen({ navigation }: NativeStackScreenProps<RootStackParamList, 'Settings'>) {
  const { ready, connection, session, config, accountError, reconnect } = useConnection();
  const [email, setEmail] = useState('');
  const [code, setCode] = useState('');
  const [verification, setVerification] = useState<'email' | 'email_change' | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [usage, setUsage] = useState<{ used: number; limit: number; resets_at: string } | null>(null);
  const permanent = session && !session.user.is_anonymous;
  const perform = async (task: () => Promise<void>) => {
    if (busy) { return; }
    setBusy(true); setNotice('');
    try { await task(); } catch (error) { setNotice(failureMessage(error)); } finally { setBusy(false); }
  };
  const send = async (existing: boolean) => {
    if (!auth) { throw new Error('Reconnect before signing in.'); }
    const address = email.trim();
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(address)) { throw new Error('Enter a valid email address.'); }
    const type = !existing && session?.user.is_anonymous ? 'email_change' : 'email';
    const response = type === 'email_change' ? await auth.auth.updateUser({ email: address }) : await auth.auth.signInWithOtp({ email: address, options: { shouldCreateUser: !existing } });
    if (response.error) { throw response.error; }
    setVerification(type); setNotice('Check your email for a sign-in code.');
  };
  const verify = async () => {
    if (!auth || !verification) { return; }
    const response = await auth.auth.verifyOtp({ email: email.trim(), token: code.trim(), type: verification });
    if (response.error) { throw response.error; }
    setCode(''); setVerification(null);
    const owner = response.data.user?.id;
    if (owner) { Alert.alert('Bring your discoveries?', 'Merge this phone’s guest history and favourites into your account?', [{ text: 'Keep separate', style: 'cancel' }, { text: 'Merge & sync', onPress: () => { void perform(async () => { await mergeGuestLibrary(owner); setNotice('Your discoveries are synced.'); }); } }]); }
  };
  const leave = async (deleting: boolean) => {
    if (!session || !auth) { return; }
    const owner = session.user.id;
    await finishSync();
    await cancelPendingJob();
    if (deleting) { await consumerRequest('delete', '/account'); }
    const response = await auth.auth.signOut({ scope: 'local' });
    if (response.error && !deleting) { throw response.error; }
    await removeOwner(owner);
    await reconnect();
    navigation.reset({ index: 0, routes: [{ name: 'Main', params: { screen: 'Home' } }] });
    setNotice(deleting ? 'Your account and cloud discoveries have been deleted.' : 'Signed out. Account discoveries have been removed from this phone.');
  };
  return <SafeAreaView style={ui.page}><ScrollView contentContainerStyle={ui.content} keyboardShouldPersistTaps="handled">
    <Text style={ui.title}>Make it yours.</Text><Text style={ui.muted}>{BUILD_LABEL}</Text>
    <View style={ui.panel}><Text style={ui.text}>{!ready ? 'Connecting…' : permanent ? session.user.email : connection ? session ? 'Listening as a guest' : 'Private invitation connected' : config?.guest_enabled ? 'Connection needed' : config ? 'Invitation required' : 'Connection unavailable'}</Text><Text style={ui.muted}>{permanent ? 'Sync your discoveries between devices.' : connection ? 'Your discoveries stay on this phone.' : config && !config.guest_enabled ? 'Connect with your private testing invitation to identify voices. You can browse the catalogue without connecting.' : 'Reconnect to identify voices. Your local discoveries are still available.'}</Text>
      {!permanent && config?.accounts_enabled && <><TextInput accessibilityLabel="Email address" autoCapitalize="none" autoCorrect={false} keyboardType="email-address" placeholder="you@example.com" placeholderTextColor={colors.muted} value={email} onChangeText={setEmail} style={ui.input} editable={!busy && !verification} />
        {verification ? <><TextInput accessibilityLabel="Email sign-in code" keyboardType="number-pad" autoComplete="one-time-code" value={code} onChangeText={setCode} placeholder="Email code" placeholderTextColor={colors.muted} style={ui.input} /><Pressable accessibilityRole="button" style={ui.button} disabled={busy} onPress={() => { void perform(verify); }}><Text style={ui.buttonText}>Verify code</Text></Pressable><Pressable accessibilityRole="button" disabled={busy} onPress={() => { setVerification(null); setCode(''); }}><Text style={ui.link}>Change email or resend</Text></Pressable></> : <><Pressable accessibilityRole="button" disabled={busy} onPress={() => { void perform(() => send(false)); }}><Text style={ui.link}>Create account with email</Text></Pressable><Pressable accessibilityRole="button" disabled={busy} onPress={() => { void perform(() => send(true)); }}><Text style={ui.link}>Sign in to an existing account</Text></Pressable></>}
      </>}
      {permanent && <><Pressable accessibilityRole="button" disabled={busy} onPress={() => { void perform(async () => { await syncLibrary(session.user.id); setNotice(`Synced ${new Date().toLocaleTimeString()}`); }); }}><Text style={ui.link}>Sync now</Text></Pressable><Pressable accessibilityRole="button" disabled={busy} onPress={() => Alert.alert('Merge guest discoveries?', 'This adds this phone’s guest history to your account.', [{ text: 'Cancel', style: 'cancel' }, { text: 'Merge', onPress: () => { void perform(() => mergeGuestLibrary(session.user.id)); } }])}><Text style={ui.link}>Merge guest discoveries</Text></Pressable><Pressable accessibilityRole="button" disabled={busy} onPress={() => Alert.alert('Sign out?', 'Sync first to keep recent discoveries. Account data will be removed from this phone.', [{ text: 'Stay', style: 'cancel' }, { text: 'Sign out', onPress: () => { void perform(() => leave(false)); } }])}><Text style={ui.link}>Sign out</Text></Pressable></>}
    </View>
    <View style={ui.panel}><Text style={ui.text}>Listening allowance</Text><Text style={ui.muted}>{usage ? `${usage.used} of ${usage.limit} used · resets ${new Date(usage.resets_at).toLocaleString()}` : `Free with fair limits${config ? ` · up to ${config.daily_limit} recognitions per day` : ''}. Invalid audio and infrastructure failures do not use your daily allowance.`}</Text>{session && <Pressable accessibilityRole="button" disabled={busy} onPress={() => { void perform(async () => setUsage(await consumerRequest('get', '/usage'))); }}><Text style={ui.link}>Check allowance</Text></Pressable>}</View>
    <View style={ui.panel}><Text style={ui.text}>Get a better match</Text><Text style={ui.muted}>Use 5–15 seconds of clear Japanese dialogue from a supported character. Keep the phone near the speaker. Avoid overlapping voices; choose Several voices in Listening options for a scene.</Text><Pressable accessibilityRole="button" onPress={() => { void Linking.openSettings(); }}><Text style={ui.link}>Microphone permission</Text></Pressable><Pressable accessibilityRole="button" onPress={() => navigation.navigate('Privacy')}><Text style={ui.link}>Your audio & privacy</Text></Pressable>{config?.support_email ? <Pressable accessibilityRole="button" onPress={() => { void Linking.openURL(`mailto:${config.support_email}?subject=Vazam%20support`); }}><Text style={ui.link}>Contact support</Text></Pressable> : <Text style={ui.muted}>Private testing support: contact your inviter.</Text>}</View>
    {busy && <ActivityIndicator color={colors.accent} />}{notice ? <Text accessibilityLiveRegion="polite" style={ui.text}>{notice}</Text> : null}
    {accountError && !session ? <Text style={ui.muted}>Guest connection unavailable. Your saved beta connection and local library still work.</Text> : null}
    {!session && (!config || config.guest_enabled) && <Pressable accessibilityRole="button" disabled={busy} onPress={() => { void perform(reconnect); }}><Text style={ui.link}>Retry connection</Text></Pressable>}
    {!session && <Pressable accessibilityRole="button" onPress={() => navigation.navigate('BetaConnection')}><Text style={ui.link}>Private testing invitation</Text></Pressable>}
    {permanent && <Pressable accessibilityRole="button" disabled={busy} onPress={() => Alert.alert('Delete your Vazam account?', 'Permanently deletes your account, synced library and feedback. This cannot be undone.', [{ text: 'Keep account', style: 'cancel' }, { text: 'Delete account', style: 'destructive', onPress: () => { void perform(() => leave(true)); } }])}><Text style={ui.error}>Delete account and cloud data</Text></Pressable>}
  </ScrollView></SafeAreaView>;
}
