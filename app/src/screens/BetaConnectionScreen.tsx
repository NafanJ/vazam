import { BUILD_LABEL } from '../buildInfo';
import React, { useState } from 'react';
import { ActivityIndicator, Pressable, ScrollView, Text, TextInput } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { useConnection } from '../connection';
import { ui, colors } from '../ui';
import type { RootStackParamList } from '../types';

export default function SettingsScreen({ navigation }: NativeStackScreenProps<RootStackParamList, 'BetaConnection'>) {
  const { connection, connect, disconnect } = useConnection();
  const [server, setServer] = useState(connection?.server ?? process.env.EXPO_PUBLIC_API_URL ?? 'https://vazam.nathanjoel.com');
  const [token, setToken] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const save = async () => {
    if (busy) { return; }
    setBusy(true); setError(null);
    try {
      await connect({ server, token });
      setToken('');
      navigation.goBack();
    } catch (failure) { setError(failure instanceof Error ? failure.message : 'Could not connect.'); }
    finally { setBusy(false); }
  };
  return <SafeAreaView edges={['bottom']} style={ui.page}><ScrollView contentContainerStyle={ui.content} keyboardShouldPersistTaps="handled">
    <Text accessibilityLabel="Installed app version" style={ui.muted}>{BUILD_LABEL}</Text>
    <Text style={ui.title}>{connection ? 'Connected to Vazam' : 'Your invitation starts here.'}</Text>
    <Text style={ui.muted}>Enter the address and access code from your beta invitation. Your code is stored securely on this phone.</Text>
    <Text style={ui.text}>Server address</Text>
    <TextInput accessibilityLabel="Server address" style={ui.input} placeholder="https://…" placeholderTextColor={colors.muted} autoCapitalize="none" autoCorrect={false} keyboardType="url" value={server} onChangeText={setServer} editable={!busy} />
    <Text style={ui.text}>Beta access code</Text>
    <TextInput accessibilityLabel="Beta access code" style={ui.input} placeholder="Paste your invitation code" placeholderTextColor={colors.muted} secureTextEntry autoCapitalize="none" autoCorrect={false} value={token} onChangeText={setToken} editable={!busy} />
    {error && <Text accessibilityRole="alert" style={ui.error}>{error}</Text>}
    <Pressable accessibilityRole="button" disabled={busy} style={ui.button} onPress={() => { void save(); }}>{busy ? <ActivityIndicator color={colors.bg} /> : <Text style={ui.buttonText}>Connect & continue</Text>}</Pressable>
    {connection && <Pressable accessibilityRole="button" disabled={busy} onPress={async () => {
      setBusy(true);
      try { await disconnect(); navigation.goBack(); }
      catch { setError('Could not remove the saved code. Please try again.'); }
      finally { setBusy(false); }
    }}><Text style={ui.link}>Disconnect & remove saved code</Text></Pressable>}
    <Pressable accessibilityRole="button" onPress={() => navigation.navigate('Privacy')}><Text style={ui.link}>Your audio & privacy</Text></Pressable>
  </ScrollView></SafeAreaView>;
}
