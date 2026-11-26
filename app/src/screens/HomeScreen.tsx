import React, { useEffect, useRef, useState } from 'react';
import { AccessibilityInfo, ActivityIndicator, Alert, Animated, AppState, Easing, Linking, Platform, Pressable, ScrollView, StyleSheet, Text, useWindowDimensions, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { addDiscovery, preference } from '../storage/library';
import { usePendingRecognition } from '../hooks/usePendingRecognition';
import { forgetJob, cancelPendingJob, consumerReady } from '../api/consumer';
import { RecordingReview } from '../components/RecordingReview';
import { ListeningOptions } from '../components/ListeningOptions';
import { AppSymbol } from '../components/AppSymbol';
import { useRecorder } from '../hooks/useRecorder';
import { useConnection } from '../connection';
import { colors, ui } from '../ui';
import type { BetaResult, RootStackParamList } from '../types';

type Props = NativeStackScreenProps<RootStackParamList, 'Home'>;
export default function HomeScreen({ route, navigation }: Props) {
  const { ready, connection } = useConnection();
  const { width, height } = useWindowDimensions();
  const [advanced, setAdvanced] = useState(false);
  const [review, setReview] = useState(false);
  const [isolate, setIsolate] = useState(true);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [foreground, setForeground] = useState(AppState.currentState === 'active');
  const [pulse] = useState(() => new Animated.Value(0));
  const optionsTrigger = useRef<React.ElementRef<typeof View>>(null);
  useEffect(() => {
    let active = true;
    void AccessibilityInfo.isReduceMotionEnabled().then(value => { if (active) { setReducedMotion(value); } });
    const subscription = AccessibilityInfo.addEventListener('reduceMotionChanged', setReducedMotion);
    return () => { active = false; subscription.remove(); };
  }, []);
  useEffect(() => {
    const subscription = AppState.addEventListener('change', state => setForeground(state === 'active'));
    return () => subscription.remove();
  }, []);
  const closeOptions = () => { setAdvanced(false); optionsTrigger.current?.focus(); };
  const mode = route.params?.mode ?? 'single';
  const selectedShow = route.params?.selectedShow;
  const receiveResult = (result: BetaResult) => {
    const params = { results: result.results ?? undefined, speakers: result.speakers ?? undefined, inferredShow: result.show };
    void addDiscovery(params, undefined, result.job_id).then(async row => {
      if (result.job_id) { await forgetJob(); }
      navigation.navigate('Results', { ...params, discoveryId: row.id });
    }).catch(() => {
      navigation.navigate('Results', params);
      Alert.alert('Result not saved', 'Your discovery is ready, but your phone could not save it to the library.');
    });
  };
  const { phase, duration, error, audioUri, stage, metering, start, stop, cancel, submit, upload } = useRecorder(mode === 'single' ? selectedShow?.id : undefined, receiveResult, { mode, isolate, review });
  const pending = usePendingRecognition(receiveResult, !['idle', 'done', 'error'].includes(phase));
  const busy = ['permission', 'preparing', 'recording', 'processing', 'cancelling'].includes(phase);
  const waiting = ['permission', 'preparing', 'processing', 'cancelling'].includes(phase);
  const staged = phase === 'staged';
  const active = busy || staged || Boolean(pending.stage);
  const diameter = Math.min(260, width * .62);
  const orbit = Math.min(380, width - 36);
  const level = metering === undefined ? 0 : Math.max(0, Math.min(1, (metering + 60) / 60));
  const pulsing = phase === 'recording' && !reducedMotion && foreground;
  useEffect(() => {
    pulse.setValue(0);
    if (!pulsing) { return; }
    const animation = Animated.loop(Animated.timing(pulse, {
      toValue: 1, duration: 1800, easing: Easing.linear,
      useNativeDriver: true, isInteraction: false,
    }));
    animation.start();
    return () => { animation.stop(); pulse.setValue(0); };
  }, [pulse, pulsing]);
  const stageLabel = ({ queued: 'Waiting for a recognition slot', loading_models: 'Preparing voice recognition', separating_audio: 'Separating dialogue from music', matching_voices: 'Comparing voices' } as Record<string, string>)[stage ?? ''];
  useEffect(() => navigation.addListener('blur', () => { setAdvanced(false); void cancel(); }), [navigation, cancel]);
  const cancelListening = async () => {
    // Release the local microphone before attempting any network cancellation.
    await cancel();
    if (pending.stage || pending.error) { await pending.cancel(); }
    else if (phase === 'processing') { await cancelPendingJob(); }
  };
  const requestCancel = () => { void cancelListening().catch(() => Alert.alert('Could not cancel recognition', 'Your microphone is stopped. Reconnect to cancel the server request.')); };
  const listen = () => {
    if (pending.stage) { return; }
    if (!connection) { navigation.navigate('Settings'); return; }
    if (phase === 'recording') { void stop(); return; }
    void preference('audio-disclosure').then(accepted => {
      if (accepted === '1') { void start(); return; }
      Alert.alert('Listen and identify', 'Vazam records up to 15 seconds and uploads the clip securely to identify the voice. Audio is temporary and is not used to train the catalogue. Record programme audio, not private conversations.', [
        { text: 'Not now', style: 'cancel' },
        { text: 'Continue', onPress: () => { void preference('audio-disclosure', '1').then(() => start()).catch(() => Alert.alert('Could not save your choice', 'Please try again.')); } },
      ]);
    }).catch(() => Alert.alert('Could not start', 'Your phone could not open app storage. Please try again.'));
  };
  return <SafeAreaView style={styles.page}>
    <ScrollView contentContainerStyle={[styles.content, { minHeight: Math.max(500, height - 64) }]}>
      <View style={styles.header}>
        {active ? <Pressable accessibilityRole="button" accessibilityLabel={staged ? 'Discard recording' : 'Cancel recognition'} style={styles.headerButton} onPress={requestCancel}><AppSymbol name="close" size={36} /></Pressable> : <Pressable accessibilityRole="button" accessibilityLabel="Library" style={styles.headerButton} onPress={() => navigation.navigate('Library')}><AppSymbol name="library" /><Text style={styles.navText}>Library</Text></Pressable>}
        <Text style={styles.wordmark}>Vazam</Text>
        {!active ? <Pressable ref={optionsTrigger} accessibilityRole="button" accessibilityLabel="Listening options" accessibilityState={{ expanded: advanced }} style={styles.headerButton} onPress={() => setAdvanced(true)}><AppSymbol name="more" size={32} /><Text style={styles.navText}>Options</Text></Pressable> : <View style={styles.headerButton} />}
      </View>
      <View style={styles.main}>
        {!active && <Text accessibilityRole="header" style={styles.title}>Tap to identify</Text>}
        <View style={[styles.orbit, { width: orbit, height: orbit }]}>
          {active && <><Animated.View pointerEvents="none" style={[styles.halo, { width: orbit, height: orbit, borderRadius: orbit / 2,
            opacity: pulsing ? pulse.interpolate({ inputRange: [0, .15, 1], outputRange: [0, .8, 0] }) : .5,
            transform: [{ scale: pulsing ? pulse.interpolate({ inputRange: [0, 1], outputRange: [.72, 1] }) : 1 }],
          }]} /><Animated.View pointerEvents="none" style={[styles.halo, { width: orbit * .78, height: orbit * .78, borderRadius: orbit, backgroundColor: '#35434b',
            opacity: reducedMotion ? 1 : .7 + level * .3,
            transform: [{ scale: pulsing ? pulse.interpolate({ inputRange: [0, .5, 1], outputRange: [1, 1.16, 1] }) : 1 }],
          }]} /></>}
          <Animated.View style={{ transform: [{ scale: pulsing ? pulse.interpolate({ inputRange: [0, .5, 1], outputRange: [1, 1.045, 1] }) : 1 }] }}>
          <Pressable accessibilityRole="button" accessibilityLabel={phase === 'recording' ? 'Stop recording' : connection ? 'Start listening' : 'Connect to the beta'} disabled={!ready || waiting || staged || Boolean(pending.stage) || Platform.OS === 'web'} onPress={listen} style={[styles.recordButton, { width: diameter, height: diameter, borderRadius: diameter / 2 }]}>
            {waiting || pending.stage ? <ActivityIndicator size="large" color="#fff" /> : <AppSymbol name="mic" size={96} />}
          </Pressable>
          </Animated.View>
        </View>
        {active && <View style={styles.status}>
          <Text accessibilityLiveRegion="polite" style={styles.title}>{phase === 'recording' ? 'Listening for a voice' : phase === 'permission' ? 'Allow microphone access' : phase === 'preparing' ? 'Opening microphone…' : phase === 'cancelling' ? 'Clearing recording…' : staged ? 'Recording ready' : 'Finding the voice…'}</Text>
          <Text style={styles.hint}>{phase === 'recording' ? 'Make sure your device can hear the dialogue clearly' : staged ? 'Listen back before identifying' : pending.stage ?? stageLabel ?? 'Keep Vazam open while we identify your recording'}</Text>
          {phase === 'recording' && <Text style={styles.hint}>{`0:${String(Math.floor(duration / 1000)).padStart(2, '0')} / 0:15 · tap the microphone to finish`}</Text>}
          {phase === 'processing' && consumerReady() && stage && <Text style={styles.hint}>Uploaded. You can return to Listen to check the result.</Text>}
        </View>}
        {!active && <>
          {selectedShow && mode === 'single' && <Pressable accessibilityRole="button" accessibilityLabel="Clear show filter" style={styles.filter} onPress={() => navigation.setParams({ selectedShow: undefined })}><Text style={styles.hint}>{selectedShow.title} · Clear</Text></Pressable>}
          {mode === 'scene' && <Text style={styles.hint}>Several voices · all shows</Text>}
          <Pressable accessibilityRole="button" accessibilityLabel="Search characters and actors" style={styles.search} onPress={() => navigation.navigate('Discover')}><AppSymbol name="search" size={28} /></Pressable>
          {!connection && ready && <Pressable accessibilityRole="button" style={styles.touch} onPress={() => navigation.navigate('Settings')}><Text style={ui.link}>Connect to start listening</Text></Pressable>}
        </>}
      </View>
      {staged && audioUri && <RecordingReview uri={audioUri} />}
      {staged && <Pressable accessibilityRole="button" accessibilityLabel="Identify recording" style={ui.button} onPress={() => { void submit(); }}><Text style={ui.buttonText}>Identify</Text></Pressable>}
      {(error || pending.error) && <View accessibilityLiveRegion="polite" style={ui.panel}><Text style={ui.error}>{error || pending.error}</Text>{error?.includes('Microphone') && <Pressable accessibilityRole="button" style={styles.touch} onPress={() => { void Linking.openSettings(); }}><Text style={ui.link}>Open Android Settings</Text></Pressable>}{pending.error && <><Pressable accessibilityRole="button" style={styles.touch} onPress={pending.retry}><Text style={ui.link}>Check again</Text></Pressable><Pressable accessibilityRole="button" style={styles.touch} onPress={requestCancel}><Text style={ui.link}>Cancel recognition</Text></Pressable></>}</View>}
      {Platform.OS === 'web' && <Text style={styles.preview}>Interface preview · recording is available in the Android app</Text>}
    </ScrollView>
    <ListeningOptions visible={advanced} mode={mode} isolate={isolate} review={review} onMode={value => navigation.setParams({ mode: value })} onIsolate={setIsolate} onReview={setReview} onClose={closeOptions}
      selectedShow={selectedShow?.title} onChooseShow={() => { closeOptions(); navigation.navigate(connection ? 'ShowSearch' : 'Settings'); }}
      onUpload={() => { closeOptions(); if (connection) { void upload(); } else { navigation.navigate('Settings'); } }}
      onSettings={() => { closeOptions(); navigation.navigate('Settings'); }} onPrivacy={() => { closeOptions(); navigation.navigate('Privacy'); }} />
  </SafeAreaView>;
}
const styles = StyleSheet.create({
  page: { flex: 1, backgroundColor: '#020e16' },
  content: { flexGrow: 1, padding: 18, gap: 16, maxWidth: 520, width: '100%', alignSelf: 'center' },
  header: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', minHeight: 68 },
  headerButton: { minWidth: 64, minHeight: 64, alignItems: 'center', justifyContent: 'center', gap: 4 },
  navText: { color: '#fff', fontWeight: '600', fontSize: 13 },
  wordmark: { color: '#9ba7af', fontSize: 15, fontWeight: '600' },
  main: { flex: 1, alignItems: 'center', justifyContent: 'center', paddingVertical: 28, gap: 14 },
  title: { color: '#fff', fontSize: 25, fontWeight: '700', textAlign: 'center' },
  orbit: { justifyContent: 'center', alignItems: 'center' },
  halo: { position: 'absolute', backgroundColor: '#1d3038' },
  recordButton: { backgroundColor: '#4c575f', borderWidth: 1, borderColor: '#65717a', alignItems: 'center', justifyContent: 'center' },
  status: { gap: 12, alignItems: 'center', width: '100%' },
  hint: { color: '#a8b0b7', fontSize: 15, lineHeight: 22, textAlign: 'center' },
  search: { marginTop: 18, width: 60, height: 60, borderRadius: 30, backgroundColor: '#253039', alignItems: 'center', justifyContent: 'center' },
  touch: { minHeight: 48, justifyContent: 'center' },
  filter: { minHeight: 48, justifyContent: 'center', paddingHorizontal: 12 },
  preview: { color: colors.muted, fontSize: 12, textAlign: 'center' },
});
