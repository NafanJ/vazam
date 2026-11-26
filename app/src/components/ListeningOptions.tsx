import React from 'react';
import { Modal, Pressable, ScrollView, StyleSheet, Switch, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { colors, ui } from '../ui';

interface Props {
  visible: boolean;
  mode: 'single' | 'scene';
  isolate: boolean;
  review: boolean;
  onMode: (mode: 'single' | 'scene') => void;
  onIsolate: (value: boolean) => void;
  onReview: (value: boolean) => void;
  onClose: () => void;
  selectedShow?: string;
  onChooseShow: () => void;
  onUpload: () => void;
  onSettings: () => void;
  onPrivacy: () => void;
}

export function ListeningOptions({ visible, mode, isolate, review, onMode, onIsolate, onReview, onClose, selectedShow, onChooseShow, onUpload, onSettings, onPrivacy }: Props) {
  return <Modal visible={visible} transparent animationType="none" onRequestClose={onClose}>
    <View style={styles.overlay}>
      <Pressable accessibilityRole="button" accessibilityLabel="Dismiss listening options" style={StyleSheet.absoluteFill} onPress={onClose} />
      <SafeAreaView edges={['bottom']} style={styles.sheet} accessibilityViewIsModal>
        <ScrollView contentContainerStyle={ui.content}>
          <View style={styles.heading}><Text accessibilityRole="header" style={[ui.title, { flex: 1 }]}>Listening options</Text><Pressable accessibilityRole="button" onPress={onClose} style={styles.close}><Text style={ui.link}>Done</Text></Pressable></View>
          <Text style={ui.muted}>Set up your next recording.</Text>
          <Pressable accessibilityRole="button" style={ui.button} onPress={onUpload}><Text style={ui.buttonText}>Upload audio</Text></Pressable>
          <Pressable accessibilityRole="button" style={ui.panel} onPress={onChooseShow}><Text style={ui.text}>{selectedShow && mode === 'single' ? selectedShow : 'Choose a show'}</Text><Text style={ui.muted}>Optional · narrow the search to one cast</Text></Pressable>
          {(['single', 'scene'] as const).map(value => <Pressable key={value} accessibilityRole="radio" accessibilityState={{ checked: mode === value }} onPress={() => onMode(value)} style={[ui.panel, mode === value && { borderColor: colors.accent }]}>
            <Text style={ui.text}>{mode === value ? '●' : '○'}  {value === 'single' ? 'One voice' : 'Several voices'}</Text>
            <Text style={ui.muted}>{value === 'single' ? 'Best for a short clip of one character speaking.' : 'Look for the cast in a scene. Searches across all shows.'}</Text>
          </Pressable>)}
          <View style={styles.setting}><View style={styles.copy}><Text style={ui.text}>Reduce background music</Text><Text style={ui.muted}>Separate dialogue before matching. This can take longer.</Text></View><Switch accessibilityLabel="Reduce background music" value={isolate} onValueChange={onIsolate} /></View>
          <View style={styles.setting}><View style={styles.copy}><Text style={ui.text}>Review before identifying</Text><Text style={ui.muted}>Listen to your recording before uploading it.</Text></View><Switch accessibilityLabel="Review before identifying" value={review} onValueChange={onReview} /></View>
          <Text style={ui.muted}>{review ? 'Your clip stays on this phone until you tap Identify.' : 'Stopping uploads your clip for recognition.'} Audio is deleted after processing. Matches are experimental.</Text>
          <Pressable accessibilityRole="button" style={styles.close} onPress={onPrivacy}><Text style={ui.link}>Your audio & privacy</Text></Pressable>
          <Pressable accessibilityRole="button" style={styles.close} onPress={onSettings}><Text style={ui.link}>Connection & settings</Text></Pressable>
        </ScrollView>
      </SafeAreaView>
    </View>
  </Modal>;
}
const styles = StyleSheet.create({
  overlay: { flex: 1, backgroundColor: '#000a', justifyContent: 'flex-end' },
  sheet: { maxHeight: '90%', backgroundColor: colors.bg, borderTopLeftRadius: 24, borderTopRightRadius: 24, borderWidth: 1, borderColor: colors.line },
  heading: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  close: { minWidth: 48, minHeight: 48, alignItems: 'center', justifyContent: 'center' },
  setting: { flexDirection: 'row', alignItems: 'center', gap: 16, minHeight: 64 },
  copy: { flex: 1, gap: 4 },
});
