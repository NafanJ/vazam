import React from 'react';
import { Pressable, Text } from 'react-native';
import { useAudioPlayer, useAudioPlayerStatus } from 'expo-audio';
import { ui } from '../ui';
export function RecordingReview({ uri }: { uri: string }) {
  const player = useAudioPlayer(uri);
  const status = useAudioPlayerStatus(player);
  return <Pressable accessibilityRole="button" onPress={() => {
    if (status.playing) { player.pause(); }
    else { if (status.didJustFinish) { void player.seekTo(0).then(() => player.play()); } else { player.play(); } }
  }}><Text style={ui.link}>{status.playing ? 'Pause recording' : 'Play recording'}</Text></Pressable>;
}
