import React, { useEffect, useState } from 'react';
import { cacheArtwork } from '../storage/artwork';
import { Image, Pressable, Text, View } from 'react-native';
import { LinearGradient } from 'expo-linear-gradient';
import { ui, colors } from '../ui';
import type { IdentificationMatch } from '../types';

export function ResultCard({ match, rank, onPress }: {match: IdentificationMatch; rank: number; onPress?: (id: number) => void}) {
  const [image, setImage] = useState(match.image_url);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let active = true;
    if (match.image_url) { void cacheArtwork(match.image_url).then(uri => { if (active) { setImage(uri); } }); }
    return () => { active = false; };
  }, [match.image_url]);
  if (match.match_level === 'none') { return null; }
  const level = match.match_level === 'confident' ? colors.good : '#ffb020';
  return <Pressable accessibilityRole="button" accessibilityLabel={`${match.character_name}, voiced by ${match.actor_name}. ${match.match_level === 'confident' ? 'Voice match' : 'Possible match'}. Open actor profile.`}
    onPress={() => onPress?.(match.actor_id)} style={{ marginHorizontal: 18, marginVertical: 7, borderRadius: 22, overflow: 'hidden', backgroundColor: colors.panel, borderWidth: 1, borderColor: colors.line, borderLeftWidth: 4, borderLeftColor: level }}>
    <LinearGradient colors={['#241a33', '#120e1a']} style={{ height: rank === 1 ? 170 : 110 }}>
      {image && !failed ? <Image onError={() => setFailed(true)} source={{ uri: image }} style={{ width: '100%', height: '100%' }} resizeMode="cover" accessibilityIgnoresInvertColors /> : <Text style={{ position: 'absolute', right: 5, bottom: -20, fontSize: 140, color: '#ffffff12', fontWeight: '700' }}>{match.character_name[0]}</Text>}
      <LinearGradient colors={['transparent', colors.panel]} style={{ position: 'absolute', bottom: 0, width: '100%', height: 75 }} />
      {match.show_title && <Text style={{ position: 'absolute', top: 12, left: 12, color: colors.text, backgroundColor: '#0008', padding: 7, borderRadius: 9, fontSize: 11 }}>{match.show_title}</Text>}
      <Text style={{ position: 'absolute', right: 12, top: 46, color: '#101016', backgroundColor: level, borderRadius: 20, paddingVertical: 6, paddingHorizontal: 11, fontSize: 11, fontWeight: '700' }}>{match.match_level === 'confident' ? 'VOICE MATCH' : 'POSSIBLE MATCH'}</Text>
    </LinearGradient>
    <View style={{ padding: 18, paddingTop: 4, gap: 4 }}><Text style={[ui.title, { fontSize: 27 }]}>{match.character_name}</Text><Text style={ui.muted}>voiced by <Text style={{ color: colors.text, fontWeight: '600' }}>{match.actor_name}</Text></Text><Text style={[ui.muted, { marginTop: 8 }]}>Experimental match · View actor profile →</Text></View>
  </Pressable>;
}
