import React, { useEffect, useState } from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, View } from 'react-native';
import { getActorProfile } from '../api/vazam';
import type { FilmographyEntry, IdentificationMatch } from '../types';
import { Artwork } from './Artwork';
import { colors, ui } from '../ui';

export function RelatedRoles({ match, onActor, onCharacter }: { match: IdentificationMatch; onActor: () => void; onCharacter: (id: number, title: string) => void }) {
  const [roles, setRoles] = useState<FilmographyEntry[]>([]);
  const [state, setState] = useState<'loading' | 'ready' | 'error'>('loading');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    getActorProfile(match.actor_id).then(profile => {
      if (!active) { return; }
      const seen = new Set<string>();
      setRoles(profile.filmography.filter(role => {
        if (role.character_id === match.character_id && match.character_id != null) { return false; }
        if (role.character_name === match.character_name && role.show_title === match.show_title) { return false; }
        const key = `${role.character_name}:${role.show_title}`;
        if (seen.has(key)) { return false; }
        seen.add(key); return true;
      }).slice(0, 3));
      setState('ready');
    }).catch(() => { if (active) { setState('error'); } });
    return () => { active = false; };
  }, [match.actor_id, match.character_id, match.character_name, match.show_title, attempt]);
  return <View style={styles.section}>
    <Text accessibilityRole="header" style={styles.title}>Where you’ve heard this voice</Text>
    <Pressable accessibilityRole="button" style={styles.touch} onPress={onActor}><Text style={ui.link}>Explore {match.actor_name} →</Text></Pressable>
    {state === 'loading' ? <ActivityIndicator accessibilityLabel="Loading actor credits" color={colors.accent} /> : state === 'error' ? <View style={ui.panel}><Text style={ui.muted}>Couldn’t load other roles. Your match is still here.</Text><Pressable accessibilityRole="button" style={styles.touch} onPress={() => { setState('loading'); setAttempt(value => value + 1); }}><Text style={ui.link}>Retry actor credits</Text></Pressable></View> : roles.length ? <>
      <Text style={ui.muted}>Other catalogue credits. These roles may not be available for voice recognition yet.</Text>
      {roles.map(role => <Pressable key={`${role.character_name}:${role.show_title}`} accessibilityRole="button" accessibilityLabel={`Explore ${role.character_name}${role.show_title ? ` in ${role.show_title}` : ''}`} onPress={() => role.character_id ? onCharacter(role.character_id, role.character_name) : onActor()} style={styles.row}>
        <Artwork uri={role.image_url} label={role.character_name} size={56} /><View style={{ flex: 1, gap: 3 }}><Text style={ui.text}>{role.character_name}</Text><Text style={ui.muted}>{role.show_title ?? 'View actor credit'}</Text></View><Text style={ui.link}>→</Text>
      </Pressable>)}
    </> : <Text style={ui.muted}>No other roles in our catalogue yet. Open the actor profile to explore this credit.</Text>}
  </View>;
}
const styles = StyleSheet.create({
  section: { marginHorizontal: 18, marginVertical: 16, gap: 8 },
  title: { color: colors.text, fontSize: 21, fontWeight: '700' },
  row: { flexDirection: 'row', alignItems: 'center', gap: 12, backgroundColor: colors.panel, borderWidth: 1, borderColor: colors.line, borderRadius: 16, padding: 12 },
  touch: { minHeight: 48, justifyContent: 'center' },
});
