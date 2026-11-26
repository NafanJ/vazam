import React, { useEffect, useState } from 'react';
import { ActivityIndicator, Pressable, ScrollView, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { consumerRequest } from '../api/consumer';
import { Artwork } from '../components/Artwork';
import { colors, ui } from '../ui';
import type { RootStackParamList } from '../types';
interface Character { id: number; name: string; image_url?: string; actor_id?: number; actor_name?: string; show_id?: number; show_title?: string; has_references?: boolean; samples?: number }
interface Detail extends Character { title?: string; cast?: Character[] }
export default function CatalogueDetailScreen({ route, navigation }: NativeStackScreenProps<RootStackParamList, 'CatalogueDetail'>) {
  const [detail, setDetail] = useState<Detail | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const { kind, id } = route.params;
  useEffect(() => {
    let active = true;
    consumerRequest<Detail>('get', `/${kind}/${id}`).then(value => { if (active) { setDetail(value); } }).catch(reason => { if (active) { setError(reason.message); } });
    return () => { active = false; };
  }, [kind, id, attempt]);
  return <SafeAreaView edges={['bottom']} style={ui.page}><ScrollView contentContainerStyle={ui.content}>
    {error ? <View style={ui.panel}><Text style={ui.error}>{error}</Text><Pressable accessibilityRole="button" onPress={() => { setError(''); setAttempt(n => n + 1); }}><Text style={ui.link}>Try again</Text></Pressable></View> : !detail ? <ActivityIndicator color={colors.accent} /> : <>
      <Artwork uri={detail.image_url} label={detail.name ?? detail.title ?? '?'} size={150} /><Text style={ui.title}>{detail.title ?? detail.name}</Text>
      {kind === 'characters' && <><Text style={ui.muted}>{detail.has_references ? 'Experimental voice reference available. Reference language and accuracy are still being audited.' : 'Metadata only — no recognition reference yet.'}</Text>{detail.actor_id && <Pressable accessibilityRole="button" onPress={() => navigation.push('ActorProfile', { actorId: detail.actor_id!, actorName: detail.actor_name ?? 'Voice actor' })}><Text style={ui.link}>Voiced by {detail.actor_name} →</Text></Pressable>}{detail.show_id && <Pressable accessibilityRole="button" onPress={() => navigation.push('CatalogueDetail', { kind: 'shows', id: detail.show_id!, title: detail.show_title ?? 'Show' })}><Text style={ui.link}>{detail.show_title} →</Text></Pressable>}</>}
      {detail.cast && <><Text style={ui.text}>Cast</Text>{detail.cast.map(character => <Pressable key={character.id} accessibilityRole="button" style={[ui.panel, { flexDirection: 'row' }]} onPress={() => navigation.push('CatalogueDetail', { kind: 'characters', id: character.id, title: character.name })}><Artwork uri={character.image_url} label={character.name} /><View style={{ flex: 1 }}><Text style={ui.text}>{character.name}</Text><Text style={ui.muted}>{character.actor_name}</Text><Text style={ui.label}>{character.samples ? 'Experimental reference' : 'Metadata only'}</Text></View></Pressable>)}</>}
    </>}
  </ScrollView></SafeAreaView>;
}
