import React, { useEffect, useState } from 'react';
import { ActivityIndicator, FlatList, Pressable, Text, TextInput, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useNavigation } from '@react-navigation/native';
import type { NativeStackNavigationProp } from '@react-navigation/native-stack';
import { consumerRequest } from '../api/consumer';
import { Artwork } from '../components/Artwork';
import { AppSymbol } from '../components/AppSymbol';
import type { RootStackParamList } from '../types';
import { colors, ui } from '../ui';

type Kind = 'shows' | 'characters' | 'actors';
interface Entry { id: number; name?: string; title?: string; image_url?: string; actor_name?: string; show_title?: string; has_references?: boolean; reference_count?: number }
export default function DiscoverScreen() {
  const navigation = useNavigation<NativeStackNavigationProp<RootStackParamList>>();
  const [entries, setEntries] = useState<Entry[]>([]);
  const [query, setQuery] = useState('');
  const [kind, setKind] = useState<Kind>('shows');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [offset, setOffset] = useState(0);
  const [next, setNext] = useState<number | null>(null);
  useEffect(() => {
    let active = true;
    const timer = setTimeout(() => {
      consumerRequest<{items: Entry[]; next_offset: number | null}>('get', `/catalogue?kind=${kind}&q=${encodeURIComponent(query)}&offset=${offset}`).then(page => {
        if (active) { setEntries(previous => offset ? [...previous, ...page.items] : page.items); setNext(page.next_offset); }
      }).catch(reason => { if (active) { setError(reason.message); } }).finally(() => { if (active) { setLoading(false); } });
    }, query ? 250 : 0);
    return () => { active = false; clearTimeout(timer); };
  }, [kind, query, offset, attempt]);
  const restart = () => { setLoading(true); setError(''); setOffset(0); setEntries([]); setNext(null); };
  return <SafeAreaView style={ui.page}><View style={{ flexDirection: 'row', alignItems: 'center', paddingHorizontal: 18, gap: 16 }}><Pressable accessibilityRole="button" accessibilityLabel="Back to listening" style={{ minHeight: 52, minWidth: 48, justifyContent: 'center' }} onPress={() => navigation.navigate('Main', { screen: 'Home', merge: true })}><AppSymbol name="back" size={36} /></Pressable><Text style={ui.text}>Search voices</Text></View><FlatList contentContainerStyle={ui.content} data={entries} keyExtractor={entry => String(entry.id)}
    ListHeaderComponent={<View style={{ gap: 14 }}><Text style={ui.title}>Meet the voices.</Text><Text style={ui.muted}>Explore Japanese anime casts. Reference voices are experimental; metadata-only entries cannot be recognised yet.</Text><View style={{ flexDirection: 'row', gap: 24 }}>{(['shows', 'characters', 'actors'] as const).map(value => <Pressable key={value} accessibilityRole="tab" accessibilityState={{ selected: kind === value }} onPress={() => { restart(); setKind(value); setAttempt(n => n + 1); }}><Text style={kind === value ? ui.link : ui.muted}>{value[0].toUpperCase() + value.slice(1)}</Text></Pressable>)}</View><TextInput accessibilityLabel="Search catalogue" style={ui.input} placeholder={`Search ${kind}`} placeholderTextColor={colors.muted} value={query} onChangeText={value => { restart(); setQuery(value); }} />{error ? <View style={ui.panel}><Text style={ui.error}>{error}</Text><Pressable accessibilityRole="button" onPress={() => { setLoading(true); setError(''); setAttempt(value => value + 1); }}><Text style={ui.link}>Try again</Text></Pressable></View> : null}</View>}
    ListEmptyComponent={!loading && !error ? <Text style={ui.muted}>No entries match this search.</Text> : null}
    renderItem={({ item }) => <Pressable accessibilityRole="button" style={[ui.panel, { flexDirection: 'row' }]} onPress={() => kind === 'actors' ? navigation.navigate('ActorProfile', { actorId: item.id, actorName: item.name ?? 'Actor' }) : navigation.navigate('CatalogueDetail', { kind, id: item.id, title: item.name ?? item.title ?? 'Discover' })}><Artwork uri={item.image_url} label={item.name ?? item.title ?? '?'} /><View style={{ flex: 1, gap: 4 }}><Text style={ui.text}>{item.name ?? item.title}</Text>{item.actor_name && <Text style={ui.muted}>{item.actor_name}</Text>}{item.show_title && <Text style={ui.muted}>{item.show_title}</Text>}{kind !== 'actors' && <Text style={ui.label}>{item.has_references || item.reference_count ? 'Experimental reference voices' : 'Metadata only'}</Text>}</View></Pressable>}
    ListFooterComponent={loading ? <ActivityIndicator color={colors.accent} /> : next !== null && !error ? <Pressable accessibilityRole="button" onPress={() => { setLoading(true); setOffset(next); }}><Text style={ui.link}>Load more</Text></Pressable> : null}
  /></SafeAreaView>;
}
