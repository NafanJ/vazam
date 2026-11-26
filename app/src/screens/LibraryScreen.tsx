import React, { useCallback, useState } from 'react';
import { Alert, FlatList, Pressable, StyleSheet, Text, TextInput, useWindowDimensions, View } from 'react-native';
import { useFocusEffect, useNavigation } from '@react-navigation/native';
import type { NativeStackNavigationProp } from '@react-navigation/native-stack';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useConnection } from '../connection';
import { libraryOwner, clearLibrary, readLibrary, updateDiscovery, type Discovery } from '../storage/library';
import { Artwork } from '../components/Artwork';
import { AppSymbol } from '../components/AppSymbol';
import type { IdentificationMatch, RootStackParamList } from '../types';
import { colors, ui } from '../ui';

const matches = (row: Discovery) => (row.result.results ?? Object.values(row.result.speakers ?? {}).flat()).filter(match => match.match_level !== 'none');
export default function LibraryScreen() {
  const { session } = useConnection();
  const { width } = useWindowDimensions();
  const owner = session && !session.user.is_anonymous ? session.user.id : 'guest';
  const navigation = useNavigation<NativeStackNavigationProp<RootStackParamList>>();
  const [rows, setRows] = useState<Discovery[]>([]);
  const [search, setSearch] = useState('');
  const [section, setSection] = useState<'history' | 'favourites' | 'actors'>('history');
  const [error, setError] = useState('');
  const refresh = useCallback(() => {
    let active = true;
    void readLibrary(owner).then(value => { if (active && libraryOwner() === owner) { setRows(value); setError(''); } }).catch(() => { if (active) { setError('Could not open your library. Try again.'); } });
    return () => { active = false; };
  }, [owner]);
  useFocusEffect(refresh);
  const change = async (row: Discovery, changes: Parameters<typeof updateDiscovery>[1]) => {
    try { await updateDiscovery(row, changes); refresh(); } catch { setError('Could not save that change. Please try again.'); }
  };
  const visible = rows.filter(row => row.owner === owner && !row.deleted);
  const actors = Array.from(new Map(visible.flatMap(row => matches(row)).map(match => [match.actor_id, match])).values());
  const query = search.trim().toLowerCase();
  const history = visible.filter(row => (section !== 'favourites' || row.favourite) && (matches(row).map(match => `${match.character_name} ${match.actor_name} ${match.show_title ?? ''}`).join(' ') || 'No match found').toLowerCase().includes(query));
  const filteredActors = actors.filter(actor => actor.actor_name.toLowerCase().includes(query));
  const tileSize = Math.max(80, (Math.min(width, 480) - 48) / 2 - 24);
  type Item = { kind: 'discovery'; row: Discovery } | { kind: 'actor'; match: IdentificationMatch };
  const data: Item[] = section === 'actors' ? filteredActors.map(match => ({ kind: 'actor', match })) : history.map(row => ({ kind: 'discovery', row }));
  const listen = () => navigation.navigate('Main', { screen: 'Home', merge: true });
  const deleteRow = (row: Discovery) => Alert.alert('Delete discovery?', 'This removes the result from your library.', [{ text: 'Keep', style: 'cancel' }, { text: 'Delete', style: 'destructive', onPress: () => { void change(row, { deleted: true }); } }]);
  return <SafeAreaView style={styles.page}>
    <View style={styles.header}><Pressable accessibilityRole="button" accessibilityLabel="Settings" style={styles.touch} onPress={() => navigation.navigate('Settings')}><AppSymbol name="settings" /></Pressable><Text style={styles.title}>Library</Text><Pressable accessibilityRole="button" accessibilityLabel="Back to listening" style={styles.touch} onPress={listen}><AppSymbol name="mic" /></Pressable></View>
    <FlatList numColumns={2} columnWrapperStyle={{ gap: 12 }} contentContainerStyle={ui.content} data={data} keyExtractor={item => item.kind === 'actor' ? `actor-${item.match.actor_id}` : item.row.id}
      ListHeaderComponent={<View style={{ gap: 12, marginBottom: 8 }}>
        {([['history', 'Discoveries', visible.length], ['actors', 'Actors', actors.length], ['favourites', 'Favourites', visible.filter(row => row.favourite).length]] as const).map(([key, label, count]) => <Pressable key={key} accessibilityRole="button" accessibilityState={{ selected: section === key }} onPress={() => { setSection(key); setSearch(''); }} style={[styles.category, section === key && styles.selected]}><Text style={styles.categoryText}>{label}</Text><Text style={styles.count}>{count}</Text></Pressable>)}
        <Pressable accessibilityRole="button" style={styles.explore} onPress={() => navigation.navigate('Discover')}><Text style={ui.link}>Explore characters & casts →</Text></Pressable>
        <Text style={styles.title}>{section === 'history' ? 'Recent' : section === 'actors' ? 'Actors in your discoveries' : 'Favourites'}</Text>
        {section === 'actors' && <Text style={ui.muted}>Includes actors from possible matches. These are suggestions, not confirmed identifications.</Text>}
        <TextInput accessibilityLabel="Search library" placeholder={section === 'actors' ? 'Find an actor' : 'Find a discovery'} placeholderTextColor={colors.muted} style={ui.input} value={search} onChangeText={setSearch} />
        {error ? <Pressable accessibilityRole="button" style={styles.touch} onPress={refresh}><Text style={ui.error}>{error}</Text></Pressable> : null}
      </View>}
      ListEmptyComponent={<View style={ui.panel}><Text style={ui.text}>{search ? 'No discoveries match your search.' : section === 'favourites' ? 'Keep your favourite voices here.' : section === 'actors' ? 'Find a voice to meet the actor behind it.' : 'Your next discovery starts with a voice.'}</Text><Text style={ui.muted}>{section === 'favourites' ? 'Add a favourite from a result to find it here.' : 'Your attempts appear here automatically.'}</Text><Pressable accessibilityRole="button" style={styles.touch} onPress={listen}><Text style={ui.link}>Start listening</Text></Pressable></View>}
      renderItem={({ item }) => {
        if (item.kind === 'actor') { return <Pressable accessibilityRole="button" style={styles.tile} onPress={() => navigation.navigate('ActorProfile', { actorId: item.match.actor_id, actorName: item.match.actor_name })}><View style={styles.actorPlaceholder}><Text style={styles.initial}>{item.match.actor_name.slice(0, 1)}</Text></View><Text style={styles.tileTitle}>{item.match.actor_name}</Text><Text style={ui.muted}>View actor profile</Text></Pressable>; }
        const row = item.row;
        const match = matches(row)[0];
        return <View style={styles.tile}>
          <Pressable accessibilityRole="button" accessibilityLabel={`Open ${match?.character_name ?? 'No match found'}`} onPress={() => navigation.navigate('Results', { ...row.result, discoveryId: row.id })}>
            <Artwork uri={match?.image_url} label={match?.character_name ?? '?'} size={tileSize} />
            <Text style={styles.tileTitle}>{match?.character_name ?? 'No match found'}</Text><Text style={ui.muted}>{match?.actor_name ?? 'Try another recording'}</Text><Text style={ui.muted}>{match ? match.match_level === 'possible' ? 'Possible match' : 'Voice match' : 'No identification'}</Text>
          </Pressable>
          <View style={styles.tileFooter}><Text style={styles.date}>{new Date(row.createdAt).toLocaleDateString(undefined, { day: 'numeric', month: 'short' })}{row.favourite ? ' · ♥' : ''}</Text><Pressable accessibilityRole="button" accessibilityLabel={`Options for ${match?.character_name ?? 'discovery'}`} style={styles.touch} onPress={() => Alert.alert('Discovery options', match?.character_name ?? 'No match found', [{ text: row.favourite ? 'Remove favourite' : 'Add favourite', onPress: () => { void change(row, { favourite: !row.favourite }); } }, { text: 'Delete', style: 'destructive', onPress: () => deleteRow(row) }, { text: 'Cancel', style: 'cancel' }])}><AppSymbol name="more" size={24} /></Pressable></View>
        </View>;
      }}
      ListFooterComponent={visible.length ? <Pressable accessibilityRole="button" style={styles.explore} onPress={() => Alert.alert('Clear your library?', 'Your history and favourites will be removed.', [{ text: 'Keep', style: 'cancel' }, { text: 'Clear library', style: 'destructive', onPress: () => { void clearLibrary(owner).then(refresh).catch(() => setError('Could not clear your library.')); } }])}><Text style={ui.link}>Clear library</Text></Pressable> : null}
    />
  </SafeAreaView>;
}
const styles = StyleSheet.create({
  page: { flex: 1, backgroundColor: '#1b1d20' },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: 18, paddingVertical: 8 },
  title: { color: '#fff', fontSize: 24, fontWeight: '700' },
  touch: { minWidth: 48, minHeight: 48, alignItems: 'center', justifyContent: 'center' },
  category: { minHeight: 62, backgroundColor: '#2b2e32', borderRadius: 12, padding: 16, flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', gap: 12 },
  selected: { borderLeftWidth: 4, borderLeftColor: '#1499ff' },
  categoryText: { color: '#fff', fontSize: 19, fontWeight: '600', flex: 1 },
  count: { color: colors.muted, fontSize: 20, fontWeight: '600' },
  explore: { minHeight: 48, justifyContent: 'center', paddingVertical: 8 },
  tile: { width: '48%', flexGrow: 0, backgroundColor: '#111518', borderRadius: 12, padding: 12, gap: 6 },
  tileTitle: { color: '#fff', fontSize: 16, fontWeight: '600', marginTop: 10 },
  tileFooter: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap' },
  date: { color: colors.muted, fontSize: 12 },
  actorPlaceholder: { height: 110, alignItems: 'center', justifyContent: 'center', backgroundColor: '#29323a', borderRadius: 10 },
  initial: { color: '#d4e7f6', fontSize: 40, fontWeight: '600' },
});
