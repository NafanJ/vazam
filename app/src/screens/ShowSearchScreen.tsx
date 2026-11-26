import React, { useEffect, useState } from 'react';
import { ActivityIndicator, FlatList, Pressable, Text, TextInput, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';
import { listShows } from '../api/vazam';
import { ui, colors } from '../ui';
import type { RootStackParamList, Show } from '../types';

type Props = NativeStackScreenProps<RootStackParamList, 'ShowSearch'>;
export default function ShowSearchScreen({ navigation }: Props) {
  const [query, setQuery] = useState('');
  const [shows, setShows] = useState<Show[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    listShows().then(value => { if (active) { setShows(value); } })
      .catch(failure => { if (active) { setError(failure.message); } })
      .finally(() => { if (active) { setLoading(false); } });
    return () => { active = false; };
  }, [attempt]);
  const filtered = shows.filter(show => `${show.title} ${show.characters.join(' ')}`.toLowerCase().includes(query.trim().toLowerCase()));
  return <SafeAreaView edges={['bottom']} style={ui.page}>
    <View style={{ padding: 24, gap: 16 }}>
      <Text style={ui.muted}>Only shows with voice references appear here. Coverage is limited to the characters listed; matches are experimental.</Text>
      <TextInput style={ui.input} accessibilityLabel="Search supported shows or characters" placeholder="Find a show or character" placeholderTextColor={colors.muted} value={query} onChangeText={setQuery} />
    </View>
    {loading ? <ActivityIndicator color={colors.accent} /> : error ? <View style={ui.content}><Text accessibilityRole="alert" style={ui.error}>{error}</Text><Pressable style={ui.button} accessibilityRole="button" onPress={() => { setLoading(true); setError(null); setAttempt(value => value + 1); }}><Text style={ui.buttonText}>Try again</Text></Pressable></View> :
      <FlatList data={filtered} contentContainerStyle={{ padding: 24, gap: 16 }} keyExtractor={show => String(show.id)}
        ListEmptyComponent={<Text style={ui.muted}>{query ? 'No supported voices match your search.' : 'No voices are ready yet. Please try again later.'}</Text>}
        renderItem={({ item }) => <Pressable style={ui.panel} accessibilityRole="button" onPress={() => navigation.popTo('Main', { screen: 'Home', params: { selectedShow: item, mode: 'single' } })}>
          <Text style={ui.text}>{item.title}</Text><Text style={ui.label}>{item.characters.length} CHARACTERS</Text><Text style={ui.muted}>{item.characters.join(' · ')}</Text>
        </Pressable>} />}
  </SafeAreaView>;
}
