/**
 * ResultsScreen — ranked list of identification results
 *
 * Two modes, depending on navigation params:
 *   - `results`: flat ranked list (single speaker, or user-filtered show)
 *   - `speakers` (+ optional `inferredShow`): one section per detected voice,
 *     with a banner naming the show inferred from cast co-occurrence
 *
 * Tapping a result navigates to the actor's full profile.
 */

import React, { useEffect, useState } from "react";
import { readLibrary, updateDiscovery, type Discovery } from "../storage/library";
import { consumerReady, consumerRequest } from '../api/consumer';
import { ui } from "../ui";
import { SafeAreaView } from "react-native-safe-area-context";
import {
  ScrollView,
  Share,
  Pressable,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from "react-native";
import { useNavigation, useRoute } from "@react-navigation/native";
import type {
  NativeStackNavigationProp,
  NativeStackScreenProps,
} from "@react-navigation/native-stack";

import { ResultCard } from "../components/ResultCard";
import { RelatedRoles } from '../components/RelatedRoles';
import type { IdentificationMatch, RootStackParamList } from "../types";

type Props    = NativeStackScreenProps<RootStackParamList, "Results">;
type Nav      = NativeStackNavigationProp<RootStackParamList, "Results">;

interface SpeakerSection {
  title: string;
  data: IdentificationMatch[];
}

export default function ResultsScreen(): React.JSX.Element {
  const navigation = useNavigation<Nav>();
  const { params } = useRoute<Props["route"]>();
  const { results, speakers, inferredShow, discoveryId } = params;
  const [saved, setSaved] = useState<Discovery | null>(null);
  const [notice, setNotice] = useState('');
  useEffect(() => {
    let active = true;
    if (discoveryId) { void readLibrary().then(rows => { if (active) { setSaved(rows.find(row => row.id === discoveryId && !row.deleted) ?? null); } }).catch(() => { if (active) { setNotice('Could not open the saved result.'); } }); }
    return () => { active = false; };
  }, [discoveryId]);
  const change = async (changes: Parameters<typeof updateDiscovery>[1]) => {
    if (!saved) { return; }
    try { setSaved(await updateDiscovery(saved, changes));
      if (changes.feedback && consumerReady()) { await consumerRequest('post', '/feedback', { discovery_id: saved.id, verdict: changes.feedback }); }
      setNotice(changes.feedback ? 'Thanks — your feedback has been saved.' : ''); }
    catch { setNotice('Could not save your change. Please try again.'); }
  };

  const handleActorPress = (actorId: number, actorName: string) => {
    navigation.navigate("ActorProfile", { actorId, actorName });
  };

  // Per-voice sections, in stable diarization-label order
  const sections: SpeakerSection[] | null = speakers
    ? Object.keys(speakers)
        .sort()
        .map((label, i) => ({ title: `Voice ${i + 1}`, data: speakers[label].filter(match => match.match_level !== "none") }))
    : null;

  const flatResults = (results ?? []).filter(match => match.match_level !== "none");
  const noResults = sections
    ? sections.every((s) => s.data.length === 0)
    : flatResults.length === 0;
  const topResult = flatResults[0];
  const isConfident = topResult?.match_level === "confident";

  return (
    <SafeAreaView edges={["bottom"]} style={styles.container}>
      <ScrollView contentContainerStyle={{ paddingBottom: 24, width: '100%', maxWidth: 520, alignSelf: 'center' }}>
      {/* Summary header */}
      <View style={styles.summaryHeader}>
        {noResults ? (
          <>
            <Text style={styles.summaryTitle}>No match found</Text>
            <Text style={styles.summarySubtitle}>
              This voice may not be in our growing catalogue yet. Try another short clip or explore the voices available.
            </Text>
          </>
        ) : sections ? (
          inferredShow ? (
            <>
              <Text style={styles.summaryTitle}>{inferredShow.title}</Text>
              <Text style={styles.summarySubtitle}>
                Show identified from{" "}
                {inferredShow.speakers_matched} of {inferredShow.speakers_total} voices
              </Text>
            </>
          ) : (
            <>
              <Text style={styles.summaryTitle}>Multiple voices</Text>
              <Text style={styles.summarySubtitle}>
                No single show matched every voice
              </Text>
            </>
          )
        ) : isConfident ? (
          <>
            <Text style={styles.summaryTitle}>A familiar voice, found.</Text>
            <Text style={styles.summarySubtitle}>
              Explore the character and the actor behind them.
            </Text>
            <Text style={styles.confidencePct}>Voice match · Experimental recognition</Text>
          </>
        ) : (
          <>
            <Text style={styles.summaryTitle}>Possible match</Text>
            <Text style={styles.summarySubtitle}>
              A candidate to explore, not a confirmed identification.
            </Text>
          </>
        )}
      </View>

      {/* Results list */}
      {!noResults && sections && (
        <View style={styles.list}>{sections.map(section => <View key={section.title}><Text style={styles.listHeader}>{section.title}</Text>{section.data.length ? section.data.map((item, index) => <ResultCard key={`${item.actor_id}-${item.character_name}-${index}`} match={item} rank={index + 1} onPress={id => handleActorPress(id, item.actor_name)} />) : <Text style={[ui.muted, { marginHorizontal: 18 }]}>No candidate for this voice.</Text>}</View>)}</View>
      )}
      {!noResults && !sections && (
        <View style={styles.list}>{flatResults.map((item, index) => <ResultCard key={`${item.actor_id}-${item.character_name}-${index}`} match={item} rank={index + 1} onPress={id => handleActorPress(id, item.actor_name)} />)}</View>
      )}

      {!!topResult?.character_id && <Pressable accessibilityRole="button" style={styles.touch} onPress={() => navigation.navigate('CatalogueDetail', { kind: 'characters', id: topResult.character_id!, title: topResult.character_name })}><Text style={[ui.link, { textAlign: 'center' }]}>Explore character & show →</Text></Pressable>}
      {!sections && topResult && <RelatedRoles key={`${topResult.actor_id}-${topResult.character_id ?? topResult.character_name}`} match={topResult} onActor={() => handleActorPress(topResult.actor_id, topResult.actor_name)} onCharacter={(id, title) => navigation.navigate('CatalogueDetail', { kind: 'characters', id, title })} />}
      {/* Actions */}
      <View style={styles.actions}>
        {saved && <><Text style={ui.muted}>In your Library</Text><View style={{ flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'space-between' }}><Pressable accessibilityRole="button" style={styles.touch} accessibilityState={{ selected: saved.favourite }} onPress={() => { void change({ favourite: !saved.favourite }); }}><Text style={ui.link}>{saved.favourite ? '♥ Favourite' : '♡ Add favourite'}</Text></Pressable><Pressable accessibilityRole="button" style={styles.touch} onPress={() => { const match = flatResults[0] ?? sections?.[0]?.data[0]; void Share.share({ message: match ? `I found ${match.character_name}, voiced by ${match.actor_name}${match.show_title ? ` in ${match.show_title}` : ''}, with Vazam. Experimental voice match.` : 'Discover anime voices with Vazam.' }).catch(() => setNotice('Sharing is unavailable. Please try again.')); }}><Text style={ui.link}>Share</Text></Pressable></View></>}
        {!noResults && saved && <><Text style={ui.muted}>Was this the voice you heard?</Text><View style={{ flexDirection: 'row', flexWrap: 'wrap', justifyContent: 'space-between' }}>{(['right', 'wrong', 'unsure'] as const).map(value => <Pressable key={value} style={styles.touch} accessibilityRole="button" accessibilityState={{ selected: saved.feedback === value }} onPress={() => { void change({ feedback: value }); }}><Text style={ui.link}>{saved.feedback === value ? '✓ ' : ''}{value === 'right' ? 'Right' : value === 'wrong' ? 'Wrong' : 'Not sure'}</Text></Pressable>)}</View></>}
        {notice ? <Text accessibilityLiveRegion="polite" style={ui.muted}>{notice}</Text> : null}
        {(noResults || saved?.feedback === 'wrong') && <View style={ui.panel}><Text style={ui.text}>Let’s narrow it down</Text><Text style={ui.muted}>Try 5–15 seconds of one character speaking, or check our catalogue. Some voices aren’t covered yet.</Text><Pressable accessibilityRole="button" style={styles.touch} onPress={() => navigation.navigate('ShowSearch')}><Text style={ui.link}>Choose a show</Text></Pressable><Pressable accessibilityRole="button" style={styles.touch} onPress={() => navigation.popTo('Main', { screen: 'Discover' })}><Text style={ui.link}>Explore available voices</Text></Pressable></View>}
        <TouchableOpacity
          style={styles.actionBtn}
          accessibilityRole="button"
          onPress={() => navigation.popTo('Main', { screen: 'Home', merge: true })}
        >
          <Text style={styles.actionBtnText}>Try again</Text>
        </TouchableOpacity>
      </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex:            1,
    backgroundColor: "#0a0a0e",
  },
  summaryHeader: {
    alignItems:   "center",
    paddingTop:   32,
    paddingBottom: 24,
    paddingHorizontal: 24,
    borderBottomWidth: 1,
    borderBottomColor: "#1C1C1E",
  },
  summaryTitle: {
    color:       "#FFFFFF",
    fontSize:    28,
    fontWeight:  "800",
    textAlign:   "center",
    marginBottom: 4,
  },
  summarySubtitle: {
    color:     "#AEAEB2",
    fontSize:  16,
    textAlign: "center",
  },
  confidencePct: {
    color:     "#34C759",
    fontSize:  14,
    marginTop: 6,
    fontWeight: "600",
  },
  list: {
    paddingTop:    12,
    paddingBottom: 24,
  },
  listHeader: {
    color:           "#8E8E93",
    fontSize:        13,
    fontWeight:      "600",
    textTransform:   "uppercase",
    letterSpacing:   0.5,
    marginHorizontal: 16,
    marginTop:       8,
    marginBottom:    8,
  },
  actions: {
    gap: 12,
    padding:      20,
    borderTopWidth:  1,
    borderTopColor:  "#1C1C1E",
  },
  actionBtn: {
    minHeight: 52,
    backgroundColor: "#1C1C1E",
    borderRadius:    12,
    paddingVertical: 14,
    alignItems:      "center",
  },
  actionBtnText: {
    color:      "#FFFFFF",
    fontSize:   16,
    fontWeight: "600",
  },
  touch: { minHeight: 48, minWidth: 48, justifyContent: 'center' },
});
