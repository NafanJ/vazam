import React from 'react';
import { ScrollView, Text, View } from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { ui } from '../ui';
export default function PrivacyScreen() {
  return <SafeAreaView edges={['bottom']} style={ui.page}><ScrollView contentContainerStyle={ui.content}>
    <Text style={ui.title}>You choose when to listen.</Text>
    <View style={ui.panel}><Text style={ui.text}>What happens to a recording?</Text><Text style={ui.muted}>Listen records up to 15 seconds through your microphone. Stopping automatically uploads the clip over HTTPS for voice recognition. Advanced → Review before identifying lets you choose when to upload instead. Files you choose to upload are copied temporarily; Vazam never removes your original file.</Text></View>
    <View style={ui.panel}><Text style={ui.text}>Temporary audio</Text><Text style={ui.muted}>Query recordings and separated vocal tracks are removed after recognition or cancellation. Abandoned server files are swept after 15 minutes while the worker is running. Operational job results are kept for up to 24 hours to recover interrupted sessions. Query audio is not added to the voice catalogue or used for training. The phone removes its temporary recording after a result or cancellation; failed manual uploads remain available to retry until discarded.</Text></View>
    <View style={ui.panel}><Text style={ui.text}>Your library and account</Text><Text style={ui.muted}>History, favourites and your feedback are stored on this phone without recordings. An optional email account lets you sync discovery metadata to Supabase. Guest discoveries only merge into an account when you choose to merge. Sign-out removes account copies from this phone. Delete individual discoveries or clear your library; sync to remove them from other devices. Settings → Delete account removes cloud discoveries, feedback and the account.</Text></View>
    <View style={ui.panel}><Text style={ui.text}>Your controls</Text><Text style={ui.muted}>Cancel before upload to discard the clip. With guest/account recognition, an uploaded job can finish while you leave the app; explicit cancellation stops processing. Private invitation requests use the earlier beta service and may finish on the server after you cancel. Revoke microphone access in Android Settings at any time.</Text></View>
    <View style={ui.panel}><Text style={ui.text}>Service information</Text><Text style={ui.muted}>Vazam and its network providers receive connection information such as your IP address. Supabase handles guest identity, optional email sign-in and cloud metadata. There are no advertising or analytics SDKs. Recognition is experimental. Contact support from Settings, or your inviter during private testing.</Text></View>
    <Text style={ui.muted}>Record programme audio and avoid private conversations. Updated 11 October 2026.</Text>
  </ScrollView></SafeAreaView>;
}
