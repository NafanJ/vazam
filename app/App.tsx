import React from 'react';
import CatalogueDetailScreen from './src/screens/CatalogueDetailScreen';
import BetaConnectionScreen from './src/screens/BetaConnectionScreen';
import { createBottomTabNavigator } from '@react-navigation/bottom-tabs';
import DiscoverScreen from './src/screens/DiscoverScreen';
import LibraryScreen from './src/screens/LibraryScreen';
import { NavigationContainer, DarkTheme } from '@react-navigation/native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { StatusBar } from 'expo-status-bar';
import HomeScreen from './src/screens/HomeScreen';
import ResultsScreen from './src/screens/ResultsScreen';
import ActorProfileScreen from './src/screens/ActorProfileScreen';
import ShowSearchScreen from './src/screens/ShowSearchScreen';
import SettingsScreen from './src/screens/SettingsScreen';
import PrivacyScreen from './src/screens/PrivacyScreen';
import { ConnectionProvider } from './src/connection';
import { colors } from './src/ui';
import type { RootStackParamList } from './src/types';

const Tabs = createBottomTabNavigator<RootStackParamList>();
function MainTabs() {
  return <Tabs.Navigator tabBar={() => null} screenOptions={{ headerShown: false }}>
    <Tabs.Screen name="Home" component={HomeScreen} options={{ title: 'Listen' }} />
    <Tabs.Screen name="Discover" component={DiscoverScreen} />
    <Tabs.Screen name="Library" component={LibraryScreen} />
  </Tabs.Navigator>;
}
const Stack = createNativeStackNavigator<RootStackParamList>();
const theme = { ...DarkTheme, colors: { ...DarkTheme.colors, background: colors.bg, card: colors.bg, primary: colors.accent, text: colors.text } };
export default function App() {
  return (
    <SafeAreaProvider>
      <ConnectionProvider>
        <NavigationContainer theme={theme}>
          <StatusBar style="light" />
          <Stack.Navigator screenOptions={{ headerStyle: { backgroundColor: colors.bg }, headerTintColor: colors.text, contentStyle: { backgroundColor: colors.bg } }}>
            <Stack.Screen name="Main" component={MainTabs} options={{ headerShown: false }} />
            <Stack.Screen name="CatalogueDetail" component={CatalogueDetailScreen} options={({ route }) => ({ title: route.params.title })} />
            <Stack.Screen name="BetaConnection" component={BetaConnectionScreen} options={{ title: 'Private testing' }} />
            <Stack.Screen name="Results" component={ResultsScreen} options={{ title: 'Your discovery' }} />
            <Stack.Screen name="ActorProfile" component={ActorProfileScreen} options={({ route }) => ({ title: route.params.actorName })} />
            <Stack.Screen name="ShowSearch" component={ShowSearchScreen} options={{ title: 'Voice catalogue', presentation: 'modal' }} />
            <Stack.Screen name="Settings" component={SettingsScreen} options={{ title: 'Settings' }} />
            <Stack.Screen name="Privacy" component={PrivacyScreen} options={{ title: 'Your audio & privacy' }} />
          </Stack.Navigator>
        </NavigationContainer>
      </ConnectionProvider>
    </SafeAreaProvider>
  );
}
