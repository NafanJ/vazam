import React from 'react';
import { fireEvent, render } from '@testing-library/react-native';
import LibraryScreen from '../LibraryScreen';
import { readLibrary } from '../../storage/library';
import type { Discovery } from '../../storage/library';

jest.mock('../../components/Artwork', () => ({ Artwork: () => null }));
jest.mock('../../connection', () => ({ useConnection: () => ({ session: null }) }));
jest.mock('../../storage/library', () => ({ libraryOwner: () => 'guest', readLibrary: jest.fn(), updateDiscovery: jest.fn(), clearLibrary: jest.fn() }));
jest.mock('react-native-safe-area-context', () => jest.requireActual('react-native-safe-area-context/jest/mock').default);
const mockNavigate = jest.fn();
jest.mock('@react-navigation/native', () => ({ useNavigation: () => ({ navigate: mockNavigate }), useFocusEffect: (callback: () => void) => { const ReactModule = jest.requireActual('react'); ReactModule.useEffect(callback, [callback]); } }));

test('library opens discoveries, filters favourites and links actors/settings/listening without bottom tabs', async () => {
  const row: Discovery = { id: 'one', owner: 'guest', createdAt: '2026-10-12T01:00:00Z', updatedAt: '2026-10-12T01:00:00Z', favourite: false, deleted: false, feedback: null, result: { results: [{ actor_id: 149, actor_name: 'Mayumi Tanaka', character_id: 149, character_name: 'Luffy', show_title: 'ONE PIECE', confidence: .5, match_level: 'possible', window_agreement: null }] } };
  jest.mocked(readLibrary).mockResolvedValue([row]);
  const screen = render(<LibraryScreen />);
  await screen.findByLabelText('Open Luffy');
  expect(screen.getByText('Possible match')).toBeTruthy();
  fireEvent.press(screen.getByLabelText('Open Luffy'));
  expect(mockNavigate).toHaveBeenCalledWith('Results', { ...row.result, discoveryId: 'one' });
  fireEvent.press(screen.getByText('Favourites', { exact: true }));
  expect(screen.queryByLabelText('Open Luffy')).toBeNull();
  expect(screen.getByText('Keep your favourite voices here.')).toBeTruthy();
  fireEvent.press(screen.getByText('Actors', { exact: true }));
  fireEvent.press(screen.getByText('Mayumi Tanaka'));
  expect(mockNavigate).toHaveBeenCalledWith('ActorProfile', { actorId: 149, actorName: 'Mayumi Tanaka' });
  fireEvent.press(screen.getByLabelText('Settings'));
  expect(mockNavigate).toHaveBeenCalledWith('Settings');
  fireEvent.press(screen.getByLabelText('Back to listening'));
  expect(mockNavigate).toHaveBeenCalledWith('Main', { screen: 'Home', merge: true });
});
