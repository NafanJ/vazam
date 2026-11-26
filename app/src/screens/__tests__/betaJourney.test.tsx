import React from 'react';
import { act, fireEvent, render, waitFor } from '@testing-library/react-native';
import ShowSearchScreen from '../ShowSearchScreen';
import ResultsScreen from '../ResultsScreen';
import HomeScreen from '../HomeScreen';
import { listShows } from '../../api/vazam';
import { useRecorder } from '../../hooks/useRecorder';
import { TabRouter, CommonActions } from '@react-navigation/routers';

jest.mock('../../components/RecordingReview', () => ({ RecordingReview: () => null }));
jest.mock('../../hooks/usePendingRecognition', () => ({ usePendingRecognition: () => ({ stage: null, error: '', retry: jest.fn(), cancel: jest.fn() }) }));
jest.mock('../../api/consumer', () => ({ forgetJob: jest.fn(), cancelPendingJob: jest.fn(async () => {}), consumerReady: () => false }));
jest.mock('../../storage/library', () => ({ preference: jest.fn(async () => '1'), addDiscovery: jest.fn(async () => ({ id: 'saved' })), readLibrary: jest.fn(async () => []) }));
jest.mock('../../api/vazam', () => ({ listShows: jest.fn(), getActorProfile: jest.fn() }));
jest.mock('../../hooks/useRecorder', () => ({ useRecorder: jest.fn() }));
jest.mock('../../connection', () => ({ useConnection: () => ({ ready: true, connection: { server: 'https://example.test', token: 'test' } }) }));
jest.mock('react-native-safe-area-context', () => jest.requireActual('react-native-safe-area-context/jest/mock').default);
const mockNavigate = jest.fn();
const mockPopTo = jest.fn();
let mockParams: object = {};
jest.mock('@react-navigation/native', () => ({ useNavigation: () => ({ navigate: mockNavigate, popTo: mockPopTo, goBack: jest.fn() }), useRoute: () => ({ params: mockParams }) }));
const show = { id: 1, title: 'Example Show', characters: ['Example Character'], media_type: 'anime', year: null, image_url: null };
beforeEach(() => { jest.clearAllMocks(); });

test('catalogue recovers from network failure, filters characters, and returns selection', async () => {
  jest.mocked(listShows).mockRejectedValueOnce(new Error('Offline')).mockResolvedValueOnce([show]);
  const popTo = jest.fn();
  const screen = render(<ShowSearchScreen {...({ navigation: { popTo } } as unknown as React.ComponentProps<typeof ShowSearchScreen>)} />);
  await screen.findByText('Offline');
  fireEvent.press(screen.getByText('Try again'));
  await screen.findByText('Example Show');
  fireEvent.changeText(screen.getByLabelText('Search supported shows or characters'), 'absent');
  expect(screen.getByText('No supported voices match your search.')).toBeTruthy();
  fireEvent.changeText(screen.getByLabelText('Search supported shows or characters'), 'Example Character');
  fireEvent.press(screen.getByText('Example Show'));
  expect(popTo).toHaveBeenCalledWith('Main', { screen: 'Home', params: { selectedShow: show, mode: 'single' } });
});

test('home passes selected show into recording and routes its response to results', async () => {
  const start = jest.fn();
  const cancel = jest.fn();
  jest.mocked(useRecorder).mockReturnValue({ phase: 'idle', duration: 0, metering: undefined, error: null, start, stop: jest.fn(), cancel, submit: jest.fn(), upload: jest.fn() });
  const navigate = jest.fn();
  const setParams = jest.fn();
  const screen = render(<HomeScreen {...({ route: { params: { selectedShow: show } }, navigation: { navigate, setParams, addListener: () => () => {} } } as unknown as React.ComponentProps<typeof HomeScreen>)} />);
  expect(jest.mocked(useRecorder).mock.calls[0][0]).toBe(1);
  fireEvent.press(screen.getByLabelText('Start listening'));
  await waitFor(() => expect(start).toHaveBeenCalledTimes(1));
  const callback = jest.mocked(useRecorder).mock.calls[0][1];
  callback({ results: [], speakers: null, show: null });
  await waitFor(() => expect(navigate).toHaveBeenCalledWith('Results', { results: [], speakers: undefined, inferredShow: null, discoveryId: 'saved' }));
  fireEvent.press(screen.getByLabelText('Clear show filter'));
  expect(setParams).toHaveBeenCalledWith({ selectedShow: undefined });
});

test('weak candidates are presented as no match, never as an actor identification', () => {
  mockParams = { results: [{ actor_id: 1, actor_name: 'Wrong Actor', character_name: 'Wrong Character', score: 0.1, match_level: 'none' }] };
  const screen = render(<ResultsScreen />);
  expect(screen.getByText('No match found')).toBeTruthy();
  expect(screen.queryByText('Wrong Actor')).toBeNull();
  fireEvent.press(screen.getByText('Try again'));
  expect(mockPopTo).toHaveBeenCalledWith('Main', { screen: 'Home', merge: true });
  fireEvent.press(screen.getByText('Explore available voices'));
  expect(mockPopTo).toHaveBeenCalledWith('Main', { screen: 'Discover' });
});

test('retry preserves an existing show filter through the installed tab router', () => {
  mockParams = { results: [] };
  const screen = render(<ResultsScreen />);
  fireEvent.press(screen.getByText('Try again'));
  const target = mockPopTo.mock.calls[0][1];
  const router = TabRouter({ initialRouteName: 'Home' });
  const config = { routeNames: ['Home', 'Library'], routeParamList: { Home: { selectedShow: show, mode: 'single' }, Library: undefined }, routeGetIdList: {} };
  const initial = router.getInitialState(config);
  const library = router.getRehydratedState(router.getStateForAction(initial, CommonActions.navigate('Library'), config)!, config);
  const retry = router.getRehydratedState(router.getStateForAction(library, CommonActions.navigate(target.screen, target.params, { merge: target.merge }), config)!, config);
  expect(retry.routes[retry.index].name).toBe('Home');
  expect(retry.routes[retry.index].params).toEqual({ selectedShow: show, mode: 'single' });
});

test('listening options change capture mode without navigating away or starting recording', async () => {
  const start = jest.fn();
  jest.mocked(useRecorder).mockReturnValue({ phase: 'idle', duration: 0, metering: undefined, error: null, start, stop: jest.fn(), cancel: jest.fn(), submit: jest.fn(), upload: jest.fn() });
  const setParams = jest.fn();
  const props = { route: { params: { selectedShow: show } }, navigation: { navigate: mockNavigate, setParams, addListener: () => () => {} } } as unknown as React.ComponentProps<typeof HomeScreen>;
  const screen = render(<HomeScreen {...props} />);
  fireEvent.press(screen.getByLabelText('Listening options'));
  fireEvent.press(screen.getByRole('radio', { name: /Several voices/ }));
  expect(setParams).toHaveBeenCalledWith({ mode: 'scene' });
  screen.rerender(<HomeScreen {...props} route={{ ...props.route, params: { selectedShow: show, mode: 'scene' } }} />);
  fireEvent(screen.getByLabelText('Review before identifying'), 'valueChange', true);
  fireEvent.press(screen.getByText('Done'));
  expect(jest.mocked(useRecorder).mock.calls.at(-1)?.[0]).toBeUndefined();
  expect(jest.mocked(useRecorder).mock.calls.at(-1)?.[2]).toEqual({ mode: 'scene', isolate: true, review: true });
  expect(start).not.toHaveBeenCalled();
  expect(mockNavigate).not.toHaveBeenCalled();
  expect(screen.getByText('Several voices · all shows')).toBeTruthy();
  await act(async () => {});
});

test('quiet home exposes library and search while upload stays in options', async () => {
  const upload = jest.fn();
  jest.mocked(useRecorder).mockReturnValue({ phase: 'idle', duration: 0, metering: undefined, error: null, start: jest.fn(), stop: jest.fn(), cancel: jest.fn(), submit: jest.fn(), upload });
  const screen = render(<HomeScreen {...({ route: {}, navigation: { navigate: mockNavigate, setParams: jest.fn(), addListener: () => () => {} } } as unknown as React.ComponentProps<typeof HomeScreen>)} />);
  expect(screen.getByText('Tap to identify')).toBeTruthy();
  expect(screen.queryByText('Upload audio')).toBeNull();
  expect(screen.queryByText('A familiar voice. A new discovery.')).toBeNull();
  fireEvent.press(screen.getByLabelText('Library'));
  expect(mockNavigate).toHaveBeenCalledWith('Library');
  fireEvent.press(screen.getByLabelText('Search characters and actors'));
  expect(mockNavigate).toHaveBeenCalledWith('Discover');
  fireEvent.press(screen.getByLabelText('Listening options'));
  fireEvent.press(screen.getByText('Upload audio'));
  expect(upload).toHaveBeenCalledTimes(1);
  expect(screen.queryByText('Upload audio')).toBeNull();
  await act(async () => {});
});

test('listening hides browsing, supports manual stop and releases local recording on cancel', async () => {
  const cancel = jest.fn(async () => {});
  const stop = jest.fn();
  jest.mocked(useRecorder).mockReturnValue({ phase: 'recording', duration: 3000, metering: -20, error: null, start: jest.fn(), stop, cancel, submit: jest.fn(), upload: jest.fn() });
  const screen = render(<HomeScreen {...({ route: {}, navigation: { navigate: mockNavigate, setParams: jest.fn(), addListener: () => () => {} } } as unknown as React.ComponentProps<typeof HomeScreen>)} />);
  expect(screen.getByText('Listening for a voice')).toBeTruthy();
  expect(screen.queryByLabelText('Library')).toBeNull();
  expect(screen.queryByLabelText('Listening options')).toBeNull();
  fireEvent.press(screen.getByLabelText('Stop recording'));
  expect(stop).toHaveBeenCalledTimes(1);
  fireEvent.press(screen.getByLabelText('Cancel recognition'));
  await waitFor(() => expect(cancel).toHaveBeenCalledTimes(1));
});
