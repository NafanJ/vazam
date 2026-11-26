import React from 'react';
import { fireEvent, render } from '@testing-library/react-native';
import { RelatedRoles } from '../RelatedRoles';
import { getActorProfile } from '../../api/vazam';
import type { IdentificationMatch } from '../../types';
jest.mock('../../api/vazam', () => ({ getActorProfile: jest.fn() }));
jest.mock('../Artwork', () => ({ Artwork: () => null }));
const match: IdentificationMatch = { actor_id: 1, actor_name: 'Example Actor', character_id: 10, character_name: 'Current role', show_title: 'Show A', confidence: .5, window_agreement: null, match_level: 'possible' };

test('credit failure preserves the result and retry shows distinct other roles with working links', async () => {
  const current = { character_id: 10, character_name: 'Current role', show_title: 'Show A', media_type: null, year: null, image_url: null };
  const other = { ...current, character_id: 20, character_name: 'Other role', show_title: 'Show B' };
  jest.mocked(getActorProfile).mockRejectedValueOnce(new Error('Offline')).mockResolvedValueOnce({ id: 1, name: 'Example Actor', bio: null, image_url: null, anilist_id: null, filmography: [current, other, other] });
  const onCharacter = jest.fn();
  const onActor = jest.fn();
  const screen = render(<RelatedRoles match={match} onCharacter={onCharacter} onActor={onActor} />);
  await screen.findByText('Couldn’t load other roles. Your match is still here.');
  fireEvent.press(screen.getByText('Retry actor credits'));
  await screen.findByText('Other role');
  expect(screen.queryByText('Current role')).toBeNull();
  expect(screen.getAllByText('Other role')).toHaveLength(1);
  expect(screen.getByText(/may not be available for voice recognition/)).toBeTruthy();
  fireEvent.press(screen.getByLabelText('Explore Other role in Show B'));
  expect(onCharacter).toHaveBeenCalledWith(20, 'Other role');
  fireEvent.press(screen.getByText('Explore Example Actor →'));
  expect(onActor).toHaveBeenCalledTimes(1);
});
