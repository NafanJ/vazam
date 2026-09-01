"""
test_show_inference.py — cast-graph show inference

Covers the vote_shows logic (pure), VazamPipeline.identify_show orchestration
(diarization and embeddings mocked), and db.get_shows_for_actors.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from db import VazamDB
from pipeline import (
    POSSIBLE_THRESHOLD,
    IdentificationResult,
    VazamPipeline,
    vote_shows,
)


# ── vote_shows ────────────────────────────────────────────────────────────────

class TestVoteShows:
    """Candidates are (actor_id, character_id, similarity).

    A candidate with no character link votes via its actor's casts; one with a
    character link votes only for that character's show.
    """

    def test_two_speakers_in_one_cast_win(self):
        candidates = {
            "SPEAKER_00": [(1, None, 0.80), (9, None, 0.75)],
            "SPEAKER_01": [(2, None, 0.78)],
        }
        actor_shows = {1: {100}, 2: {100}, 9: {200}}

        votes = vote_shows(candidates, actor_shows)

        assert votes[0].show_id == 100
        assert votes[0].n_speakers == 2
        assert votes[0].score == pytest.approx(0.80 + 0.78)
        # Show 200 explains only one speaker → ranked below
        assert votes[1].show_id == 200
        assert votes[1].n_speakers == 1

    def test_weak_candidates_do_not_vote(self):
        candidates = {
            "SPEAKER_00": [(1, None, POSSIBLE_THRESHOLD - 0.01)],
            "SPEAKER_01": [(2, None, 0.90)],
        }
        actor_shows = {1: {100}, 2: {100}}

        votes = vote_shows(candidates, actor_shows)
        assert votes[0].n_speakers == 1   # only the strong candidate voted

    def test_one_speaker_votes_once_per_show(self):
        """Two castmates matching the same speaker must not double-count it."""
        candidates = {"SPEAKER_00": [(1, None, 0.80), (2, None, 0.70)]}
        actor_shows = {1: {100}, 2: {100}}

        votes = vote_shows(candidates, actor_shows)
        assert votes[0].n_speakers == 1
        assert votes[0].score == pytest.approx(0.80)   # best similarity only

    def test_speaker_count_beats_score(self):
        candidates = {
            "SPEAKER_00": [(1, None, 0.55), (3, None, 0.99)],
            "SPEAKER_01": [(2, None, 0.55)],
        }
        # Show 100: two weak speakers; show 200: one very strong speaker
        actor_shows = {1: {100}, 2: {100}, 3: {200}}

        votes = vote_shows(candidates, actor_shows)
        assert votes[0].show_id == 100

    def test_actor_without_shows_is_ignored(self):
        candidates = {"SPEAKER_00": [(1, None, 0.90)]}
        assert vote_shows(candidates, {}) == []

    def test_empty(self):
        assert vote_shows({}, {}) == []

    # ── character-scoped voting ───────────────────────────────────────────────

    def test_character_match_votes_only_for_its_own_show(self):
        """A prolific actor's other casts must not ride along on a character hit.

        Actor 1 is in shows 100 and 200, but the matched character (10) belongs
        to show 100 — so show 200 gets no vote from this speaker.
        """
        candidates = {"SPEAKER_00": [(1, 10, 0.90)]}
        actor_shows = {1: {100, 200}}
        character_shows = {10: 100}

        votes = vote_shows(candidates, actor_shows, character_shows)

        assert [v.show_id for v in votes] == [100]

    def test_character_and_actor_candidates_mix(self):
        """Character-linked and unlinked candidates vote side by side."""
        candidates = {
            "SPEAKER_00": [(1, 10, 0.80)],     # character → show 100 only
            "SPEAKER_01": [(2, None, 0.78)],   # unlinked → all of actor 2's casts
        }
        actor_shows = {1: {100, 200}, 2: {100}}
        character_shows = {10: 100}

        votes = vote_shows(candidates, actor_shows, character_shows)

        assert votes[0].show_id == 100
        assert votes[0].n_speakers == 2
        assert len(votes) == 1   # show 200 never got a vote

    def test_unplaceable_character_does_not_fall_back_to_actor(self):
        """A character we can't map to a show is silent, not actor-scoped."""
        candidates = {"SPEAKER_00": [(1, 10, 0.90)]}
        assert vote_shows(candidates, {1: {100, 200}}, {}) == []


# ── VazamPipeline.identify_show ───────────────────────────────────────────────

def _emb(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(192).astype("float32")
    return v / np.linalg.norm(v)


def _row(actor_id: int, similarity: float) -> dict:
    return {
        "actor_id":    actor_id,
        "actor_name":  f"Actor {actor_id}",
        "voice_label": "Natural Voice",
        "similarity":  similarity,
    }


def _char_row(actor_id: int, character_id: int, similarity: float) -> dict:
    """A character-voice row — what the live DB actually returns."""
    return {**_row(actor_id, similarity), "character_id": character_id}


class TestIdentifyShow:

    def _make_pipeline(self, mock_db) -> VazamPipeline:
        # hf_token set so use_diarization is True; diarization itself is mocked
        return VazamPipeline(db=mock_db, hf_token="fake", use_vad=False)

    def test_show_inferred_and_speakers_reranked(self, tmp_wav):
        mock_db = MagicMock()
        # Global searches: speaker A → actor 1, speaker B → actor 2
        # Closed-set searches (with show_id): same winners, higher similarity
        mock_db.search_embeddings.side_effect = [
            [_row(1, 0.72), _row(9, 0.60)],   # SPEAKER_00 global
            [_row(2, 0.68)],                  # SPEAKER_01 global
            [_row(1, 0.72)],                  # SPEAKER_00 within show
            [_row(2, 0.68)],                  # SPEAKER_01 within show
        ]
        mock_db.get_shows_for_actors.return_value = {1: {100}, 2: {100}, 9: {200}}
        mock_db.get_show.return_value = {"id": 100, "title": "Cowboy Bebop"}

        p = self._make_pipeline(mock_db)
        speaker_embs = {"SPEAKER_00": _emb(0), "SPEAKER_01": _emb(1)}

        with (
            patch.object(p, "_speaker_embeddings", return_value=speaker_embs),
            patch("pipeline.isolate_vocals", side_effect=lambda path, **kw: path),
        ):
            inference, per_speaker = p.identify_show(tmp_wav)

        assert inference is not None
        assert inference.show_id == 100
        assert inference.show_title == "Cowboy Bebop"
        assert inference.speakers_matched == 2
        assert inference.speakers_total == 2

        assert set(per_speaker) == {"SPEAKER_00", "SPEAKER_01"}
        assert per_speaker["SPEAKER_00"][0].actor_id == 1

        # Re-rank calls must be restricted to the inferred show
        rerank_calls = mock_db.search_embeddings.call_args_list[2:]
        assert all(c.kwargs.get("show_id") == 100 for c in rerank_calls)

    def test_character_matches_vote_by_character_not_actor(self, tmp_wav):
        """Two characters from one show win, even when their actors share
        another show's cast between them.

        Actors 1 and 2 both also appear in show 200, so actor-scoped voting
        would have tied show 200 with show 100 on speaker count. Character
        scoping gives show 100 the only votes.
        """
        mock_db = MagicMock()
        mock_db.search_embeddings.side_effect = [
            [_char_row(1, 10, 0.72)],   # SPEAKER_00 global
            [_char_row(2, 11, 0.68)],   # SPEAKER_01 global
            [_char_row(1, 10, 0.80)],   # SPEAKER_00 within show
            [_char_row(2, 11, 0.75)],   # SPEAKER_01 within show
        ]
        mock_db.get_shows_for_actors.return_value = {}
        mock_db.get_shows_for_characters.return_value = {10: 100, 11: 100}
        mock_db.get_show.return_value = {"id": 100, "title": "Attack on Titan"}

        p = self._make_pipeline(mock_db)
        speaker_embs = {"SPEAKER_00": _emb(0), "SPEAKER_01": _emb(1)}

        with (
            patch.object(p, "_speaker_embeddings", return_value=speaker_embs),
            patch("pipeline.isolate_vocals", side_effect=lambda path, **kw: path),
        ):
            inference, _ = p.identify_show(tmp_wav)

        assert inference is not None
        assert inference.show_id == 100
        assert inference.speakers_matched == 2
        # Character-linked candidates never consult the actor cast graph
        mock_db.get_shows_for_actors.assert_called_once_with([])
        mock_db.get_shows_for_characters.assert_called_once_with([10, 11])

    def test_no_consensus_returns_global_results(self, tmp_wav):
        """Speakers from different casts → no show inferred, global results kept."""
        mock_db = MagicMock()
        mock_db.search_embeddings.side_effect = [
            [_row(1, 0.72)],   # SPEAKER_00 global
            [_row(2, 0.68)],   # SPEAKER_01 global
        ]
        mock_db.get_shows_for_actors.return_value = {1: {100}, 2: {200}}

        p = self._make_pipeline(mock_db)
        speaker_embs = {"SPEAKER_00": _emb(0), "SPEAKER_01": _emb(1)}

        with (
            patch.object(p, "_speaker_embeddings", return_value=speaker_embs),
            patch("pipeline.isolate_vocals", side_effect=lambda path, **kw: path),
        ):
            inference, per_speaker = p.identify_show(tmp_wav)

        assert inference is None
        assert per_speaker["SPEAKER_00"][0].actor_id == 1
        assert mock_db.search_embeddings.call_count == 2   # no re-rank calls

    def test_single_speaker_cannot_infer_show(self, tmp_wav):
        mock_db = MagicMock()
        mock_db.search_embeddings.side_effect = [[_row(1, 0.90)]]
        mock_db.get_shows_for_actors.return_value = {1: {100}}

        p = self._make_pipeline(mock_db)

        with (
            patch.object(p, "_speaker_embeddings", return_value={"SPEAKER_00": _emb(0)}),
            patch("pipeline.isolate_vocals", side_effect=lambda path, **kw: path),
        ):
            inference, per_speaker = p.identify_show(tmp_wav)

        assert inference is None
        assert set(per_speaker) == {"SPEAKER_00"}

    def test_diarization_unavailable_falls_back_to_identify(self, tmp_wav):
        mock_db = MagicMock()
        p = VazamPipeline(db=mock_db, hf_token="", use_vad=False, use_diarization=False)

        with patch.object(p, "identify", return_value=[
            IdentificationResult(1, "Actor 1", "Natural Voice", 0.9)
        ]) as mock_identify:
            inference, per_speaker = p.identify_show(tmp_wav, isolate=False)

        assert inference is None
        assert per_speaker["SPEAKER_00"][0].actor_id == 1
        mock_identify.assert_called_once()


# ── db.get_shows_for_actors ───────────────────────────────────────────────────

def test_get_shows_for_actors(db: VazamDB):
    a1 = db.add_actor("Steve Blum")
    a2 = db.add_actor("Wendee Lee")
    bebop = db.add_show("Cowboy Bebop")
    other = db.add_show("Digimon")

    db.add_character("Spike Spiegel", bebop, a1)
    db.add_character("Faye Valentine", bebop, a2)
    db.add_character("TK", other, a2)

    result = db.get_shows_for_actors([a1, a2])
    assert result == {a1: {bebop}, a2: {bebop, other}}


def test_get_shows_for_actors_empty(db: VazamDB):
    assert db.get_shows_for_actors([]) == {}
