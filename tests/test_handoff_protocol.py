"""
Tests for cortical_swarm.handoff_protocol — fully model-free.

Covers:
- BrainStemTransferPacket construction and fields
- HandoffSafetyState data model
- HandoffValidationResult data model
- BrainStemHandoffProtocol.overlap_hash() determinism
- BrainStemHandoffProtocol.state_hash() determinism
- BrainStemHandoffProtocol.create_packet() full logic
- BrainStemHandoffProtocol.validate_packet() — valid / error / warning cases
- Safety state derivation (caution_level, must_abstain)
- Serialization round-trip (to_dict / from_dict)
- Tamper detection
"""
import hashlib
import json
import pytest
import torch

from cortical_swarm.handoff_protocol import (
    BrainStemHandoffProtocol,
    BrainStemTransferPacket,
    HandoffSafetyState,
    HandoffValidationResult,
    HANDOFF_PROTOCOL_VERSION,
    _hash_json,
    _hash_tensor,
)
from cortical_swarm.state_compressor import CompressedState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_state(stem_id=0, chunk_id=0, claims=None, confidence=0.9, token_range=(0, 256)):
    return CompressedState(
        stem_id=stem_id,
        chunk_id=chunk_id,
        claims=claims or [],
        embeddings=torch.zeros(4, 128),
        token_range=token_range,
        confidence=confidence,
        metadata={},
    )


def make_packet(**kwargs):
    defaults = dict(
        source_stem_id=0,
        chunk_id=0,
        token_range=(0, 256),
        overlap_token_ids=[100, 101, 102],
        state=make_state(),
    )
    defaults.update(kwargs)
    return BrainStemHandoffProtocol.create_packet(**defaults)


# ---------------------------------------------------------------------------
# 1. Protocol constants
# ---------------------------------------------------------------------------

class TestProtocolConstants:
    def test_version_string_format(self):
        assert HANDOFF_PROTOCOL_VERSION == "brainstem-transfer/v1"

    def test_version_is_string(self):
        assert isinstance(HANDOFF_PROTOCOL_VERSION, str)


# ---------------------------------------------------------------------------
# 2. HandoffSafetyState
# ---------------------------------------------------------------------------

class TestHandoffSafetyState:
    def test_construction(self):
        ss = HandoffSafetyState(
            caution_level=0.3,
            must_abstain=False,
            unresolved_issue_count=2,
            unresolved_critical_issue_count=0,
        )
        assert ss.caution_level == 0.3
        assert ss.must_abstain is False
        assert ss.unresolved_issue_count == 2
        assert ss.unresolved_critical_issue_count == 0
        assert ss.reasons == []
        assert ss.active_guards == []

    def test_with_reasons_and_guards(self):
        ss = HandoffSafetyState(
            caution_level=0.9,
            must_abstain=True,
            unresolved_issue_count=5,
            unresolved_critical_issue_count=3,
            reasons=["semantic drift detected"],
            active_guards=["guard_1"],
        )
        assert ss.must_abstain is True
        assert len(ss.reasons) == 1
        assert len(ss.active_guards) == 1


# ---------------------------------------------------------------------------
# 3. HandoffValidationResult
# ---------------------------------------------------------------------------

class TestHandoffValidationResult:
    def test_valid_result(self):
        r = HandoffValidationResult(valid=True, errors=[], warnings=[])
        assert r.valid is True
        assert r.errors == []
        assert r.warnings == []

    def test_invalid_result(self):
        r = HandoffValidationResult(valid=False, errors=["bad hash"], warnings=["drift"])
        assert r.valid is False
        assert "bad hash" in r.errors


# ---------------------------------------------------------------------------
# 4. _hash_json and _hash_tensor helpers
# ---------------------------------------------------------------------------

class TestHashHelpers:
    def test_hash_json_deterministic(self):
        payload = {"a": 1, "b": [2, 3]}
        h1 = _hash_json(payload)
        h2 = _hash_json(payload)
        assert h1 == h2
        assert len(h1) == 64  # SHA256 hex

    def test_hash_json_different_inputs(self):
        assert _hash_json({"a": 1}) != _hash_json({"a": 2})

    def test_hash_tensor_deterministic(self):
        t = torch.tensor([1.0, 2.0, 3.0])
        assert _hash_tensor(t) == _hash_tensor(t)

    def test_hash_tensor_different_inputs(self):
        t1 = torch.tensor([1.0, 2.0])
        t2 = torch.tensor([1.0, 3.0])
        assert _hash_tensor(t1) != _hash_tensor(t2)

    def test_hash_json_key_order_independent(self):
        h1 = _hash_json({"z": 1, "a": 2})
        h2 = _hash_json({"a": 2, "z": 1})
        assert h1 == h2  # sort_keys=True


# ---------------------------------------------------------------------------
# 5. BrainStemHandoffProtocol.overlap_hash()
# ---------------------------------------------------------------------------

class TestOverlapHash:
    def test_deterministic(self):
        ids = [100, 101, 102]
        assert BrainStemHandoffProtocol.overlap_hash(ids) == BrainStemHandoffProtocol.overlap_hash(ids)

    def test_different_ids_different_hash(self):
        assert BrainStemHandoffProtocol.overlap_hash([1, 2, 3]) != BrainStemHandoffProtocol.overlap_hash([1, 2, 4])

    def test_returns_hex_string(self):
        h = BrainStemHandoffProtocol.overlap_hash([1, 2])
        assert isinstance(h, str)
        assert len(h) == 64

    def test_order_matters(self):
        assert BrainStemHandoffProtocol.overlap_hash([1, 2, 3]) != BrainStemHandoffProtocol.overlap_hash([3, 2, 1])


# ---------------------------------------------------------------------------
# 6. BrainStemHandoffProtocol.state_hash()
# ---------------------------------------------------------------------------

class TestStateHash:
    def test_deterministic(self):
        state = make_state()
        h1 = BrainStemHandoffProtocol.state_hash(state)
        h2 = BrainStemHandoffProtocol.state_hash(state)
        assert h1 == h2

    def test_different_stem_id_different_hash(self):
        s1 = make_state(stem_id=0)
        s2 = make_state(stem_id=1)
        assert BrainStemHandoffProtocol.state_hash(s1) != BrainStemHandoffProtocol.state_hash(s2)

    def test_different_chunk_id_different_hash(self):
        s1 = make_state(chunk_id=0)
        s2 = make_state(chunk_id=1)
        assert BrainStemHandoffProtocol.state_hash(s1) != BrainStemHandoffProtocol.state_hash(s2)

    def test_returns_hex_string(self):
        h = BrainStemHandoffProtocol.state_hash(make_state())
        assert isinstance(h, str) and len(h) == 64

    def test_different_embeddings_different_hash(self):
        s1 = make_state()
        s1.embeddings = torch.zeros(4, 128)
        s2 = make_state()
        s2.embeddings = torch.ones(4, 128)
        assert BrainStemHandoffProtocol.state_hash(s1) != BrainStemHandoffProtocol.state_hash(s2)


# ---------------------------------------------------------------------------
# 7. BrainStemHandoffProtocol.create_packet()
# ---------------------------------------------------------------------------

class TestCreatePacket:
    def test_returns_transfer_packet(self):
        p = make_packet()
        assert isinstance(p, BrainStemTransferPacket)

    def test_protocol_version_set(self):
        p = make_packet()
        assert p.protocol_version == HANDOFF_PROTOCOL_VERSION

    def test_source_stem_id_preserved(self):
        p = make_packet(source_stem_id=3)
        assert p.source_stem_id == 3

    def test_chunk_id_preserved(self):
        p = make_packet(chunk_id=7)
        assert p.chunk_id == 7

    def test_token_range_preserved(self):
        p = make_packet(token_range=(256, 512))
        assert p.token_range == (256, 512)

    def test_overlap_token_ids_preserved(self):
        ids = [10, 20, 30, 40]
        p = make_packet(overlap_token_ids=ids)
        assert p.overlap_token_ids == ids

    def test_overlap_size_correct(self):
        ids = [10, 20, 30]
        p = make_packet(overlap_token_ids=ids)
        assert p.overlap_size == 3

    def test_overlap_hash_correct(self):
        ids = [10, 20, 30]
        p = make_packet(overlap_token_ids=ids)
        assert p.overlap_hash == BrainStemHandoffProtocol.overlap_hash(ids)

    def test_state_hash_correct(self):
        state = make_state()
        p = make_packet(state=state)
        assert p.state_hash == BrainStemHandoffProtocol.state_hash(state)

    def test_state_confidence_preserved(self):
        state = make_state(confidence=0.75)
        p = make_packet(state=state)
        assert p.state_confidence == pytest.approx(0.75)

    def test_target_stem_id_optional(self):
        p = make_packet()
        assert p.target_stem_id is None

        p2 = make_packet(target_stem_id=5)
        assert p2.target_stem_id == 5

    def test_control_state_empty_by_default(self):
        p = make_packet()
        assert p.control_state == {}

    def test_control_state_preserved(self):
        ctrl = {"temperature": 0.7, "top_p": 0.9}
        p = make_packet(control_state=ctrl)
        assert p.control_state["temperature"] == pytest.approx(0.7)

    def test_provenance_has_timestamp(self):
        p = make_packet()
        assert "created_at_utc" in p.provenance

    def test_provenance_source_ids(self):
        state = make_state(stem_id=2, chunk_id=4)
        p = make_packet(source_stem_id=2, chunk_id=4, state=state)
        assert p.provenance["source_state_stem_id"] == 2
        assert p.provenance["source_state_chunk_id"] == 4

    def test_safety_state_caution_low_on_high_confidence(self):
        state = make_state(confidence=0.95)
        p = make_packet(state=state)
        # uncertainty = 1 - 0.95 = 0.05, no issues → caution ~ 0.05
        assert p.safety_state.caution_level < 0.2

    def test_safety_state_must_abstain_false_by_default(self):
        p = make_packet()
        assert p.safety_state.must_abstain is False

    def test_safety_state_must_abstain_true_on_critical_issues(self):
        class Issue:
            severity = 0.9
            description = "critical semantic drift"

        p = make_packet(
            coherence_issues=[Issue()],
            coherence_passed=False,
        )
        assert p.safety_state.must_abstain is True
        assert p.safety_state.unresolved_critical_issue_count == 1

    def test_safety_state_reasons_populated(self):
        class Issue:
            severity = 0.9
            description = "topic boundary violated"

        p = make_packet(coherence_issues=[Issue()], coherence_passed=False)
        assert "topic boundary violated" in p.safety_state.reasons

    def test_active_guards_set(self):
        p = make_packet(active_guards=["guard_a", "guard_b"])
        assert "guard_a" in p.safety_state.active_guards

    def test_state_claim_count(self):
        from moa_ir import Claim, Modality
        claims = [
            Claim(subject="a", predicate="b", object="c", modality=Modality.FACT, confidence=0.9),
            Claim(subject="x", predicate="y", object="z", modality=Modality.HYPOTHESIS, confidence=0.7),
        ]
        state = make_state(claims=claims)
        p = make_packet(state=state)
        assert p.state_claim_count == 2


# ---------------------------------------------------------------------------
# 8. BrainStemHandoffProtocol.validate_packet()
# ---------------------------------------------------------------------------

class TestValidatePacket:
    def test_valid_packet_passes(self):
        state = make_state()
        p = make_packet(state=state)
        result = BrainStemHandoffProtocol.validate_packet(p)
        assert result.valid is True
        assert result.errors == []

    def test_wrong_protocol_version_fails(self):
        p = make_packet()
        p.protocol_version = "brainstem-transfer/v0"
        result = BrainStemHandoffProtocol.validate_packet(p)
        assert not result.valid
        assert any("Protocol mismatch" in e for e in result.errors)

    def test_empty_overlap_fails(self):
        p = make_packet(overlap_token_ids=[])
        p.overlap_size = 0
        result = BrainStemHandoffProtocol.validate_packet(p)
        assert not result.valid
        assert any("Overlap must contain" in e for e in result.errors)

    def test_overlap_hash_mismatch_fails(self):
        p = make_packet(overlap_token_ids=[1, 2, 3])
        p.overlap_hash = "deadbeef" * 8  # 64 chars, wrong hash
        result = BrainStemHandoffProtocol.validate_packet(p)
        assert not result.valid
        assert any("hash mismatch" in e for e in result.errors)

    def test_state_hash_mismatch_fails(self):
        state = make_state()
        p = make_packet(state=state)
        p.state_hash = "00" * 32  # wrong hash
        result = BrainStemHandoffProtocol.validate_packet(p, expected_state=state)
        assert not result.valid
        assert any("State hash mismatch" in e for e in result.errors)

    def test_expected_source_stem_id_mismatch(self):
        p = make_packet(source_stem_id=0)
        result = BrainStemHandoffProtocol.validate_packet(p, expected_source_stem_id=5)
        assert not result.valid
        assert any("Source stem mismatch" in e for e in result.errors)

    def test_expected_overlap_size_mismatch_strict(self):
        p = make_packet(overlap_token_ids=[1, 2, 3])
        result = BrainStemHandoffProtocol.validate_packet(p, expected_overlap_size=5, strict=True)
        assert not result.valid

    def test_expected_overlap_size_mismatch_non_strict_is_warning(self):
        p = make_packet(overlap_token_ids=[1, 2, 3])
        result = BrainStemHandoffProtocol.validate_packet(p, expected_overlap_size=5, strict=False)
        assert result.valid  # no errors
        assert any("overlap size" in w.lower() for w in result.warnings)

    def test_negative_token_id_fails(self):
        p = make_packet(overlap_token_ids=[1, -1, 3])
        result = BrainStemHandoffProtocol.validate_packet(p)
        assert not result.valid
        assert any("non-negative" in e for e in result.errors)

    def test_must_abstain_creates_warning(self):
        class Issue:
            severity = 0.9
            description = "critical"

        p = make_packet(coherence_issues=[Issue()], coherence_passed=False)
        result = BrainStemHandoffProtocol.validate_packet(p, strict=True)
        assert any("abstain" in w.lower() or "abstention" in w.lower() for w in result.warnings)

    def test_chunk_id_mismatch_fails(self):
        state = make_state(chunk_id=3)
        p = make_packet(chunk_id=3, state=state)
        # Manually corrupt chunk_id
        p.chunk_id = 99
        result = BrainStemHandoffProtocol.validate_packet(p, expected_state=state)
        assert not result.valid


# ---------------------------------------------------------------------------
# 9. Serialization round-trip
# ---------------------------------------------------------------------------

class TestSerialization:
    def test_to_dict_produces_dict(self):
        p = make_packet()
        d = p.to_dict()
        assert isinstance(d, dict)

    def test_to_dict_has_all_fields(self):
        p = make_packet()
        d = p.to_dict()
        expected_keys = {
            "protocol_version", "source_stem_id", "target_stem_id",
            "chunk_id", "token_range", "overlap_token_ids", "overlap_size",
            "overlap_hash", "state_hash", "state_confidence", "state_claim_count",
            "control_state", "safety_state", "provenance",
        }
        assert expected_keys.issubset(d.keys())

    def test_from_dict_roundtrip(self):
        p = make_packet(source_stem_id=7, chunk_id=3, overlap_token_ids=[5, 6, 7])
        d = p.to_dict()
        p2 = BrainStemTransferPacket.from_dict(d)
        assert p2.source_stem_id == 7
        assert p2.chunk_id == 3
        assert p2.overlap_token_ids == [5, 6, 7]
        assert p2.protocol_version == HANDOFF_PROTOCOL_VERSION

    def test_from_dict_safety_state_preserved(self):
        p = make_packet()
        p2 = BrainStemTransferPacket.from_dict(p.to_dict())
        assert p2.safety_state.must_abstain == p.safety_state.must_abstain
        assert p2.safety_state.caution_level == pytest.approx(p.safety_state.caution_level)

    def test_token_range_preserved_as_tuple(self):
        p = make_packet(token_range=(128, 384))
        d = p.to_dict()
        p2 = BrainStemTransferPacket.from_dict(d)
        assert p2.token_range == (128, 384)

    def test_json_serializable(self):
        p = make_packet()
        d = p.to_dict()
        # Should not raise
        json_str = json.dumps(d)
        assert len(json_str) > 10


# ---------------------------------------------------------------------------
# 10. Tamper detection
# ---------------------------------------------------------------------------

class TestTamperDetection:
    def test_mutating_overlap_invalidates_hash(self):
        p = make_packet(overlap_token_ids=[1, 2, 3])
        p.overlap_token_ids[0] = 999
        result = BrainStemHandoffProtocol.validate_packet(p)
        assert not result.valid

    def test_mutating_state_hash_invalidates(self):
        state = make_state()
        p = make_packet(state=state)
        original_hash = p.state_hash
        p.state_hash = original_hash[:60] + "ffff"
        result = BrainStemHandoffProtocol.validate_packet(p, expected_state=state)
        assert not result.valid
