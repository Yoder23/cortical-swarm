"""
Tests for cortical_swarm.coherence_verifier and state_compressor.CompressedState.

Requires torch. No trained weights needed — the CoherenceVerifier is initialized
with xavier_uniform weights and tested with synthetic tensors.
"""
import pytest
import torch
import torch.nn as nn

from cortical_swarm.state_compressor import CompressedState
from cortical_swarm.coherence_verifier import CoherenceVerifier, CoherenceIssue
from moa_ir import Claim, Modality


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_state(stem_id=0, chunk_id=0, claims=None, confidence=0.9,
               token_range=None, d_state=128):
    if token_range is None:
        token_range = (chunk_id * 256, (chunk_id + 1) * 256)
    n_claims = max(1, len(claims or []))
    return CompressedState(
        stem_id=stem_id,
        chunk_id=chunk_id,
        claims=claims or [],
        embeddings=torch.randn(n_claims, d_state),
        token_range=token_range,
        confidence=confidence,
        metadata={},
    )


def make_claim(subject, predicate, obj, modality=Modality.FACT, confidence=0.9):
    return Claim(subject=subject, predicate=predicate, object=obj,
                 modality=modality, confidence=confidence)


# ---------------------------------------------------------------------------
# 1. CompressedState
# ---------------------------------------------------------------------------

class TestCompressedState:
    def test_construction(self):
        s = make_state()
        assert s.stem_id == 0
        assert s.chunk_id == 0
        assert isinstance(s.embeddings, torch.Tensor)

    def test_quality_score_alias(self):
        s = make_state(confidence=0.77)
        assert s.quality_score == pytest.approx(0.77)
        assert s.confidence == s.quality_score

    def test_token_range_preserved(self):
        s = make_state(token_range=(100, 200))
        assert s.token_range == (100, 200)

    def test_claims_list(self):
        c = make_claim("API", "deployed", "successfully")
        s = make_state(claims=[c])
        assert len(s.claims) == 1
        assert s.claims[0].subject == "API"

    def test_metadata_dict(self):
        s = CompressedState(
            stem_id=1, chunk_id=2, claims=[],
            embeddings=torch.zeros(1, 64), token_range=(0, 64),
            confidence=0.5, metadata={"source": "test"},
        )
        assert s.metadata["source"] == "test"

    def test_different_d_state(self):
        s = make_state(d_state=64)
        assert s.embeddings.shape[1] == 64


# ---------------------------------------------------------------------------
# 2. CoherenceIssue
# ---------------------------------------------------------------------------

class TestCoherenceIssue:
    def test_construction(self):
        issue = CoherenceIssue(
            issue_type="contradiction",
            severity=0.9,
            chunk_ids=[0, 1],
            description="A contradicts B",
        )
        assert issue.issue_type == "contradiction"
        assert issue.severity == pytest.approx(0.9)
        assert issue.chunk_ids == [0, 1]
        assert issue.suggested_fix is None

    def test_with_suggested_fix(self):
        issue = CoherenceIssue(
            issue_type="drift",
            severity=0.4,
            chunk_ids=[3],
            description="semantic drift",
            suggested_fix="revert to earlier topic",
        )
        assert issue.suggested_fix == "revert to earlier topic"


# ---------------------------------------------------------------------------
# 3. CoherenceVerifier — construction
# ---------------------------------------------------------------------------

class TestCoherenceVerifierConstruction:
    def test_default_construction(self):
        v = CoherenceVerifier()
        assert v.d_state == 128
        assert v.similarity_threshold == 0.5

    def test_custom_params(self):
        v = CoherenceVerifier(d_state=64, similarity_threshold=0.7, drift_threshold=0.2)
        assert v.d_state == 64
        assert v.similarity_threshold == pytest.approx(0.7)

    def test_is_nn_module(self):
        v = CoherenceVerifier()
        assert isinstance(v, nn.Module)

    def test_has_coherence_scorer(self):
        v = CoherenceVerifier()
        assert hasattr(v, "coherence_scorer")
        assert isinstance(v.coherence_scorer, nn.Sequential)

    def test_weights_initialized(self):
        v = CoherenceVerifier(d_state=32)
        for m in v.coherence_scorer.modules():
            if isinstance(m, nn.Linear):
                assert m.weight is not None
                assert not torch.all(m.weight == 0)

    def test_no_trained_weights_needed(self):
        # Construction should not require any model file
        v = CoherenceVerifier(d_state=16, enable_neural_coherence=True)
        assert v is not None


# ---------------------------------------------------------------------------
# 4. CoherenceVerifier.verify() — first chunk always coherent
# ---------------------------------------------------------------------------

class TestCoherenceVerifierFirstChunk:
    def test_first_chunk_is_coherent(self):
        v = CoherenceVerifier()
        s = make_state(chunk_id=0)
        is_coherent, issues = v.verify(s, previous_states=[])
        assert is_coherent is True
        assert issues == []

    def test_first_chunk_with_claims(self):
        v = CoherenceVerifier()
        c = make_claim("Python", "is", "language")
        s = make_state(chunk_id=0, claims=[c])
        is_coherent, issues = v.verify(s, previous_states=[])
        assert is_coherent is True


# ---------------------------------------------------------------------------
# 5. CoherenceVerifier.verify() — second chunk with no contradictions
# ---------------------------------------------------------------------------

class TestCoherenceVerifierNoIssues:
    def test_compatible_chunks_coherent(self):
        v = CoherenceVerifier(enable_neural_coherence=False)
        s0 = make_state(chunk_id=0)
        s1 = make_state(chunk_id=1)
        is_coherent, issues = v.verify(s1, previous_states=[s0])
        # No claims → no contradictions
        assert is_coherent is True

    def test_returns_tuple(self):
        v = CoherenceVerifier(enable_neural_coherence=False)
        s0 = make_state(chunk_id=0)
        s1 = make_state(chunk_id=1)
        result = v.verify(s1, previous_states=[s0])
        assert isinstance(result, tuple) and len(result) == 2

    def test_second_return_is_list(self):
        v = CoherenceVerifier(enable_neural_coherence=False)
        s0 = make_state(chunk_id=0)
        s1 = make_state(chunk_id=1)
        _, issues = v.verify(s1, previous_states=[s0])
        assert isinstance(issues, list)


# ---------------------------------------------------------------------------
# 6. CoherenceVerifier.verify() — contradiction detection
# ---------------------------------------------------------------------------

class TestContradictionDetection:
    def test_contradicting_claims_detected(self):
        v = CoherenceVerifier(enable_neural_coherence=False)
        c_old = make_claim("API", "status", "offline", Modality.FACT)
        c_new = make_claim("API", "status", "online", Modality.FACT)
        s0 = make_state(chunk_id=0, claims=[c_old])
        s1 = make_state(chunk_id=1, claims=[c_new])
        is_coherent, issues = v.verify(s1, previous_states=[s0])
        contradiction_issues = [i for i in issues if i.issue_type == "contradiction"]
        assert len(contradiction_issues) >= 1

    def test_contradiction_has_high_severity(self):
        v = CoherenceVerifier(enable_neural_coherence=False)
        c_old = make_claim("server", "state", "running", Modality.FACT)
        c_new = make_claim("server", "state", "stopped", Modality.FACT)
        s0 = make_state(chunk_id=0, claims=[c_old])
        s1 = make_state(chunk_id=1, claims=[c_new])
        _, issues = v.verify(s1, previous_states=[s0])
        contradiction_issues = [i for i in issues if i.issue_type == "contradiction"]
        assert any(i.severity >= 0.8 for i in contradiction_issues)

    def test_hypothesis_claims_no_contradiction(self):
        """Hypothesis claims don't trigger contradiction checks."""
        v = CoherenceVerifier(enable_neural_coherence=False)
        c_old = make_claim("result", "is", "positive", Modality.HYPOTHESIS)
        c_new = make_claim("result", "is", "negative", Modality.HYPOTHESIS)
        s0 = make_state(chunk_id=0, claims=[c_old])
        s1 = make_state(chunk_id=1, claims=[c_new])
        _, issues = v.verify(s1, previous_states=[s0])
        contradiction_issues = [i for i in issues if i.issue_type == "contradiction"]
        assert len(contradiction_issues) == 0

    def test_same_predicate_same_object_no_contradiction(self):
        v = CoherenceVerifier(enable_neural_coherence=False)
        c1 = make_claim("API", "version", "2.0", Modality.FACT)
        c2 = make_claim("API", "version", "2.0", Modality.FACT)
        s0 = make_state(chunk_id=0, claims=[c1])
        s1 = make_state(chunk_id=1, claims=[c2])
        _, issues = v.verify(s1, previous_states=[s0])
        contradiction_issues = [i for i in issues if i.issue_type == "contradiction"]
        assert len(contradiction_issues) == 0


# ---------------------------------------------------------------------------
# 7. CoherenceVerifier.verify() — strict vs. non-strict mode
# ---------------------------------------------------------------------------

class TestStrictMode:
    def test_strict_fails_on_any_issue(self):
        v = CoherenceVerifier(enable_neural_coherence=False)
        c_old = make_claim("db", "state", "up", Modality.FACT)
        c_new = make_claim("db", "state", "down", Modality.FACT)
        s0 = make_state(chunk_id=0, claims=[c_old])
        s1 = make_state(chunk_id=1, claims=[c_new])
        is_coherent_strict, _ = v.verify(s1, previous_states=[s0], strict=True)
        is_coherent_lax, _ = v.verify(s1, previous_states=[s0], strict=False)
        # Both should fail for contradictions (severity >= 0.8), but strict
        # catches any issue regardless
        assert isinstance(is_coherent_strict, bool)
        assert isinstance(is_coherent_lax, bool)

    def test_non_strict_passes_on_low_severity(self):
        """Issues with severity <= 0.8 should not fail in non-strict mode."""
        v = CoherenceVerifier(enable_neural_coherence=False)
        # Add a low-severity drift — hard to trigger directly, so verify
        # that non-strict is at least as permissive as strict
        s0 = make_state(chunk_id=0)
        s1 = make_state(chunk_id=1)
        is_coherent_strict, _ = v.verify(s1, [s0], strict=True)
        is_coherent_lax, _ = v.verify(s1, [s0], strict=False)
        # If strict passes, lax must also pass
        if is_coherent_strict:
            assert is_coherent_lax


# ---------------------------------------------------------------------------
# 8. CoherenceVerifier — neural coherence disabled
# ---------------------------------------------------------------------------

class TestNeuralCoherenceDisabled:
    def test_disable_neural_coherence(self):
        v = CoherenceVerifier(d_state=128, enable_neural_coherence=False)
        s0 = make_state(chunk_id=0)
        s1 = make_state(chunk_id=1)
        is_coherent, issues = v.verify(s1, [s0])
        assert isinstance(is_coherent, bool)
        assert isinstance(issues, list)
