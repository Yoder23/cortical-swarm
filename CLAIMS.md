# CorticalSwarm — Claims

A precise, falsifiable list of what CorticalSwarm guarantees and what it does not.

---

## What We Claim (Verifiable)

### C1: Overlap continuity is cryptographically guaranteed

**Claim:** `BrainStemHandoffProtocol.validate_packet(packet)` returns `valid=False` if `packet.overlap_token_ids` has been mutated after `create_packet()` was called.

**How to verify:**
```python
from cortical_swarm.handoff_protocol import BrainStemHandoffProtocol
from cortical_swarm.state_compressor import CompressedState
import torch

state = CompressedState(stem_id=0, chunk_id=0, claims=[], confidence=0.9,
                        embeddings=torch.zeros(4,128), token_range=(0,256), metadata={})
packet = BrainStemHandoffProtocol.create_packet(
    source_stem_id=0, chunk_id=0, token_range=(0,256),
    overlap_token_ids=[1, 2, 3], state=state,
)
packet.overlap_token_ids[0] = 999  # tamper
result = BrainStemHandoffProtocol.validate_packet(packet)
assert not result.valid
assert any("hash mismatch" in e.lower() for e in result.errors)
```

**Why:** `validate_packet()` recomputes `overlap_hash` from the current `overlap_token_ids` and compares to the stored hash. Any mutation → deterministic SHA256 mismatch.

---

### C2: State integrity is verified across stem boundaries

**Claim:** `validate_packet(packet, expected_state=state)` returns `valid=False` if `packet.state_hash` does not match the hash of `state`.

**How to verify:**
```python
packet.state_hash = "00" * 32  # corrupt
result = BrainStemHandoffProtocol.validate_packet(packet, expected_state=state)
assert not result.valid
assert any("State hash" in e for e in result.errors)
```

**Why:** `state_hash()` is a deterministic function of `claims + embeddings + stem_id + chunk_id`. A corrupted hash → mismatch → validation fails.

---

### C3: High uncertainty automatically raises caution

**Claim:** A `CompressedState` with `confidence=c` produces a packet where `safety_state.caution_level >= 1 - c`.

**Measurement:** `caution_level = max(1 - confidence, issue_pressure)` — this is an explicit formula in `create_packet()`, not heuristic.

**Verification:** See `tests/test_handoff_protocol.py::TestCreatePacket::test_safety_state_caution_low_on_high_confidence` and `verify_swarm.py` section 8.

---

### C4: Critical coherence failures trigger must_abstain

**Claim:** When `coherence_passed=False` and at least one issue has `severity >= 0.8`, the resulting packet has `safety_state.must_abstain = True`.

**How to verify:**
```python
class Issue:
    severity = 0.9
    description = "critical"

packet = BrainStemHandoffProtocol.create_packet(
    ..., coherence_issues=[Issue()], coherence_passed=False
)
assert packet.safety_state.must_abstain is True
```

---

### C5: Handoff packets are fully JSON-serializable

**Claim:** `packet.to_dict()` produces a dict that `json.dumps()` accepts without error, and `BrainStemTransferPacket.from_dict(d)` reconstructs all fields losslessly (for Python primitive fields).

**Verification:** See `tests/test_handoff_protocol.py::TestSerialization` and `verify_swarm.py` section 10.

---

### C6: Throughput > 1,000 packets/second

**Claim:** `BrainStemHandoffProtocol.create_packet()` on commodity hardware produces > 1,000 packets/second.

**Measured:** 46,000+ packets/second on RTX 3080 Laptop host (CPU-only, no GPU used).

---

### C7: CoherenceVerifier detects factual contradictions

**Claim:** If two `FACT` claims with the same subject and predicate but different objects appear in consecutive states, `CoherenceVerifier.verify()` returns at least one issue with `issue_type="contradiction"`.

**Verification:** See `tests/test_coherence_verifier.py::TestContradictionDetection`.

---

## What We Do NOT Claim

### X1: CorticalSwarm does not guarantee generation quality

The `BrainStem` processors require a trained `LayerCakeLMFixedABI` model. CorticalSwarm's guarantees apply to the **handoff protocol** and **state integrity** — not to the quality of the generated tokens or the accuracy of extracted claims.

### X2: State hashes cover claims + embeddings, not raw tokens

`state_hash()` hashes the `CompressedState` (semantic claims + embedding tensor). It does NOT hash the raw token IDs that produced the state. If the compression (StateCompressor) is lossy, two different token sequences could produce the same state hash.

### X3: CoherenceVerifier neural scores are random at initialization

The `CoherenceVerifier`'s neural coherence scorer uses xavier_uniform initialization. Without fine-tuning, neural coherence scores are not meaningful. The rule-based checks (contradictions, temporal) work correctly without training.

### X4: must_abstain is advisory, not enforced

`packet.safety_state.must_abstain = True` is a flag. CorticalSwarm raises a warning in `validate_packet()` but does NOT prevent the next stem from processing. The caller is responsible for respecting `must_abstain`.

### X5: Overlap ensures continuity, not correctness

The overlap hash verifies that the same token IDs appear in both the source stem's tail and the target stem's head. It does NOT verify that the model correctly "understood" those tokens or that the semantic transition is coherent.
