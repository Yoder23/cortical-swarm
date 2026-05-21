#!/usr/bin/env python3
"""
verify_swarm.py — Zero-dependency proof-of-correctness for CorticalSwarm.

Runs 30 checks covering:
  1. Package imports
  2. Protocol constants
  3. CompressedState data model
  4. HandoffSafetyState + HandoffValidationResult
  5. overlap_hash() determinism and tamper detection
  6. state_hash() determinism
  7. create_packet() field correctness
  8. Safety state derivation (caution, must_abstain)
  9. validate_packet() — valid + error cases
 10. Serialization round-trip

Requirements: torch (already a CorticalSwarm dependency)
No GPU required, no trained weights, no API keys.
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

PASS = 0
FAIL = 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        suffix = f"  -- {detail}" if detail else ""
        print(f"  [PASS]  {name}{suffix}")
        PASS += 1
    else:
        print(f"  [FAIL]  {name}  !! {detail}")
        FAIL += 1


print("\nImport")
try:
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
    from cortical_swarm.coherence_verifier import CoherenceVerifier, CoherenceIssue
    from moa_ir import Claim, Modality
    check("All public symbols importable", True, "cortical_swarm package loaded")
except Exception as e:
    check("All public symbols importable", False, str(e))
    print("\nCannot continue — import failed.")
    sys.exit(1)


def make_state(stem_id=0, chunk_id=0, claims=None, confidence=0.9, token_range=None):
    return CompressedState(
        stem_id=stem_id,
        chunk_id=chunk_id,
        claims=claims or [],
        embeddings=torch.zeros(4, 128),
        token_range=token_range or (chunk_id * 256, (chunk_id + 1) * 256),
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
print("\n1. Protocol version")
# ---------------------------------------------------------------------------
check("HANDOFF_PROTOCOL_VERSION is 'brainstem-transfer/v1'",
      HANDOFF_PROTOCOL_VERSION == "brainstem-transfer/v1",
      HANDOFF_PROTOCOL_VERSION)


# ---------------------------------------------------------------------------
print("\n2. CompressedState data model")
# ---------------------------------------------------------------------------
state = make_state(stem_id=3, chunk_id=5, confidence=0.85)
check("CompressedState construction",
      state.stem_id == 3 and state.chunk_id == 5)
check("confidence == quality_score alias",
      state.quality_score == state.confidence)
check("confidence value preserved",
      abs(state.confidence - 0.85) < 1e-6,
      f"confidence={state.confidence}")
check("embeddings is torch.Tensor",
      isinstance(state.embeddings, torch.Tensor))


# ---------------------------------------------------------------------------
print("\n3. HandoffSafetyState")
# ---------------------------------------------------------------------------
ss = HandoffSafetyState(
    caution_level=0.3, must_abstain=False,
    unresolved_issue_count=2, unresolved_critical_issue_count=0,
    reasons=["minor drift"], active_guards=["g1"],
)
check("HandoffSafetyState construction",
      ss.caution_level == 0.3 and not ss.must_abstain)
check("reasons list preserved", ss.reasons == ["minor drift"])
check("active_guards list preserved", ss.active_guards == ["g1"])


# ---------------------------------------------------------------------------
print("\n4. Hash helpers")
# ---------------------------------------------------------------------------
h1 = _hash_json({"k": 1, "v": 2})
h2 = _hash_json({"k": 1, "v": 2})
check("_hash_json is deterministic", h1 == h2, f"len={len(h1)}")
check("_hash_json produces 64-char SHA256", len(h1) == 64)
check("_hash_json key-order independent",
      _hash_json({"a": 1, "b": 2}) == _hash_json({"b": 2, "a": 1}))

t = torch.tensor([1.0, 2.0, 3.0])
ht1 = _hash_tensor(t)
ht2 = _hash_tensor(t)
check("_hash_tensor is deterministic", ht1 == ht2)
check("_hash_tensor different tensors differ",
      _hash_tensor(torch.tensor([1.0])) != _hash_tensor(torch.tensor([2.0])))


# ---------------------------------------------------------------------------
print("\n5. overlap_hash()")
# ---------------------------------------------------------------------------
ids = [100, 101, 102]
oh = BrainStemHandoffProtocol.overlap_hash(ids)
check("overlap_hash deterministic",
      oh == BrainStemHandoffProtocol.overlap_hash(ids))
check("overlap_hash order-sensitive",
      BrainStemHandoffProtocol.overlap_hash([1, 2, 3]) !=
      BrainStemHandoffProtocol.overlap_hash([3, 2, 1]))
check("overlap_hash is 64-char hex", len(oh) == 64)


# ---------------------------------------------------------------------------
print("\n6. state_hash()")
# ---------------------------------------------------------------------------
s0 = make_state(stem_id=0, chunk_id=0)
s1 = make_state(stem_id=1, chunk_id=0)
sh0 = BrainStemHandoffProtocol.state_hash(s0)
check("state_hash deterministic",
      sh0 == BrainStemHandoffProtocol.state_hash(s0))
check("state_hash differs for different stem_id",
      sh0 != BrainStemHandoffProtocol.state_hash(s1))
check("state_hash is 64-char hex", len(sh0) == 64)


# ---------------------------------------------------------------------------
print("\n7. create_packet() field correctness")
# ---------------------------------------------------------------------------
state = make_state(stem_id=0, chunk_id=2, confidence=0.88)
packet = BrainStemHandoffProtocol.create_packet(
    source_stem_id=2,
    chunk_id=2,
    token_range=(512, 768),
    overlap_token_ids=[200, 201, 202, 203],
    state=state,
    target_stem_id=3,
    control_state={"temperature": 0.7},
)
check("protocol_version set",
      packet.protocol_version == HANDOFF_PROTOCOL_VERSION)
check("source_stem_id preserved", packet.source_stem_id == 2)
check("chunk_id preserved", packet.chunk_id == 2)
check("token_range preserved", packet.token_range == (512, 768))
check("overlap_token_ids preserved", packet.overlap_token_ids == [200, 201, 202, 203])
check("overlap_size == len(ids)", packet.overlap_size == 4)
check("overlap_hash correct",
      packet.overlap_hash == BrainStemHandoffProtocol.overlap_hash([200, 201, 202, 203]))
check("state_hash correct",
      packet.state_hash == BrainStemHandoffProtocol.state_hash(state))
check("state_confidence preserved", abs(packet.state_confidence - 0.88) < 1e-6)
check("target_stem_id preserved", packet.target_stem_id == 3)
check("control_state preserved",
      abs(packet.control_state.get("temperature", 0) - 0.7) < 1e-6)
check("provenance has timestamp", "created_at_utc" in packet.provenance)


# ---------------------------------------------------------------------------
print("\n8. Safety state derivation")
# ---------------------------------------------------------------------------
# High confidence, no issues -> low caution
p_safe = make_packet(state=make_state(confidence=0.95))
check("High confidence -> low caution",
      p_safe.safety_state.caution_level < 0.2,
      f"caution={p_safe.safety_state.caution_level:.3f}")
check("Default: must_abstain=False",
      p_safe.safety_state.must_abstain is False)

class CriticalIssue:
    severity = 0.9
    description = "critical semantic drift"

p_bad = BrainStemHandoffProtocol.create_packet(
    source_stem_id=0, chunk_id=0, token_range=(0, 256),
    overlap_token_ids=[1, 2, 3],
    state=make_state(confidence=0.5),
    coherence_issues=[CriticalIssue()],
    coherence_passed=False,
)
check("Critical issue + coherence_passed=False -> must_abstain=True",
      p_bad.safety_state.must_abstain is True)
check("Critical issue counted",
      p_bad.safety_state.unresolved_critical_issue_count == 1)
check("Critical issue description in reasons",
      "critical semantic drift" in p_bad.safety_state.reasons)


# ---------------------------------------------------------------------------
print("\n9. validate_packet()")
# ---------------------------------------------------------------------------
state = make_state()
p = make_packet(state=state)

result = BrainStemHandoffProtocol.validate_packet(p)
check("Valid packet passes", result.valid is True and result.errors == [])

# Wrong version
p_bad_version = make_packet()
p_bad_version.protocol_version = "brainstem-transfer/v0"
r = BrainStemHandoffProtocol.validate_packet(p_bad_version)
check("Wrong protocol version fails",
      not r.valid and any("Protocol mismatch" in e for e in r.errors))

# Tampered overlap hash
p_tampered = make_packet(overlap_token_ids=[1, 2, 3])
p_tampered.overlap_hash = "00" * 32
r = BrainStemHandoffProtocol.validate_packet(p_tampered)
check("Tampered overlap hash detected",
      not r.valid and any("hash mismatch" in e.lower() for e in r.errors))

# State hash mismatch
state2 = make_state()
p_state_bad = make_packet(state=state2)
p_state_bad.state_hash = "ff" * 32
r = BrainStemHandoffProtocol.validate_packet(p_state_bad, expected_state=state2)
check("State hash mismatch detected",
      not r.valid and any("State hash" in e for e in r.errors))

# Negative token id
p_neg = make_packet(overlap_token_ids=[1, -1, 3])
r = BrainStemHandoffProtocol.validate_packet(p_neg)
check("Negative token id rejected",
      not r.valid and any("non-negative" in e for e in r.errors))


# ---------------------------------------------------------------------------
print("\n10. Serialization round-trip")
# ---------------------------------------------------------------------------
import json
p = make_packet(source_stem_id=9, chunk_id=5, overlap_token_ids=[10, 20, 30])
d = p.to_dict()
p2 = BrainStemTransferPacket.from_dict(d)
check("to_dict / from_dict round-trip: source_stem_id", p2.source_stem_id == 9)
check("to_dict / from_dict round-trip: overlap_token_ids",
      p2.overlap_token_ids == [10, 20, 30])
check("to_dict / from_dict round-trip: protocol_version",
      p2.protocol_version == HANDOFF_PROTOCOL_VERSION)
check("to_dict JSON-serializable",
      isinstance(json.dumps(d), str))


# ---------------------------------------------------------------------------
print("\n11. CoherenceVerifier — construction")
# ---------------------------------------------------------------------------
import torch.nn as nn
v = CoherenceVerifier(d_state=128)
check("CoherenceVerifier is nn.Module", isinstance(v, nn.Module))
check("CoherenceVerifier has coherence_scorer", hasattr(v, "coherence_scorer"))
check("First chunk always coherent",
      v.verify(make_state(), []) == (True, []))


# ---------------------------------------------------------------------------
print("\n12. Throughput")
# ---------------------------------------------------------------------------
gate_count = 10_000
start = time.perf_counter()
for _ in range(gate_count):
    BrainStemHandoffProtocol.create_packet(
        source_stem_id=0, chunk_id=0, token_range=(0, 256),
        overlap_token_ids=[1, 2, 3], state=make_state(),
    )
elapsed = time.perf_counter() - start
rate = gate_count / elapsed
check(f"Packet creation > 1k/s",
      rate > 1000,
      f"{rate:,.0f} packets/s")


# ---------------------------------------------------------------------------
print(f"\n{'=' * 60}")
print(f"{PASS}/{PASS + FAIL} checks passed{'  -- Cortical Swarm verified.' if FAIL == 0 else f'  !! {FAIL} checks FAILED.'}")
print(f"{'=' * 60}\n")
sys.exit(0 if FAIL == 0 else 1)
