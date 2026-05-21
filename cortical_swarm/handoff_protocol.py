"""
Versioned brain-stem handoff protocol.

The protocol formalizes what moves from one stem to the next so continuity
and safety are explicit, validated, and auditable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .state_compressor import CompressedState


HANDOFF_PROTOCOL_VERSION = "brainstem-transfer/v1"


def _hash_json(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _hash_tensor(tensor: torch.Tensor) -> str:
    safe_tensor = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous()
    return hashlib.sha256(safe_tensor.numpy().tobytes()).hexdigest()


def _severity(item: Any) -> float:
    if isinstance(item, dict):
        return float(item.get("severity", 0.0))
    return float(getattr(item, "severity", 0.0))


def _description(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("description", ""))
    return str(getattr(item, "description", ""))


@dataclass
class HandoffSafetyState:
    """Safety context that must persist across stem boundaries."""

    caution_level: float
    must_abstain: bool
    unresolved_issue_count: int
    unresolved_critical_issue_count: int
    reasons: List[str] = field(default_factory=list)
    active_guards: List[str] = field(default_factory=list)


@dataclass
class BrainStemTransferPacket:
    """
    Immutable handoff payload between stems.

    This packet is designed to be serialized and checked at every boundary.
    """

    protocol_version: str
    source_stem_id: int
    target_stem_id: Optional[int]
    chunk_id: int
    token_range: Tuple[int, int]
    overlap_token_ids: List[int]
    overlap_size: int
    overlap_hash: str
    state_hash: str
    state_confidence: float
    state_claim_count: int
    control_state: Dict[str, float]
    safety_state: HandoffSafetyState
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["token_range"] = list(self.token_range)
        return payload

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BrainStemTransferPacket":
        safety = data.get("safety_state", {})
        return cls(
            protocol_version=str(data.get("protocol_version", "")),
            source_stem_id=int(data.get("source_stem_id", -1)),
            target_stem_id=data.get("target_stem_id"),
            chunk_id=int(data.get("chunk_id", -1)),
            token_range=tuple(data.get("token_range", (0, 0))),
            overlap_token_ids=[int(t) for t in data.get("overlap_token_ids", [])],
            overlap_size=int(data.get("overlap_size", 0)),
            overlap_hash=str(data.get("overlap_hash", "")),
            state_hash=str(data.get("state_hash", "")),
            state_confidence=float(data.get("state_confidence", 0.0)),
            state_claim_count=int(data.get("state_claim_count", 0)),
            control_state={k: float(v) for k, v in data.get("control_state", {}).items()},
            safety_state=HandoffSafetyState(
                caution_level=float(safety.get("caution_level", 1.0)),
                must_abstain=bool(safety.get("must_abstain", False)),
                unresolved_issue_count=int(safety.get("unresolved_issue_count", 0)),
                unresolved_critical_issue_count=int(
                    safety.get("unresolved_critical_issue_count", 0)
                ),
                reasons=[str(x) for x in safety.get("reasons", [])],
                active_guards=[str(x) for x in safety.get("active_guards", [])],
            ),
            provenance=dict(data.get("provenance", {})),
        )


@dataclass
class HandoffValidationResult:
    valid: bool
    errors: List[str]
    warnings: List[str]


class BrainStemHandoffProtocol:
    """Factory + validator for stem-to-stem transfer packets."""

    @staticmethod
    def overlap_hash(overlap_token_ids: Sequence[int]) -> str:
        return _hash_json({"overlap": list(int(x) for x in overlap_token_ids)})

    @staticmethod
    def state_hash(state: CompressedState) -> str:
        claim_payload = []
        for claim in state.claims:
            claim_payload.append(
                {
                    "subject": str(getattr(claim, "subject", "")),
                    "predicate": str(getattr(claim, "predicate", "")),
                    "object": str(getattr(claim, "object", "")),
                    "modality": str(getattr(getattr(claim, "modality", None), "value", "")),
                    "confidence": float(getattr(claim, "confidence", 0.0)),
                }
            )
        claims_digest = _hash_json({"claims": claim_payload})
        emb_digest = _hash_tensor(state.embeddings)
        return _hash_json(
            {
                "claims_digest": claims_digest,
                "emb_digest": emb_digest,
                "stem_id": int(state.stem_id),
                "chunk_id": int(state.chunk_id),
                "token_range": [int(state.token_range[0]), int(state.token_range[1])],
            }
        )

    @classmethod
    def create_packet(
        cls,
        source_stem_id: int,
        chunk_id: int,
        token_range: Tuple[int, int],
        overlap_token_ids: Sequence[int],
        state: CompressedState,
        control_state: Optional[Dict[str, float]] = None,
        coherence_issues: Optional[Sequence[Any]] = None,
        coherence_passed: bool = True,
        target_stem_id: Optional[int] = None,
        active_guards: Optional[Sequence[str]] = None,
    ) -> BrainStemTransferPacket:
        overlap_list = [int(t) for t in overlap_token_ids]
        issues = list(coherence_issues or [])
        critical_issues = [i for i in issues if _severity(i) >= 0.8]

        uncertainty = max(0.0, min(1.0, 1.0 - float(state.confidence)))
        issue_pressure = min(1.0, len(issues) / 8.0)
        caution_level = max(uncertainty, issue_pressure)
        must_abstain = bool((not coherence_passed) and len(critical_issues) > 0)
        reasons = [_description(i) for i in critical_issues[:4] if _description(i)]

        safety_state = HandoffSafetyState(
            caution_level=caution_level,
            must_abstain=must_abstain,
            unresolved_issue_count=len(issues),
            unresolved_critical_issue_count=len(critical_issues),
            reasons=reasons,
            active_guards=list(active_guards or []),
        )

        return BrainStemTransferPacket(
            protocol_version=HANDOFF_PROTOCOL_VERSION,
            source_stem_id=int(source_stem_id),
            target_stem_id=target_stem_id,
            chunk_id=int(chunk_id),
            token_range=(int(token_range[0]), int(token_range[1])),
            overlap_token_ids=overlap_list,
            overlap_size=len(overlap_list),
            overlap_hash=cls.overlap_hash(overlap_list),
            state_hash=cls.state_hash(state),
            state_confidence=float(state.confidence),
            state_claim_count=len(state.claims),
            control_state={k: float(v) for k, v in (control_state or {}).items()},
            safety_state=safety_state,
            provenance={
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_state_chunk_id": int(state.chunk_id),
                "source_state_stem_id": int(state.stem_id),
            },
        )

    @classmethod
    def validate_packet(
        cls,
        packet: BrainStemTransferPacket,
        expected_state: Optional[CompressedState] = None,
        expected_overlap_size: Optional[int] = None,
        expected_source_stem_id: Optional[int] = None,
        strict: bool = True,
    ) -> HandoffValidationResult:
        errors: List[str] = []
        warnings: List[str] = []

        if packet.protocol_version != HANDOFF_PROTOCOL_VERSION:
            errors.append(
                f"Protocol mismatch: {packet.protocol_version} != {HANDOFF_PROTOCOL_VERSION}"
            )

        if packet.overlap_size <= 0:
            errors.append("Overlap must contain at least one token")

        if packet.overlap_size != len(packet.overlap_token_ids):
            errors.append("Overlap size does not match overlap token list length")

        if expected_overlap_size is not None and packet.overlap_size != expected_overlap_size:
            message = (
                f"Expected overlap size {expected_overlap_size}, got {packet.overlap_size}"
            )
            if strict:
                errors.append(message)
            else:
                warnings.append(message)

        if packet.overlap_hash != cls.overlap_hash(packet.overlap_token_ids):
            errors.append("Overlap hash mismatch (handoff payload tampered or corrupted)")

        if any((not isinstance(token_id, int)) or token_id < 0 for token_id in packet.overlap_token_ids):
            errors.append("Overlap tokens must be non-negative integers")

        if expected_source_stem_id is not None and packet.source_stem_id != expected_source_stem_id:
            errors.append(
                f"Source stem mismatch: expected {expected_source_stem_id}, got {packet.source_stem_id}"
            )

        if expected_state is not None:
            expected_hash = cls.state_hash(expected_state)
            if packet.state_hash != expected_hash:
                errors.append("State hash mismatch (state continuity violated)")

            if packet.chunk_id != int(expected_state.chunk_id):
                errors.append(
                    f"Chunk mismatch: packet={packet.chunk_id}, expected={expected_state.chunk_id}"
                )

        if packet.safety_state.must_abstain and strict:
            warnings.append("Safety state requests abstention")

        return HandoffValidationResult(valid=(len(errors) == 0), errors=errors, warnings=warnings)

    @staticmethod
    def apply_safety_controls(
        packet: BrainStemTransferPacket,
        base_temperature: float,
        base_top_k: int,
        base_top_p: float,
    ) -> Dict[str, float]:
        """
        Convert safety state to conservative sampling controls.

        This keeps continuation coherent under uncertainty instead of allowing
        unconstrained drift across handoffs.
        """
        caution = max(0.0, min(1.0, float(packet.safety_state.caution_level)))

        if packet.safety_state.must_abstain:
            return {
                "temperature": min(base_temperature, 0.45),
                "top_k": float(min(int(base_top_k), 20)),
                "top_p": min(base_top_p, 0.80),
            }

        temp = max(0.35, min(base_temperature, base_temperature * (1.0 - 0.50 * caution)))
        top_k = max(5, min(int(base_top_k), int(round(base_top_k * (1.0 - 0.40 * caution)))))
        top_p = max(0.75, min(base_top_p, base_top_p * (1.0 - 0.20 * caution)))

        return {"temperature": float(temp), "top_k": float(top_k), "top_p": float(top_p)}
