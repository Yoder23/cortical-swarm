"""
CoherenceVerifier: Global Consistency Checker

Ensures generated content maintains coherence across brain stems.

Checks:
1. Factual consistency (no contradictions)
2. Topical coherence (stays on topic)
3. Temporal consistency (timeline makes sense)
4. Semantic continuity (smooth transitions)

This is critical for multi-stem generation - each stem only sees
local context, so we need global verification.
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple, Any, Set
from dataclasses import dataclass
from collections import defaultdict

from moa_ir import Claim, Modality

from .state_compressor import CompressedState


@dataclass
class CoherenceIssue:
    """Represents a detected coherence problem."""
    issue_type: str                      # Type of issue
    severity: float                      # 0-1, where 1 is critical
    chunk_ids: List[int]                 # Affected chunks
    description: str                     # Human-readable description
    suggested_fix: Optional[str] = None  # How to repair


class CoherenceVerifier(nn.Module):
    """
    Verifies global coherence across brain stems' outputs.
    
    Two-stage verification:
    1. Rule-based: Check for explicit contradictions
    2. Neural: Detect semantic drift and inconsistencies
    """
    
    def __init__(
        self,
        d_state: int = 128,
        enable_neural_coherence: bool = True,
        similarity_threshold: float = 0.5,
        contradiction_threshold: float = 0.8,
        drift_threshold: float = 0.3,
    ):
        """
        Args:
            d_state: Compressed state dimension
            enable_neural_coherence: Whether to use neural coherence scoring
            similarity_threshold: Cosine similarity threshold for coherence
            contradiction_threshold: Similarity threshold for contradictions
            drift_threshold: Maximum allowed semantic drift
        """
        super().__init__()
        
        self.d_state = d_state
        self.enable_neural_coherence = enable_neural_coherence
        self.similarity_threshold = similarity_threshold
        self.contradiction_threshold = contradiction_threshold
        self.drift_threshold = drift_threshold
        
        # Neural coherence scorer
        self.coherence_scorer = nn.Sequential(
            nn.Linear(d_state * 2, d_state),
            nn.ReLU(),
            nn.Linear(d_state, 1),
            nn.Sigmoid()  # 0 = incoherent, 1 = coherent
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize neural components."""
        for module in self.coherence_scorer.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def verify(
        self,
        new_state: CompressedState,
        previous_states: List[CompressedState],
        strict: bool = False,
    ) -> Tuple[bool, List[CoherenceIssue]]:
        """
        Verify coherence of new state with previous states.
        
        Args:
            new_state: Newly generated compressed state
            previous_states: All previous states
            strict: If True, fail on any issue; if False, only fail on critical
        
        Returns:
            is_coherent: Whether state passes verification
            issues: List of detected issues (may be empty)
        """
        issues = []
        
        if not previous_states:
            # First chunk, always coherent
            return True, []
        
        # Check 1: Factual contradictions
        contradiction_issues = self._check_contradictions(new_state, previous_states)
        issues.extend(contradiction_issues)
        
        # Check 2: Semantic drift
        drift_issues = self._check_semantic_drift(new_state, previous_states)
        issues.extend(drift_issues)
        
        # Check 3: Temporal consistency
        temporal_issues = self._check_temporal_consistency(new_state, previous_states)
        issues.extend(temporal_issues)
        
        # Check 4: Neural coherence score
        neural_issues = self._check_neural_coherence(new_state, previous_states)
        issues.extend(neural_issues)
        
        # Determine if coherent
        if strict:
            is_coherent = len(issues) == 0
        else:
            # Only fail on critical issues (severity > 0.8)
            critical_issues = [i for i in issues if i.severity > 0.8]
            is_coherent = len(critical_issues) == 0
        
        return is_coherent, issues
    
    def _check_contradictions(
        self,
        new_state: CompressedState,
        previous_states: List[CompressedState],
    ) -> List[CoherenceIssue]:
        """Check for factual contradictions."""
        issues = []
        
        # Build map of claims by subject
        claim_map = defaultdict(list)
        for state in previous_states:
            for claim in state.claims:
                if claim.modality == Modality.FACT:
                    claim_map[claim.subject.lower()].append((claim, state.chunk_id))
        
        # Check new claims for contradictions
        for new_claim in new_state.claims:
            if new_claim.modality != Modality.FACT:
                continue
            
            subject_key = new_claim.subject.lower()
            if subject_key in claim_map:
                for old_claim, chunk_id in claim_map[subject_key]:
                    # Check if same predicate but different object
                    if (old_claim.predicate.lower() == new_claim.predicate.lower() and
                        str(old_claim.object).lower() != str(new_claim.object).lower()):
                        
                        issues.append(CoherenceIssue(
                            issue_type="contradiction",
                            severity=0.9,
                            chunk_ids=[chunk_id, new_state.chunk_id],
                            description=f"Contradiction: '{new_claim.subject} {new_claim.predicate} {new_claim.object}' conflicts with earlier claim '{old_claim.subject} {old_claim.predicate} {old_claim.object}'",
                            suggested_fix="Revise new claim or mark as hypothesis"
                        ))
        
        return issues
    
    def _check_semantic_drift(
        self,
        new_state: CompressedState,
        previous_states: List[CompressedState],
    ) -> List[CoherenceIssue]:
        """Check for semantic drift from main topic."""
        issues = []
        
        if len(previous_states) < 3:
            # Not enough history to detect drift
            return issues
        
        # Compute average embedding of recent states
        recent_states = previous_states[-5:]  # Last 5 chunks
        recent_embeddings = torch.stack([
            s.embeddings.mean(dim=0) for s in recent_states
        ])
        avg_embedding = recent_embeddings.mean(dim=0)
        
        # Compute similarity of new state to recent average
        new_embedding = new_state.embeddings.mean(dim=0)
        similarity = torch.cosine_similarity(
            new_embedding.unsqueeze(0),
            avg_embedding.unsqueeze(0),
            dim=-1
        ).item()
        
        # Check for drift
        if similarity < (1.0 - self.drift_threshold):
            issues.append(CoherenceIssue(
                issue_type="semantic_drift",
                severity=0.6,
                chunk_ids=[new_state.chunk_id],
                description=f"New chunk drifted from topic (similarity: {similarity:.2f})",
                suggested_fix="Add transitional content or return to main topic"
            ))
        
        return issues
    
    def _check_temporal_consistency(
        self,
        new_state: CompressedState,
        previous_states: List[CompressedState],
    ) -> List[CoherenceIssue]:
        """Check for temporal inconsistencies."""
        # Future: Detect timeline violations
        # For now, placeholder
        return []
    
    def _check_neural_coherence(
        self,
        new_state: CompressedState,
        previous_states: List[CompressedState],
    ) -> List[CoherenceIssue]:
        """Use neural model to detect subtle coherence issues."""
        issues = []

        # Fail closed on explicit contradictions/drift; neural score is optional
        # and should never run unless explicitly enabled.
        if not self.enable_neural_coherence:
            return issues
        
        if not previous_states:
            return issues
        
        # Compare new state with last state
        prev_state = previous_states[-1]
        
        # Concatenate embeddings — flatten to [num_claims, d_state] first if batched
        prev_emb = prev_state.embeddings.reshape(-1, prev_state.embeddings.shape[-1]).mean(dim=0)
        new_emb = new_state.embeddings.reshape(-1, new_state.embeddings.shape[-1]).mean(dim=0)
        combined = torch.cat([prev_emb, new_emb], dim=-1).unsqueeze(0)
        
        # Score coherence
        with torch.no_grad():
            coherence_score = self.coherence_scorer(combined).item()
        
        # Flag low coherence
        if coherence_score < 0.5:
            issues.append(CoherenceIssue(
                issue_type="low_coherence",
                severity=0.7,
                chunk_ids=[prev_state.chunk_id, new_state.chunk_id],
                description=f"Low neural coherence score: {coherence_score:.2f}",
                suggested_fix="Regenerate with stronger context cues"
            ))
        
        return issues
    
    def repair_coherence(
        self,
        issue: CoherenceIssue,
        affected_states: List[CompressedState],
    ) -> Optional[str]:
        """
        Attempt to repair coherence issue.
        
        Returns suggested repair text or None if cannot repair.
        """
        if issue.issue_type == "contradiction":
            # Suggest hedging language
            return "To clarify the previous point, "
        
        elif issue.issue_type == "semantic_drift":
            # Suggest transition
            return "Returning to the main topic, "
        
        elif issue.issue_type == "low_coherence":
            # Suggest bridging content
            return "Building on the previous discussion, "
        
        return None
    
    def get_verification_statistics(
        self,
        all_states: List[CompressedState],
    ) -> Dict[str, Any]:
        """
        Get comprehensive verification statistics.
        
        Analyzes entire generation history for coherence metrics.
        """
        if len(all_states) < 2:
            return {'insufficient_data': True}
        
        # Check all adjacent pairs
        total_pairs = len(all_states) - 1
        coherent_pairs = 0
        all_issues = []
        
        for i in range(len(all_states) - 1):
            is_coherent, issues = self.verify(
                new_state=all_states[i + 1],
                previous_states=all_states[:i + 1],
                strict=False,
            )
            if is_coherent:
                coherent_pairs += 1
            all_issues.extend(issues)
        
        # Group issues by type
        issue_counts = defaultdict(int)
        for issue in all_issues:
            issue_counts[issue.issue_type] += 1
        
        return {
            'total_chunks': len(all_states),
            'total_pairs_checked': total_pairs,
            'coherent_pairs': coherent_pairs,
            'coherence_rate': coherent_pairs / max(total_pairs, 1),
            'total_issues': len(all_issues),
            'issues_by_type': dict(issue_counts),
            'avg_severity': (
                sum(i.severity for i in all_issues) / max(len(all_issues), 1)
            ),
        }
