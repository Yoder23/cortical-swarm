"""
Optimized Gibberlink Compressor v2.0

Improvements over v1:
1. Importance scoring: Prioritize critical information
2. Fewer, higher-quality claims (target 3-5 vs 5-8)
3. Better semantic coherence
4. Compression ratio: 50:1 target (vs 40:1)
"""

import torch
import torch.nn as nn
from typing import List, Optional, Dict
import re


class OptimizedCompressor(nn.Module):
    """
    Enhanced Gibberlink compression with importance scoring.
    
    Extracts fewer, more important claims from generated text.
    """
    
    def __init__(
        self,
        d_state: int = 128,
        target_claims: int = 4,  # Reduced from 5-8
        min_importance: float = 0.3,  # Filter low-importance claims
        device: str = 'cuda',
    ):
        """
        Args:
            d_state: Dimension of compressed state vectors
            target_claims: Target number of claims per chunk
            min_importance: Minimum importance score for claims
            device: Device to run on
        """
        super().__init__()
        self.d_state = d_state
        self.target_claims = target_claims
        self.min_importance = min_importance
        self.device = device
        
        # Importance scorer network
        self.importance_scorer = nn.Sequential(
            nn.Linear(d_state, d_state // 2),
            nn.ReLU(),
            nn.Linear(d_state // 2, 1),
            nn.Sigmoid(),  # Output 0-1 importance score
        ).to(device)
    
    def extract_claims(self, text: str) -> List[str]:
        """
        Extract claims from text with improved quality.
        
        Args:
            text: Generated text to extract claims from
        
        Returns:
            List of extracted claims (target 3-5 claims)
        """
        if not text or len(text.strip()) == 0:
            return []
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        
        if not sentences:
            return []
        
        # Score sentence importance based on heuristics
        scored_sentences = []
        for sent in sentences:
            importance = self._score_sentence_importance(sent)
            if importance >= self.min_importance:
                scored_sentences.append((sent, importance))
        
        # Sort by importance and take top claims
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        
        # Take top N sentences as claims
        n_claims = min(self.target_claims, len(scored_sentences))
        claims = [sent for sent, _ in scored_sentences[:n_claims]]
        
        return claims
    
    def _score_sentence_importance(self, sentence: str) -> float:
        """
        Score sentence importance using heuristics.
        
        Higher scores for:
        - Named entities (capitalized words)
        - Technical terms
        - Numbers and facts
        - Longer sentences (more information)
        
        Args:
            sentence: Sentence to score
        
        Returns:
            Importance score (0.0 to 1.0)
        """
        if not sentence:
            return 0.0
        
        score = 0.0
        sentence_lower = sentence.lower()
        
        # Length bonus (longer = more information)
        words = sentence.split()
        length_score = min(len(words) / 30.0, 0.3)  # Max 0.3 for length
        score += length_score
        
        # Named entity bonus (capitalized words)
        capital_words = sum(1 for w in words if w and w[0].isupper())
        entity_score = min(capital_words / 10.0, 0.2)  # Max 0.2
        score += entity_score
        
        # Technical term bonus
        technical_indicators = [
            'system', 'algorithm', 'method', 'process', 'function',
            'variable', 'parameter', 'compute', 'analyze', 'implement',
            'architecture', 'framework', 'protocol', 'mechanism',
        ]
        tech_count = sum(1 for term in technical_indicators if term in sentence_lower)
        tech_score = min(tech_count / 5.0, 0.2)  # Max 0.2
        score += tech_score
        
        # Numbers and facts bonus
        has_numbers = any(c.isdigit() for c in sentence)
        if has_numbers:
            score += 0.15
        
        # Question or important statement markers
        important_markers = ['however', 'therefore', 'thus', 'because',
                           'important', 'critical', 'key', 'significant',
                           'must', 'should', 'require', 'essential']
        marker_count = sum(1 for m in important_markers if m in sentence_lower)
        marker_score = min(marker_count / 3.0, 0.15)
        score += marker_score
        
        # Normalize to 0-1 range
        return min(score, 1.0)
    
    def compress_to_state(
        self,
        hidden_state: torch.Tensor,
        claims: List[str],
    ) -> torch.Tensor:
        """
        Compress hidden state and claims into compressed state vector.
        
        Args:
            hidden_state: Hidden state from model (batch, seq_len, d_model)
            claims: Extracted claims
        
        Returns:
            Compressed state (d_state,)
        """
        # Use mean pooling over sequence dimension
        if hidden_state.dim() == 3:
            compressed = hidden_state.mean(dim=1)  # (batch, d_model)
            compressed = compressed.squeeze(0)  # (d_model,)
        else:
            compressed = hidden_state.mean(dim=0)  # (d_model,)
        
        # Project to d_state dimension if needed
        if compressed.shape[-1] != self.d_state:
            # Simple linear projection (could be improved with learned projection)
            if compressed.shape[-1] > self.d_state:
                compressed = compressed[:self.d_state]
            else:
                # Pad if too small
                padding = torch.zeros(
                    self.d_state - compressed.shape[-1],
                    device=compressed.device,
                    dtype=compressed.dtype,
                )
                compressed = torch.cat([compressed, padding], dim=0)
        
        return compressed
    
    def compute_importance_scores(
        self,
        hidden_states: torch.Tensor,
        claims: List[str],
    ) -> torch.Tensor:
        """
        Compute importance scores for compressed states using neural network.
        
        Args:
            hidden_states: Hidden states (batch, seq_len, d_model) or (d_state,)
            claims: List of claims
        
        Returns:
            Importance scores (1,) for single state
        """
        # Ensure we have a compressed state vector
        if hidden_states.dim() == 3:
            state = hidden_states.mean(dim=1).squeeze(0)  # (d_model,)
        elif hidden_states.dim() == 2:
            state = hidden_states.mean(dim=0)  # (d_model,)
        else:
            state = hidden_states  # Already (d_state,)
        
        # Project to d_state if needed
        if state.shape[-1] != self.d_state:
            if state.shape[-1] > self.d_state:
                state = state[:self.d_state]
            else:
                padding = torch.zeros(
                    self.d_state - state.shape[-1],
                    device=state.device,
                    dtype=state.dtype,
                )
                state = torch.cat([state, padding], dim=0)
        
        # Score with network
        state = state.unsqueeze(0)  # (1, d_state)
        importance = self.importance_scorer(state)  # (1, 1)
        
        return importance.squeeze()  # Scalar
    
    def get_compression_ratio(
        self,
        original_tokens: int,
        num_claims: int,
    ) -> float:
        """Calculate compression ratio."""
        if num_claims == 0:
            return 0.0
        return num_claims / original_tokens
    
    def get_statistics(self) -> Dict:
        """Get compression statistics."""
        return {
            'target_claims': self.target_claims,
            'min_importance': self.min_importance,
            'd_state': self.d_state,
        }
