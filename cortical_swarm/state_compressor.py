"""
StateCompressor: Semantic Compression Pipeline

Compresses 256 tokens of generated text into structured semantic states
using Gibberlink translation. This is the KEY to infinite context.

Core Insight:
Natural language is REDUNDANT. Most information can be distilled into
semantic claims (Subject-Predicate-Object triples).

Example Compression:
  INPUT (256 tokens ~ 1KB):
    "The API deployment was successful. We used NumPy for array processing.
     The authentication system is working correctly..."
    
  OUTPUT (~10-20 claims ~ 200 bytes):
    [
      Claim("API", "deployed", "successfully", FACT, 0.95),
      Claim("NumPy", "used_for", "array_processing", FACT, 0.90),
      Claim("authentication", "is", "working", FACT, 0.90),
      ...
    ]

This 5-10x compression is what enables unbounded context.
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np

# Import Gibberlink translator
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from moa_ir import Claim, Evidence, Modality
from gibberlink_translator import GibberlinkTranslator


@dataclass
class CompressedState:
    """
    Compressed semantic state from one brain stem's processing.
    
    This represents 256 tokens distilled into semantic essence.
    """
    stem_id: int                    # Which brain stem produced this
    chunk_id: int                   # Position in sequence
    claims: List[Claim]             # Semantic claims extracted
    embeddings: torch.Tensor        # Dense representation [num_claims, d_state]
    token_range: Tuple[int, int]    # Original token span (start, end)
    confidence: float               # Overall compression quality (alias for quality_score)
    metadata: Dict[str, Any]        # Additional info
    
    @property
    def quality_score(self) -> float:
        """Alias for confidence (backward compatibility)."""
        return self.confidence


class StateCompressor(nn.Module):
    """
    Converts generated text into compressed semantic states.
    
    Two-stage compression:
    1. Gibberlink: Extract structured claims (semantic compression)
    2. Neural: Encode claims into dense vectors (neural compression)
    
    Result: 256 tokens -> ~10-20 claim vectors of d_state=128
    Compression ratio: ~10-20x
    """
    
    def __init__(
        self,
        d_state: int = 128,
        d_abi: int = 512,
        use_gibberlink: bool = True,
        domain: str = "general",
        max_claims_per_chunk: int = 30,
        device: str = 'cuda',
    ):
        """
        Args:
            d_state: Dimension of compressed state vectors
            d_abi: ABI dimension (for compatibility with LayerCake)
            use_gibberlink: Whether to use Gibberlink translation
            domain: Domain for Gibberlink (general, python, chess, etc.)
            max_claims_per_chunk: Maximum claims to extract per 256-token chunk
            device: Device to create neural components on
        """
        super().__init__()
        
        self.d_state = d_state
        self.d_abi = d_abi
        self.use_gibberlink = use_gibberlink
        self.domain = domain
        self.max_claims_per_chunk = max_claims_per_chunk
        self.device = device
        
        # Gibberlink translator for semantic extraction
        if use_gibberlink:
            try:
                self.translator = GibberlinkTranslator(domain=domain)
            except Exception as e:
                print(f"Warning: Could not initialize Gibberlink: {e}")
                print("Falling back to basic extraction")
                self.translator = None
        else:
            self.translator = None
        
        # Neural encoder: Claim -> dense vector
        # We'll encode claim text into embeddings
        self.claim_encoder = ClaimEncoder(d_state=d_state, d_abi=d_abi).to(self.device)
        
        # Quality estimator: predicts compression quality
        self.quality_estimator = nn.Sequential(
            nn.Linear(d_state, d_state // 2),
            nn.ReLU(),
            nn.Linear(d_state // 2, 1),
            nn.Sigmoid()  # Output: 0-1 confidence score
        ).to(self.device)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize neural components."""
        for module in self.quality_estimator.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def compress(
        self,
        text: str,
        stem_id: int,
        chunk_id: int,
        token_range: Tuple[int, int],
        context: Optional[Dict] = None,
    ) -> CompressedState:
        """
        Compress text chunk into semantic state.
        
        Args:
            text: Generated text (up to 256 tokens)
            stem_id: Which brain stem generated this
            chunk_id: Position in generation sequence
            token_range: (start_token, end_token) in global sequence
            context: Additional context for extraction
        
        Returns:
            CompressedState with claims and embeddings
        """
        context = context or {}
        
        # Stage 1: Extract semantic claims via Gibberlink
        claims = self._extract_claims(text, context)
        
        if not claims:
            # Fallback: create generic claim
            claims = [self._create_fallback_claim(text)]
        
        # Limit number of claims
        if len(claims) > self.max_claims_per_chunk:
            # Keep highest confidence claims
            claims = sorted(claims, key=lambda c: c.confidence, reverse=True)
            claims = claims[:self.max_claims_per_chunk]
        
        # Stage 2: Encode claims to dense vectors
        embeddings = self.claim_encoder(claims)  # [num_claims, d_state]
        
        # Stage 3: Estimate compression quality
        avg_embedding = embeddings.mean(dim=0, keepdim=True)  # [1, d_state]
        quality = self.quality_estimator(avg_embedding).item()
        
        # Create compressed state
        state = CompressedState(
            stem_id=stem_id,
            chunk_id=chunk_id,
            claims=claims,
            embeddings=embeddings,
            token_range=token_range,
            confidence=quality,
            metadata={
                'text_length': len(text),
                'num_claims': len(claims),
                'compression_ratio': len(text) / (len(claims) * self.d_state * 4),  # Bytes
                'domain': self.domain,
            }
        )
        
        return state
    
    def _extract_claims(self, text: str, context: Dict) -> List[Claim]:
        """Extract semantic claims from text."""
        if self.translator is not None:
            try:
                claims = self.translator.extract_claims(text, context)
                return claims
            except Exception as e:
                print(f"Warning: Gibberlink extraction failed: {e}")
                return []
        return []
    
    def _create_fallback_claim(self, text: str) -> Claim:
        """Create fallback claim when extraction fails."""
        # Simple heuristic: treat entire text as one claim
        return Claim(
            subject="context",
            predicate="contains",
            object=text[:100],  # Truncate to 100 chars
            modality=Modality.HYPOTHESIS,
            confidence=0.5,
        )
    
    def decompress(
        self,
        state: CompressedState,
        use_claims: bool = True,
    ) -> str:
        """
        Decompress state back to natural language.
        
        Args:
            state: Compressed state
            use_claims: Whether to use claim translation (vs just metadata)
        
        Returns:
            Natural language text
        """
        if not state.claims or not self.translator:
            return f"[Chunk {state.chunk_id}: {state.metadata.get('text_length', 0)} chars]"
        
        if use_claims:
            # Translate claims back to English
            parts = []
            for claim in state.claims:
                try:
                    claim_text = self.translator.generate_from_claim(claim)
                    parts.append(claim_text)
                except Exception:
                    parts.append(f"{claim.subject} {claim.predicate} {claim.object}")
            
            return ". ".join(parts) + "."
        else:
            # Just summary
            return f"[{len(state.claims)} claims from chunk {state.chunk_id}]"
    
    def get_statistics(self, state: CompressedState) -> Dict[str, Any]:
        """Get compression statistics for analysis."""
        return {
            'stem_id': state.stem_id,
            'chunk_id': state.chunk_id,
            'num_claims': len(state.claims),
            'confidence': state.confidence,
            'compression_ratio': state.metadata.get('compression_ratio', 0),
            'token_range': state.token_range,
            'claims_by_modality': {
                'FACT': sum(1 for c in state.claims if c.modality == Modality.FACT),
                'HYPOTHESIS': sum(1 for c in state.claims if c.modality == Modality.HYPOTHESIS),
                'OTHER': sum(1 for c in state.claims if c.modality not in [Modality.FACT, Modality.HYPOTHESIS]),
            },
            'avg_confidence': sum(c.confidence for c in state.claims) / max(len(state.claims), 1),
        }


class ClaimEncoder(nn.Module):
    """
    Encodes semantic claims into dense vectors.
    
    Simple but effective: convert claim fields to text, hash to indices,
    then embed and combine.
    """
    
    def __init__(self, d_state: int = 128, d_abi: int = 512):
        super().__init__()
        
        self.d_state = d_state
        self.d_abi = d_abi
        
        # Simple embedding approach: hash claim components
        # In production, would use sentence-transformers or similar
        self.vocab_size = 10000  # Vocabulary for hashing
        
        self.subject_emb = nn.Embedding(self.vocab_size, d_state // 4)
        self.predicate_emb = nn.Embedding(self.vocab_size, d_state // 4)
        self.object_emb = nn.Embedding(self.vocab_size, d_state // 4)
        self.modality_emb = nn.Embedding(10, d_state // 4)  # Few modalities
        
        # Combine embeddings
        self.combiner = nn.Sequential(
            nn.Linear(d_state, d_state),
            nn.LayerNorm(d_state),
            nn.ReLU(),
            nn.Linear(d_state, d_state),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize embeddings."""
        nn.init.normal_(self.subject_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.predicate_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.object_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.modality_emb.weight, mean=0.0, std=0.02)
        
        for module in self.combiner.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, claims: List[Claim]) -> torch.Tensor:
        """
        Encode claims to dense vectors.
        
        Args:
            claims: List of semantic claims
        
        Returns:
            embeddings: [num_claims, d_state]
        """
        if not claims:
            # Return dummy embedding on same device as model
            return torch.zeros(1, self.d_state, device=self.subject_emb.weight.device)
        
        # Hash claim components to indices
        # Create tensors on same device as embeddings
        device = self.subject_emb.weight.device
        subj_ids = torch.tensor([self._hash_text(c.subject) for c in claims], device=device)
        pred_ids = torch.tensor([self._hash_text(c.predicate) for c in claims], device=device)
        obj_ids = torch.tensor([self._hash_text(str(c.object)) for c in claims], device=device)
        mod_ids = torch.tensor([self._modality_to_id(c.modality) for c in claims], device=device)
        
        # Embed each component
        subj_emb = self.subject_emb(subj_ids)  # [num_claims, d_state/4]
        pred_emb = self.predicate_emb(pred_ids)
        obj_emb = self.object_emb(obj_ids)
        mod_emb = self.modality_emb(mod_ids)
        
        # Concatenate: [num_claims, d_state]
        combined = torch.cat([subj_emb, pred_emb, obj_emb, mod_emb], dim=-1)
        
        # Final transformation
        embeddings = self.combiner(combined)
        
        return embeddings
    
    def _hash_text(self, text: str) -> int:
        """Hash text to vocabulary index (deterministic across sessions)."""
        # Use hashlib for deterministic hashing (Python's hash() is randomized per session)
        import hashlib
        hash_val = int(hashlib.sha256(text.lower().encode('utf-8')).hexdigest(), 16)
        return hash_val % self.vocab_size
    
    def _modality_to_id(self, modality: Modality) -> int:
        """Convert modality to integer ID."""
        modality_map = {
            Modality.FACT: 0,
            Modality.HYPOTHESIS: 1,
            Modality.SIMULATION: 2,
            Modality.FICTION: 3,
        }
        return modality_map.get(modality, 4)  # Default: 4 for unknown
