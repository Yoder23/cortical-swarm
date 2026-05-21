"""
BrainStem: Individual Processing Unit with Overlapping Windows

Each BrainStem is a LayerCake core that:
1. Processes 256 tokens locally (native capacity)
2. Attends to compressed states from ALL previous stems
3. Generates text enriched with long-range context
4. Compresses output to state for next stem

Key Innovation: OVERLAP
- Stem N processes tokens [N*192, N*192+256)
- 64-token overlap ensures continuity
- Previous states provide global context

Example (3 stems):
  Stem 0: tokens [0, 256)     ──► State 0
  Stem 1: tokens [192, 448)   ──► State 1  (attends to State 0)
  Stem 2: tokens [384, 640)   ──► State 2  (attends to States 0, 1)
  
Total coverage: 640 tokens
Each stem: 256 tokens (trained capacity)
Overlap: 64 tokens (25%)
"""

import torch
import torch.nn as nn
from typing import List, Optional, Dict, Tuple, Any
from pathlib import Path
import json
import re
import logging

logger = logging.getLogger(__name__)

# Import existing LayerCake architecture
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from layercake_model_fixed_abi import LayerCakeLMFixedABI
from .attention_bridge import AttentionBridge
from .state_compressor import StateCompressor, CompressedState
from .handoff_protocol import (
    BrainStemHandoffProtocol,
    BrainStemTransferPacket,
    HandoffValidationResult,
)


class BrainStem(nn.Module):
    """
    One processing unit in the Cortical Swarm.
    
    Combines:
    - LayerCake core (local 256-token processing)
    - AttentionBridge (cross-stem long-range context)
    - StateCompressor (semantic compression for next stems)
    
    This is where bounded (256 tokens) meets unbounded (infinite context).
    """
    
    def __init__(
        self,
        core_model: LayerCakeLMFixedABI,
        stem_id: int,
        d_state: int = 128,
        enable_attention_bridge: bool = True,
        overlap_tokens: int = 64,
        domain: str = "general",
    ):
        """
        Args:
            core_model: LayerCake core (pretrained on 256 tokens)
            stem_id: Unique identifier for this stem
            d_state: Compressed state dimension
            enable_attention_bridge: Whether to use cross-stem attention
            overlap_tokens: Number of tokens to overlap with previous stem
            domain: Domain for semantic extraction
        """
        super().__init__()
        
        self.core = core_model
        self.stem_id = stem_id
        self.d_model = core_model.d_model
        self.d_abi = core_model.d_abi
        self.d_state = d_state
        self.overlap_tokens = overlap_tokens
        self.domain = domain
        
        # Freeze core model (we don't retrain on long sequences)
        self._freeze_core()
        
        # Cross-stem attention (THE KEY INNOVATION)
        if enable_attention_bridge:
            self.attention_bridge = AttentionBridge(
                d_model=self.d_model,
                d_abi=self.d_abi,
                d_state=d_state,
                num_heads=8,
                dropout=0.1,
            )
            # Move attention bridge to same device as core
            self.attention_bridge = self.attention_bridge.to(core_model.lm_head.weight.device)
        else:
            self.attention_bridge = None
        
        # State compressor (semantic compression)
        self.compressor = StateCompressor(
            d_state=d_state,
            d_abi=self.d_abi,
            use_gibberlink=True,
            domain=domain,
            device=core_model.lm_head.weight.device,
        )
        # Move compressor to same device as core (redundant now but safe)
        self.compressor = self.compressor.to(core_model.lm_head.weight.device)
        
        # Tokenizer (for decoding generated IDs)
        self.tokenizer = None
        
        # Statistics tracking
        self.processing_stats = {
            'chunks_processed': 0,
            'total_tokens': 0,
            'avg_compression_ratio': 0.0,
            'attention_weights_history': [],
        }
    
    def set_tokenizer(self, tokenizer):
        """Set tokenizer for text decoding."""
        self.tokenizer = tokenizer
    
    def _is_gibberish_word(self, word):
        """
        Check if a single word is gibberish.
        Returns True if word fails any gibberish test.
        """
        clean_word = re.sub(r'[^a-zA-Z]', '', word)
        
        if len(clean_word) <= 3:
            return False  # Short words get a pass
        
        # Pattern 1: 5+ consecutive consonants
        if re.search(r'[bcdfghjklmnpqrstvwxyz]{5,}', clean_word, re.IGNORECASE):
            return True
        
        # Pattern 2: Words longer than 18 chars (catches compound gibberish)
        if len(clean_word) > 18:
            return True
        
        # Pattern 3: 3+ same character in a row (except common patterns like 'ee', 'oo')
        if re.search(r'([bcdfghjklmnpqrstvwxyz])\1{2,}', clean_word, re.IGNORECASE):
            return True
        
        # Pattern 4: Low vowel ratio (<30% for words >10 chars)
        if len(clean_word) > 10:
            vowel_count = len(re.findall(r'[aeiou]', clean_word, re.IGNORECASE))
            if vowel_count / len(clean_word) < 0.30:
                return True
        
        # Pattern 5: Very low vowel ratio (<35% for words >8 chars)
        if len(clean_word) > 8:
            vowel_count = len(re.findall(r'[aeiou]', clean_word, re.IGNORECASE))
            if vowel_count / len(clean_word) < 0.35:
                return True
        
        return False
    
    def _remove_gibberish_words(self, text):
        """
        Post-process generated text to remove gibberish words.
        Uses centralized _is_gibberish_word() logic.
        """
        words = text.split()
        cleaned_words = []
        
        for word in words:
            clean_word = re.sub(r'[^a-zA-Z]', '', word)
            if len(clean_word) <= 3 or not self._is_gibberish_word(clean_word):
                cleaned_words.append(word)
        
        return ' '.join(cleaned_words)
    
    def _freeze_core(self):
        """Freeze core model parameters."""
        for param in self.core.parameters():
            param.requires_grad = False
        self.core.eval()
    
    @torch.no_grad()
    def process(
        self,
        input_ids: torch.Tensor,
        previous_states: Optional[List[CompressedState]] = None,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        max_tokens: int = 256,
        return_attention: bool = False,
    ) -> Tuple[str, CompressedState, Optional[Dict]]:
        """
        Process input with awareness of previous stems' states.
        
        Args:
            input_ids: [batch, seq] input token IDs
            previous_states: Compressed states from earlier stems
            temperature: Sampling temperature
            top_k: Top-k sampling
            top_p: Nucleus sampling
            max_tokens: Maximum tokens to generate
            return_attention: Whether to return attention statistics
        
        Returns:
            generated_text: Generated natural language
            compressed_state: Compressed semantic state for next stem
            attention_stats: (Optional) Attention analysis
        """
        self.core.eval()
        
        B, T_in = input_ids.shape
        device = input_ids.device
        
        # Step 1: Encode input through core
        h_core, h_abi = self.core.encode_core(input_ids)
        
        # Step 2: Enrich with cross-stem attention (if available)
        if self.attention_bridge is not None and previous_states:
            # Convert compressed states to tensors
            state_tensors = [s.embeddings.to(device) for s in previous_states]
            
            # Attend to previous states
            if return_attention:
                h_abi_enriched, attn_weights = self.attention_bridge(
                    current_hidden=h_abi,
                    compressed_states=state_tensors,
                    return_attention_weights=True,
                )
                
                # Collect attention statistics
                attn_stats = self.attention_bridge.get_attention_statistics(
                    current_hidden=h_abi,
                    compressed_states=state_tensors,
                )
            else:
                h_abi_enriched = self.attention_bridge(
                    current_hidden=h_abi,
                    compressed_states=state_tensors,
                    return_attention_weights=False,
                )
                attn_weights = None
                attn_stats = None
        else:
            # No cross-stem attention
            h_abi_enriched = h_abi
            attn_weights = None
            attn_stats = None
        
        # Step 3: Generate tokens autoregressively  
        # Use enriched h_abi for first token to incorporate cross-stem context
        generated_ids = input_ids[0].tolist()
        initial_context_length = len(generated_ids)  # Remember where new generation starts
        
        with torch.no_grad():
            # Check if we have enriched context from previous stems
            use_enriched_first = (h_abi_enriched is not None)
            
            for step in range(max_tokens):
                # For FIRST token only, use enriched h_abi if available
                if step == 0 and use_enriched_first:
                    logits_from_enriched = self.core.decode_from_abi(h_abi_enriched)
                    next_logits = logits_from_enriched[0, -1, :] / temperature
                else:
                    # Standard autoregressive generation
                    context = generated_ids[-256:]
                    context_tensor = torch.tensor([context], dtype=torch.long, device=device)
                    logits, _ = self.core(context_tensor, domain_mask=None)
                    next_logits = logits[0, -1, :] / temperature
                
                # CRITICAL FIX: Apply repetition penalty to prevent cumulative loops
                # Penalize tokens that appear in recent context (last 64 tokens)
                repetition_penalty = 1.5  # >1.0 reduces probability of repeated tokens (sweet spot for quality vs diversity)
                recent_context = generated_ids[-64:]  # Look at last 64 tokens
                for token_id in set(recent_context):  # Use set to avoid duplicate penalties
                    if token_id < next_logits.size(0):
                        # Divide logit by penalty (reduces probability)
                        next_logits[token_id] /= repetition_penalty
                
                # Apply top-k filtering (common for both enriched and standard)
                if top_k > 0:
                    top_k_val = min(top_k, next_logits.size(-1))
                    top_k_logits, top_k_indices = torch.topk(next_logits, top_k_val)
                    next_logits_filtered = torch.full_like(next_logits, float('-inf'))
                    next_logits_filtered.scatter_(0, top_k_indices, top_k_logits)
                    next_logits = next_logits_filtered
                
                # Apply nucleus (top-p) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    sorted_probs = torch.softmax(sorted_logits, dim=-1)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    
                    # Find cutoff index
                    sorted_indices_to_remove = cumulative_probs > top_p
                    if sorted_indices_to_remove[0]:
                        sorted_indices_to_remove[0] = False
                    else:
                        sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                        sorted_indices_to_remove[0] = False
                    
                    indices_to_remove = torch.zeros_like(next_logits, dtype=torch.bool)
                    indices_to_remove[sorted_indices] = sorted_indices_to_remove
                    next_logits[indices_to_remove] = float('-inf')
                
                # Ensure valid logits
                if torch.all(torch.isinf(next_logits)):
                    # Fallback
                    context = generated_ids[-256:]
                    context_tensor = torch.tensor([context], dtype=torch.long, device=device)
                    logits, _ = self.core(context_tensor, domain_mask=None)
                    next_logits = logits[0, -1, :] / temperature
                
                # Sample with COMPOUND gibberish filtering
                probs = torch.softmax(next_logits, dim=-1)
                next_token = None
                max_resample_attempts = 15  # INCREASED for aggressive compound filtering
                
                for attempt in range(max_resample_attempts):
                    if torch.isnan(probs).any() or probs.sum() == 0:
                        candidate_token = torch.randint(0, probs.size(0), (1,), device=device).item()
                    else:
                        candidate_token = torch.multinomial(probs, num_samples=1).item()
                    
                    # Validate token by decoding AND checking compound with previous tokens
                    if hasattr(self, 'tokenizer') and self.tokenizer is not None:
                        try:
                            # Decode the candidate token alone
                            candidate_text = self.tokenizer.DecodeIds([candidate_token])
                            
                            # CRITICAL: Check compound with last 3-5 tokens to catch gibberish formation
                            # This prevents "histor" + "ich" + "urge" = "historichurge"
                            window_size = min(5, len(generated_ids))
                            if window_size > 0:
                                recent_tokens = generated_ids[-window_size:]
                                compound_sequence = recent_tokens + [candidate_token]
                                compound_text = self.tokenizer.DecodeIds(compound_sequence)
                                
                                # Extract the LAST WORD from compound (the one being formed)
                                compound_words = re.findall(r'\b[a-zA-Z]+\b', compound_text)
                                if compound_words:
                                    last_compound_word = compound_words[-1]
                                    
                                    # Check if compound word is gibberish
                                    is_gibberish = self._is_gibberish_word(last_compound_word)
                                else:
                                    is_gibberish = False
                            else:
                                # First token, just check it alone
                                is_gibberish = False
                                clean_word = re.sub(r'[^a-zA-Z]', '', candidate_text)
                                if len(clean_word) > 3:
                                    is_gibberish = self._is_gibberish_word(clean_word)
                            
                            if not is_gibberish:
                                next_token = candidate_token
                                break
                            else:
                                # Compound gibberish detected, penalize and resample
                                if attempt < max_resample_attempts - 1:
                                    probs[candidate_token] = 0.0
                                    if probs.sum() > 0:
                                        probs = probs / probs.sum()
                                    else:
                                        probs = torch.softmax(next_logits, dim=-1)
                                else:
                                    # Last attempt - accept it but log warning
                                    logger.debug(f"Accepting potentially gibberish token after {max_resample_attempts} attempts")
                                    next_token = candidate_token
                        except:
                            # If decoding fails, accept the token
                            next_token = candidate_token
                            break
                    else:
                        # No tokenizer available, accept token
                        next_token = candidate_token
                        break
                
                # Fallback if no token selected
                if next_token is None:
                    next_token = candidate_token
                
                # Append
                generated_ids.append(next_token)
                
                # Check for EOS (but generate at least 10 tokens)
                if step >= 10 and (next_token == 0 or next_token == 2):  # Common EOS token IDs
                    break
        
        # Step 4: Decode generated IDs to text using actual tokenizer
        new_token_count = len(generated_ids) - T_in
        logger.debug(f"Stem {self.stem_id}: Generated {new_token_count} new tokens")
        
        if hasattr(self, 'tokenizer') and self.tokenizer is not None:
            try:
                # Decode FULL generated sequence
                full_text = self.tokenizer.DecodeIds(generated_ids)
                logger.debug(f"Stem {self.stem_id}: FULL TEXT ({len(generated_ids)} tokens): '{full_text[:100]}'")
                
                # Only return the newly generated tokens
                new_tokens = generated_ids[T_in:]
                if new_tokens:
                    logger.debug(f"Stem {self.stem_id}: Decoding {len(new_tokens)} new tokens")
                    generated_text = self.tokenizer.DecodeIds(new_tokens)
                    logger.debug(f"Stem {self.stem_id}: Decoded text: '{generated_text[:100]}'")
                    
                    # SMART POST-PROCESSING: Now that we have compound gibberish prevention,
                    # we can safely clean WITHOUT breaking handoffs. The n-gram lookahead
                    # prevents gibberish formation, so this should rarely trigger.
                    original_text = generated_text
                    generated_text = self._remove_gibberish_words(generated_text)
                    
                    # If cleaning removed words, re-encode to keep token IDs synchronized
                    if generated_text != original_text:
                        logger.debug(f"Stem {self.stem_id}: Cleaned residual gibberish (rare with n-gram filtering)")
                        cleaned_ids = self.tokenizer.EncodeAsIds(generated_text)
                        generated_ids = generated_ids[:T_in] + cleaned_ids
                else:
                    generated_text = ""
                    logger.debug(f"Stem {self.stem_id}: No new tokens generated")
            except Exception as e:
                logger.warning(f"Tokenizer decode failed: {e}")
                generated_text = f"[Generated {len(generated_ids) - T_in} tokens from stem {self.stem_id}]"
        else:
            logger.debug(f"Stem {self.stem_id}: No tokenizer available")
            generated_text = f"[Generated {len(generated_ids) - T_in} tokens from stem {self.stem_id}]"
        
        # Step 5: Compress output to state
        chunk_id = self.processing_stats['chunks_processed']
        token_start = chunk_id * (256 - self.overlap_tokens)
        token_end = token_start + len(generated_ids)
        
        compressed_state = self.compressor.compress(
            text=generated_text,
            stem_id=self.stem_id,
            chunk_id=chunk_id,
            token_range=(token_start, token_end),
            context={'domain': self.domain},
        )
        
        # Update statistics
        self.processing_stats['chunks_processed'] += 1
        self.processing_stats['total_tokens'] += len(generated_ids) - T_in
        
        # Return both text AND token IDs for proper overlap handling
        if return_attention:
            return generated_text, generated_ids, compressed_state, attn_stats
        return generated_text, generated_ids, compressed_state, None

    def build_transfer_packet(
        self,
        generated_token_ids: List[int],
        compressed_state: CompressedState,
        control_state: Optional[Dict[str, float]] = None,
        coherence_issues: Optional[List[Any]] = None,
        coherence_passed: bool = True,
        target_stem_id: Optional[int] = None,
    ) -> BrainStemTransferPacket:
        """Create a versioned handoff packet for the next stem."""
        overlap_size = min(self.overlap_tokens, len(generated_token_ids))
        overlap_tokens = generated_token_ids[-overlap_size:]
        return BrainStemHandoffProtocol.create_packet(
            source_stem_id=self.stem_id,
            target_stem_id=target_stem_id,
            chunk_id=compressed_state.chunk_id,
            token_range=compressed_state.token_range,
            overlap_token_ids=overlap_tokens,
            state=compressed_state,
            control_state=control_state,
            coherence_issues=coherence_issues or [],
            coherence_passed=coherence_passed,
            active_guards=["coherence_verifier", "handoff_validator"],
        )

    def validate_incoming_packet(
        self,
        packet: BrainStemTransferPacket,
        expected_state: Optional[CompressedState],
        strict: bool = False,
    ) -> HandoffValidationResult:
        """Validate a packet before using it as this stem's input."""
        expected_overlap = min(self.overlap_tokens, packet.overlap_size)
        return BrainStemHandoffProtocol.validate_packet(
            packet=packet,
            expected_state=expected_state,
            expected_overlap_size=expected_overlap,
            expected_source_stem_id=(expected_state.stem_id if expected_state else None),
            strict=strict,
        )
    
    def get_specialization_metrics(self) -> Dict[str, Any]:
        """
        Measure if this stem has specialized.
        
        Analyzes processing history to detect:
        - Content type specialization (facts vs narratives)
        - Compression pattern evolution
        - Attention focus patterns
        """
        return {
            'stem_id': self.stem_id,
            'chunks_processed': self.processing_stats['chunks_processed'],
            'total_tokens': self.processing_stats['total_tokens'],
            'avg_tokens_per_chunk': (
                self.processing_stats['total_tokens'] / 
                max(self.processing_stats['chunks_processed'], 1)
            ),
            # Future: Add more sophisticated metrics
            # - Modality distribution (FACT vs HYPOTHESIS)
            # - Attention entropy over time
            # - Compression quality trends
        }
    
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        abi_config_path: str,
        stem_id: int,
        d_state: int = 128,
        device: str = 'cuda',
    ) -> 'BrainStem':
        """
        Create BrainStem from existing LayerCake checkpoint.
        
        Args:
            checkpoint_path: Path to core model checkpoint
            abi_config_path: Path to ABI configuration JSON
            stem_id: Unique ID for this stem
            d_state: Compressed state dimension
            device: Device to load model on
        
        Returns:
            BrainStem instance with loaded weights
        """
        # Load checkpoint first to get actual dimensions
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Extract dimensions from checkpoint (these are the ACTUAL trained dimensions)
        d_model = checkpoint.get('d_model', 512)
        d_abi = checkpoint.get('d_abi', 512)
        vocab_size = checkpoint.get('vocab_size', 16000)
        seq_len = checkpoint.get('seq_len', 256)
        
        # Load ABI config for domain names
        with open(abi_config_path) as f:
            abi_config = json.load(f)
        
        domains_cfg = abi_config.get('domains', {})
        domain_names = domains_cfg.get('names', ["python", "chess"])
        
        # Create core model with dimensions from checkpoint
        core_model = LayerCakeLMFixedABI(
            vocab_size=vocab_size,
            d_model=d_model,
            d_abi=d_abi,
            n_core_layers=6,
            n_heads=8,
            d_ff=2048,
            domain_names=domain_names,
            max_seq_len=seq_len,
            use_router=True,
        ).to(device)
        
        # Load checkpoint weights
        if 'state_dict' in checkpoint:
            core_model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            core_model.load_state_dict(checkpoint, strict=False)
        
        # Create BrainStem
        stem = cls(
            core_model=core_model,
            stem_id=stem_id,
            d_state=d_state,
            enable_attention_bridge=True,
            overlap_tokens=64,
        )
        
        return stem

    @classmethod
    def from_v2_checkpoint(
        cls,
        checkpoint_path: str,
        abi_config_path: str,
        stem_id: int,
        d_state: int = 128,
        device: str = 'cuda',
    ) -> 'BrainStem':
        """
        Create BrainStem from a LayerCake V2 checkpoint.

        V2 uses RoPE + SDPA + SwiGLU and supports longer sequences natively.

        Args:
            checkpoint_path: Path to V2 model checkpoint
            abi_config_path: Path to ABI configuration JSON
            stem_id: Unique ID for this stem
            d_state: Compressed state dimension
            device: Device to load model on

        Returns:
            BrainStem instance with loaded V2 weights
        """
        from layercake_model_v2 import LayerCakeLMv2

        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        d_model = checkpoint.get('d_model', 512)
        d_abi = checkpoint.get('d_abi', 512)
        vocab_size = checkpoint.get('vocab_size', 16000)
        seq_len = checkpoint.get('seq_len', 2048)
        n_core_layers = checkpoint.get('n_core_layers', 6)
        n_heads = checkpoint.get('n_heads', 8)
        d_ff = checkpoint.get('d_ff', 1408)

        with open(abi_config_path) as f:
            abi_config = json.load(f)

        domains_cfg = abi_config.get('domains', {})
        domain_names = domains_cfg.get('names', ["python", "chess"])

        core_model = LayerCakeLMv2(
            vocab_size=vocab_size,
            d_model=d_model,
            d_abi=d_abi,
            n_core_layers=n_core_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            domain_names=domain_names,
            max_seq_len=seq_len,
            use_router=True,
        ).to(device)

        if 'state_dict' in checkpoint:
            core_model.load_state_dict(checkpoint['state_dict'], strict=False)
        else:
            core_model.load_state_dict(checkpoint, strict=False)

        stem = cls(
            core_model=core_model,
            stem_id=stem_id,
            d_state=d_state,
            enable_attention_bridge=True,
            overlap_tokens=64,
        )

        return stem
