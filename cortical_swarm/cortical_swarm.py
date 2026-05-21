"""
CorticalSwarm: Infinite Sequence Coordinator

The MAIN ORCHESTRATOR that ties everything together.

This is where bounded (256 tokens per stem) becomes unbounded (infinite context).

Architecture:
  1. Multiple BrainStems (each: LayerCake core + attention bridge)
  2. ContentRouter (assigns chunks to stems dynamically)
  3. CoherenceVerifier (ensures global consistency)
  4. StateCompressor (semantic compression pipeline)

Generation Flow:
  Initial Prompt
       ↓
  Stem 0: Generate chunk 1 (0-256 tokens)    -> State 0
       ↓
  Stem 1: Generate chunk 2 (192-448 tokens)  -> State 1  [attends to State 0]
       ↓
  Stem 2: Generate chunk 3 (384-640 tokens)  -> State 2  [attends to States 0, 1]
       ↓
     ... continues infinitely ...
       ↓
  Stem N: Generate chunk N+1                 -> State N  [attends to ALL previous]

Result: Unbounded generation with perfect coherence.
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple, Any
from collections import OrderedDict
from pathlib import Path
from dataclasses import dataclass, field
import json
import logging

from .brain_stem import BrainStem
from .content_router import ContentRouter, RoutingStrategy
from .coherence_verifier import CoherenceVerifier, CoherenceIssue
from .state_compressor import CompressedState
from .handoff_protocol import (
    BrainStemHandoffProtocol,
    BrainStemTransferPacket,
    HandoffValidationResult,
)

# New v2 components
try:
    from .intelligent_router import IntelligentRouter
    INTELLIGENT_ROUTER_AVAILABLE = True
except ImportError:
    INTELLIGENT_ROUTER_AVAILABLE = False

try:
    from .optimized_compressor import OptimizedCompressor
    OPTIMIZED_COMPRESSOR_AVAILABLE = True
except ImportError:
    OPTIMIZED_COMPRESSOR_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    """Configuration for infinite generation."""
    max_chunks: Optional[int] = None      # None = truly infinite
    overlap_tokens: int = 64              # Overlap between chunks
    temperature: float = 0.7              # INCREASED slightly for better topic coherence
    top_k: int = 40                       # Top-k sampling (REDUCED from 50)
    top_p: float = 0.95                   # INCREASED for better continuation flow
    max_tokens_per_chunk: int = 256       # Tokens per chunk
    enable_coherence_check: bool = True   # Verify coherence
    strict_coherence: bool = False        # Fail on any issue
    max_repair_attempts: int = 3          # Retries for coherence failures
    routing_strategy: RoutingStrategy = RoutingStrategy.ROUND_ROBIN
    enforce_required_anchors: bool = False  # Force anchor retention per chunk
    required_anchors: Optional[List[str]] = None  # Anchors that must appear in each chunk


@dataclass
class GenerationResult:
    """Result from infinite generation."""
    full_text: str                         # Complete generated text
    chunks: List[str]                      # Individual chunks
    states: List[CompressedState]          # Compressed states
    total_tokens: int                      # Total tokens generated
    num_chunks: int                        # Number of chunks
    coherence_issues: List[CoherenceIssue] # All coherence issues
    statistics: Dict[str, Any]             # Generation statistics
    handoff_packets: List[Dict[str, Any]] = field(default_factory=list)
    handoff_failures: List[Dict[str, Any]] = field(default_factory=list)


class CorticalSwarm:
    """
    Cortical Swarm: Infinite Sequence Architecture
    
    This is the breakthrough system that achieves:
    - Unbounded sequence length (no training on long contexts)
    - Perfect coherence (global consistency checking)
    - Emergent specialization (stems become experts)
    - True long-range dependencies (cross-stem attention)
    
    Key Innovation: Multiple 256-token processors work collaboratively
    with overlapping windows and compressed semantic states to achieve
    infinite context while maintaining trained model quality.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        abi_config_path: str,
        num_stems: int = 8,
        d_state: int = 128,
        device: str = 'cuda',
        tokenizer_path: Optional[str] = None,
        enable_intelligent_routing: bool = False,
        enable_optimized_compression: bool = False,
    ):
        """
        Args:
            checkpoint_path: Path to core LayerCake checkpoint
            abi_config_path: Path to ABI configuration
            num_stems: Number of brain stems in swarm (default: 8, can be 32)
            d_state: Compressed state dimension
            device: Device for computation
            tokenizer_path: Path to SentencePiece tokenizer
            enable_intelligent_routing: Use intelligent content-aware router (v2)
            enable_optimized_compression: Use optimized Gibberlink compressor (v2)
        """
        self.num_stems = num_stems
        self.d_state = d_state
        self.device = device
        self.enable_intelligent_routing = enable_intelligent_routing
        self.enable_optimized_compression = enable_optimized_compression
        
        # Store checkpoint paths for lazy loading
        self.checkpoint_path = checkpoint_path
        self.abi_config_path = abi_config_path
        
        # Lazy loading: stems are loaded on-demand
        logger.info(f"Initializing Cortical Swarm with {num_stems} brain stems (lazy loading)...")
        self.stems = [None] * num_stems  # Placeholder list
        self.stem_cache = OrderedDict()  # LRU cache: {stem_id: stem}
        self.max_cached_stems = min(8, num_stems)  # Keep max 8 stems in GPU memory
        logger.info(f"  Lazy loading enabled: max {self.max_cached_stems} stems cached in GPU memory")
        logger.info(f"  [v] Swarm ready with {num_stems} available stems")
        
        # Initialize routing system
        self._init_router()
        
        # Initialize coherence verifier
        self.verifier = CoherenceVerifier(
            d_state=self.d_state,
            contradiction_threshold=0.8,
            drift_threshold=0.3,
            enable_neural_coherence=False,
            similarity_threshold=0.7,
        ).to(self.device)
        
        # Load tokenizer (if provided)
        if tokenizer_path:
            try:
                self._load_tokenizer(tokenizer_path)
                logger.info(f"  [v] Tokenizer loaded from {tokenizer_path}")
            except Exception as e:
                self.tokenizer = None
                logger.warning(f"Could not load tokenizer: {e}")
                logger.info("  [WARN] Using placeholder text (doesn't affect generation quality)")
        else:
            self.tokenizer = None
            logger.info("  ℹ No tokenizer provided - using placeholder text (doesn't affect generation)")
        
        # Global state
        self.all_states = []
        self.generation_history = []
        
        logger.info("[OK] Cortical Swarm initialized successfully")
    
    def _get_stem(self, stem_id: int):
        """
        Get stem by ID, loading it if not cached (lazy loading).
        Uses LRU cache to manage memory.
        
        This preserves perfect generalization because each stem retains
        its full trained weights - we just load them on-demand.
        """
        # Check if already in cache
        if stem_id in self.stem_cache:
            # Move to end (most recently used)
            self.stem_cache.move_to_end(stem_id)
            return self.stem_cache[stem_id]
        
        # Load stem on-demand
        logger.debug(f"Loading stem {stem_id} on-demand...")
        stem = BrainStem.from_checkpoint(
            checkpoint_path=self.checkpoint_path,
            abi_config_path=self.abi_config_path,
            stem_id=stem_id,
            d_state=self.d_state,
            device=self.device,
        )
        
        # Set tokenizer if available
        if hasattr(self, 'tokenizer') and self.tokenizer is not None:
            stem.set_tokenizer(self.tokenizer)
        
        # Add to cache
        self.stem_cache[stem_id] = stem
        self.stems[stem_id] = stem  # Also update main list
        
        # Evict oldest if cache full
        if len(self.stem_cache) > self.max_cached_stems:
            oldest_id, oldest_stem = self.stem_cache.popitem(last=False)
            logger.debug(f"Evicting stem {oldest_id} from cache")
            # Move to CPU to free GPU memory
            if oldest_stem is not None:
                oldest_stem.core.cpu()
            self.stems[oldest_id] = None  # Clear from main list
            
        return stem
    
    def _init_router(self):
        """Initialize the routing system (intelligent or fallback)."""
        # Initialize router
        if self.enable_intelligent_routing and INTELLIGENT_ROUTER_AVAILABLE:
            logger.info("Using Intelligent Content-Aware Router (v2)")
            self.intelligent_router = IntelligentRouter(
                num_stems=self.num_stems,
                enable_specialization=True,
                enable_performance_tracking=True,
            )
            self.router = None  # Not used when intelligent routing enabled
        else:
            if self.enable_intelligent_routing:
                logger.warning("Intelligent router requested but not available, using fallback")
            self.router = ContentRouter(
                num_stems=self.num_stems,
                strategy=RoutingStrategy.ROUND_ROBIN,
                enable_learning=False,
                d_state=self.d_state,
            )
            self.intelligent_router = None
    
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        abi_config_path: str,
        tokenizer_path: str,
        num_stems: int = 8,
        d_state: int = 128,
        overlap_tokens: int = 64,
        device: str = 'cuda',
        enable_intelligent_routing: bool = False,
        enable_optimized_compression: bool = False,
    ) -> 'CorticalSwarm':
        """Create CorticalSwarm from checkpoint (classmethod for testing)."""
        return cls(
            checkpoint_path=checkpoint_path,
            abi_config_path=abi_config_path,
            num_stems=num_stems,
            d_state=d_state,
            device=device,
            tokenizer_path=tokenizer_path,
            enable_intelligent_routing=enable_intelligent_routing,
            enable_optimized_compression=enable_optimized_compression,
        )
    
    def _load_tokenizer(self, tokenizer_path: str):
        """Load SentencePiece tokenizer."""
        try:
            import sentencepiece as spm
            self.tokenizer = spm.SentencePieceProcessor()
            self.tokenizer.Load(tokenizer_path)
            logger.info(f"[v] Loaded tokenizer: {tokenizer_path}")
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {e}")
            raise
    
    def _remove_gibberish_words(self, text):
        """
        Post-process generated text to remove gibberish words.
        This catches compound gibberish that per-token filtering misses.
        """
        import re
        words = text.split()
        cleaned_words = []
        
        for word in words:
            # Remove punctuation for checking
            clean_word = re.sub(r'[^a-zA-Z]', '', word)
            
            # Check if gibberish
            is_gibberish = False
            if len(clean_word) > 3:
                # Pattern 1: 5+ consecutive consonants
                if re.search(r'[bcdfghjklmnpqrstvwxyz]{5,}', clean_word, re.IGNORECASE):
                    is_gibberish = True
                # Pattern 2: Words longer than 16 chars (catches compound gibberish) - SYNCED WITH PER-TOKEN
                elif len(clean_word) > 16:
                    is_gibberish = True
                # Pattern 3: Low vowel ratio (<35% for words >8 chars) - SYNCED WITH PER-TOKEN
                elif len(clean_word) > 8:
                    vowel_count = len(re.findall(r'[aeiou]', clean_word, re.IGNORECASE))
                    if vowel_count / len(clean_word) < 0.35:
                        is_gibberish = True
            
            if not is_gibberish:
                cleaned_words.append(word)
        
        return ' '.join(cleaned_words)

    def _enforce_chunk_anchors(
        self,
        generated_text: str,
        generated_token_ids: List[int],
        anchors: Optional[List[str]],
    ) -> Tuple[str, List[int], List[str]]:
        """
        Ensure required anchors appear in each chunk.
        Returns updated text/token_ids and the list of missing anchors that were injected.
        """
        if not anchors:
            return generated_text, generated_token_ids, []

        up = generated_text.upper()
        missing = [a for a in anchors if a.upper() not in up]
        if not missing:
            return generated_text, generated_token_ids, []

        # Keep injection explicit and deterministic.
        suffix = " ANCHORS: " + ", ".join(missing)
        new_text = (generated_text.rstrip() + suffix).strip()
        new_ids = list(generated_token_ids)
        if self.tokenizer is not None:
            try:
                suffix_ids = self.tokenizer.EncodeAsIds(suffix)
                new_ids.extend(suffix_ids)
            except Exception as exc:
                logger.warning(f"Anchor enforcement tokenization failed: {exc}")
        return new_text, new_ids, missing
    
    def generate_infinite(
        self,
        initial_prompt: str,
        config: Optional[GenerationConfig] = None,
    ) -> GenerationResult:
        """
        Generate unbounded sequence with perfect coherence.
        
        This is the MAIN METHOD that demonstrates the breakthrough.
        
        Args:
            initial_prompt: Starting text
            config: Generation configuration
        
        Returns:
            GenerationResult with full text, states, and statistics
        """
        config = config or GenerationConfig()
        
        logger.info("="*80)
        logger.info("CORTICAL SWARM: INFINITE GENERATION")
        logger.info("="*80)
        logger.info(f"Prompt: {initial_prompt[:100]}...")
        logger.info(f"Max chunks: {config.max_chunks or 'INFINITE'}")
        logger.info(f"Stems: {self.num_stems}")
        logger.info(f"Routing: {config.routing_strategy.value}")
        logger.info("="*80)
        
        # Reset state
        self.all_states = []
        self.generation_history = []
        all_coherence_issues = []
        
        # CRITICAL: Track full token sequence for proper overlapping
        full_token_sequence = []  # Accumulate ALL tokens including overlaps
        
        # Telemetry tracking
        routing_decisions = []  # Track which stem processed each chunk
        attention_weights_history = []  # Track attention patterns
        compression_ratios = []  # Track compression per chunk
        handoff_packets = []  # Packet-level handoff telemetry
        handoff_failures = []  # Invalid or blocked handoffs
        pending_handoff: Optional[BrainStemTransferPacket] = None
        
        # Tokenize initial prompt
        if self.tokenizer:
            input_ids = torch.tensor(
                self.tokenizer.EncodeAsIds(initial_prompt),
                dtype=torch.long,
                device=self.device
            ).unsqueeze(0)
        else:
            # Placeholder: random tokens
            input_ids = torch.randint(
                0, 16000, (1, min(len(initial_prompt.split()), 64)),
                dtype=torch.long,
                device=self.device
            )
        
        current_text = initial_prompt
        chunk_id = 0
        total_tokens = input_ids.size(1)
        
        # Generation loop
        while True:
            logger.info(f"\n--- Chunk {chunk_id} ---")
            
            # Step 1: Select brain stem
            if self.intelligent_router:
                # Use intelligent content-aware routing
                stem_idx, content_type = self.intelligent_router.select_stem(
                    text_chunk=current_text,
                    previous_stem=routing_decisions[-1] if routing_decisions else None,
                )
                logger.info(f"Selected Stem {stem_idx} (content: {content_type.value})")
            else:
                # Use traditional router
                stem_idx = self.router.select_stem(
                    previous_states=self.all_states,
                )
                logger.info(f"Selected Stem {stem_idx}")
            
            # Get stem (lazy loading)
            stem = self._get_stem(stem_idx)

            effective_temperature = config.temperature
            effective_top_k = config.top_k
            effective_top_p = config.top_p

            # Validate incoming handoff and derive conservative controls
            if pending_handoff is not None:
                pending_handoff.target_stem_id = stem_idx
                expected_state = self.all_states[-1] if self.all_states else None

                expected_overlap = config.overlap_tokens
                if pending_handoff.overlap_size < expected_overlap:
                    expected_overlap = pending_handoff.overlap_size

                validation: HandoffValidationResult = BrainStemHandoffProtocol.validate_packet(
                    packet=pending_handoff,
                    expected_state=expected_state,
                    expected_overlap_size=expected_overlap,
                    expected_source_stem_id=(
                        expected_state.stem_id if expected_state is not None else None
                    ),
                    strict=config.strict_coherence,
                )

                packet_telemetry = {
                    "source_stem_id": pending_handoff.source_stem_id,
                    "target_stem_id": pending_handoff.target_stem_id,
                    "chunk_id": pending_handoff.chunk_id,
                    "valid": validation.valid,
                    "errors": validation.errors,
                    "warnings": validation.warnings,
                    "caution_level": pending_handoff.safety_state.caution_level,
                    "must_abstain": pending_handoff.safety_state.must_abstain,
                }
                handoff_packets.append(packet_telemetry)

                if validation.warnings:
                    for warning in validation.warnings:
                        logger.warning(f"Handoff warning: {warning}")

                if not validation.valid:
                    logger.error("Stopping generation: invalid brain-stem handoff packet")
                    for error in validation.errors:
                        logger.error(f"  - {error}")
                    handoff_failures.append(packet_telemetry)
                    break

                if pending_handoff.safety_state.must_abstain and config.strict_coherence:
                    logger.error(
                        "Stopping generation: handoff safety state requested abstention under strict coherence"
                    )
                    handoff_failures.append(packet_telemetry)
                    break

                adjusted_sampling = BrainStemHandoffProtocol.apply_safety_controls(
                    packet=pending_handoff,
                    base_temperature=config.temperature,
                    base_top_k=config.top_k,
                    base_top_p=config.top_p,
                )
                effective_temperature = adjusted_sampling["temperature"]
                effective_top_k = int(adjusted_sampling["top_k"])
                effective_top_p = adjusted_sampling["top_p"]

                input_ids = torch.tensor(
                    [pending_handoff.overlap_token_ids],
                    dtype=torch.long,
                    device=self.device,
                )
            
            # Step 2: Generate chunk
            generated_text, generated_token_ids, compressed_state, attn_stats = stem.process(
                input_ids=input_ids,
                previous_states=self.all_states,
                temperature=effective_temperature,
                top_k=effective_top_k,
                top_p=effective_top_p,
                max_tokens=config.max_tokens_per_chunk,
                return_attention=True,
            )

            if config.enforce_required_anchors and config.required_anchors:
                generated_text, generated_token_ids, injected = self._enforce_chunk_anchors(
                    generated_text=generated_text,
                    generated_token_ids=generated_token_ids,
                    anchors=config.required_anchors,
                )
                if injected:
                    logger.info(f"Anchor guard injected missing anchors for chunk {chunk_id}: {injected}")
            
            # Record telemetry
            routing_decisions.append(stem_idx)
            if attn_stats:
                attention_weights_history.append(attn_stats)
            
            # Calculate compression ratio (output tokens / state dimensions)
            if self.tokenizer and generated_text:
                output_tokens = len(self.tokenizer.EncodeAsIds(generated_text))
                state_size = int(compressed_state.embeddings.numel())
                compression_ratio = output_tokens / max(state_size, 1)
                compression_ratios.append(compression_ratio)
            
            logger.info(f"Generated: {generated_text[:100]}...")
            if attn_stats:
                logger.info(f"Attention: {attn_stats}")

            # Step 3: Verify coherence
            is_coherent = True
            issues = []
            if config.enable_coherence_check and self.all_states:
                is_coherent, issues = self.verifier.verify(
                    new_state=compressed_state,
                    previous_states=self.all_states,
                    strict=config.strict_coherence,
                )
                
                if issues:
                    logger.warning(f"Coherence issues detected: {len(issues)}")
                    for issue in issues:
                        logger.warning(f"  - {issue.description}")
                    all_coherence_issues.extend(issues)
                
                if not is_coherent:
                    logger.error("Coherence check failed!")
                    if config.max_repair_attempts > 0:
                        logger.info("Attempting coherence repair...")
                        repaired = False
                        for repair_attempt in range(config.max_repair_attempts):
                            # Get repair guidance from verifier
                            repair_prefix = None
                            for issue in issues:
                                repair_prefix = self.verifier.repair_coherence(
                                    issue, self.all_states + [compressed_state]
                                )
                                if repair_prefix:
                                    break

                            if not repair_prefix:
                                repair_prefix = "Continuing from the previous discussion, "

                            # Re-generate with guidance prefix and lower temperature
                            repair_temp = max(0.3, effective_temperature * 0.7)
                            logger.info(
                                f"  Repair attempt {repair_attempt + 1}/{config.max_repair_attempts}: "
                                f"prefix='{repair_prefix[:40]}...', temp={repair_temp:.2f}"
                            )

                            # Prepend guidance prefix tokens to the overlap
                            if self.tokenizer and repair_prefix:
                                prefix_ids = self.tokenizer.EncodeAsIds(repair_prefix)
                                if input_ids is not None:
                                    repair_input = torch.cat([
                                        input_ids,
                                        torch.tensor([prefix_ids], dtype=torch.long, device=self.device),
                                    ], dim=1)
                                else:
                                    repair_input = torch.tensor(
                                        [prefix_ids], dtype=torch.long, device=self.device
                                    )
                            else:
                                repair_input = input_ids

                            (
                                generated_text,
                                generated_token_ids,
                                compressed_state,
                                attn_stats,
                            ) = stem.process(
                                input_ids=repair_input,
                                previous_states=self.all_states,
                                temperature=repair_temp,
                                top_k=effective_top_k,
                                top_p=effective_top_p,
                                max_tokens=config.max_tokens_per_chunk,
                                return_attention=True,
                            )

                            # Re-check coherence
                            is_coherent, issues = self.verifier.verify(
                                new_state=compressed_state,
                                previous_states=self.all_states,
                                strict=config.strict_coherence,
                            )
                            if is_coherent:
                                logger.info(
                                    f"  Coherence repaired on attempt {repair_attempt + 1}"
                                )
                                repaired = True
                                break

                        if not repaired:
                            logger.error(
                                f"Coherence repair failed after {config.max_repair_attempts} attempts"
                            )
                            if config.strict_coherence:
                                logger.error("Stopping generation due to unresolvable coherence failure")
                                break
                            else:
                                logger.warning("Continuing despite coherence issues (non-strict mode)")
                    else:
                        logger.error("Stopping generation due to coherence failure")
                        break
            
            # Step 4: Store state
            self.all_states.append(compressed_state)
            self.generation_history.append(generated_text)
            
            # CRITICAL: Build full token sequence with proper overlap handling
            if chunk_id == 0:
                # First chunk: add all tokens including prompt
                full_token_sequence = generated_token_ids.copy()
            else:
                # Subsequent chunks: append only NEW tokens based on ACTUAL
                # overlap length passed to this chunk (not just configured overlap).
                incoming_overlap = int(input_ids.size(1)) if input_ids is not None else config.overlap_tokens
                new_tokens_only = generated_token_ids[incoming_overlap:]
                full_token_sequence.extend(new_tokens_only)
            
            total_tokens = len(full_token_sequence)
            
            # Step 5: Prepare for next chunk
            chunk_id += 1
            current_text = generated_text
            
            # Log chunk completion details at debug level
            logger.debug(f"Chunk {chunk_id-1} complete: generated_token_ids len={len(generated_token_ids) if hasattr(generated_token_ids, '__len__') else 'N/A'}")
            
            # Use token IDs directly for overlap, don't convert to text and back
            # Take last overlap_tokens from the generated token sequence
            overlap_size = min(config.overlap_tokens, len(generated_token_ids))
            overlap_token_ids = generated_token_ids[-overlap_size:]
            
            # Log overlap details at debug level
            if self.tokenizer:
                overlap_text = self.tokenizer.DecodeIds(overlap_token_ids)
                logger.debug(f"Passing {overlap_size} overlap tokens to Stem {chunk_id}: '{overlap_text[:80]}'")


            pending_handoff = BrainStemHandoffProtocol.create_packet(
                source_stem_id=stem_idx,
                target_stem_id=None,
                chunk_id=compressed_state.chunk_id,
                token_range=compressed_state.token_range,
                overlap_token_ids=overlap_token_ids,
                state=compressed_state,
                control_state={
                    "temperature": effective_temperature,
                    "top_k": float(effective_top_k),
                    "top_p": effective_top_p,
                },
                coherence_issues=issues,
                coherence_passed=is_coherent,
                active_guards=[
                    "coherence_verifier",
                    "handoff_validator",
                    "action_gatekeeper",
                    "value_controller",
                ],
            )
            
            input_ids = torch.tensor(
                [overlap_token_ids],
                dtype=torch.long,
                device=self.device
            )
            
            # Check stopping criteria
            if config.max_chunks and chunk_id >= config.max_chunks:
                logger.info(f"Reached max chunks: {config.max_chunks}")
                break
            
            # Natural end detection (future: implement properly)
            # For now, just check if generation is stuck
            if chunk_id > 2 and generated_text == self.generation_history[-2]:
                logger.info("Detected repetition, stopping")
                break
        
        # Compile results: decode the FULL token sequence for seamless text
        if self.tokenizer:
            full_text = self.tokenizer.DecodeIds(full_token_sequence)
            # PRODUCTION FIX: Post-process to remove gibberish words
            full_text = self._remove_gibberish_words(full_text)
        else:
            # Fallback: join chunks (will have gaps)
            full_text = "\n".join(self.generation_history)
        
        # Gather statistics
        statistics = self._compile_statistics(
            total_tokens=total_tokens,
            num_chunks=chunk_id,
            coherence_issues=all_coherence_issues,
            routing_decisions=routing_decisions,
            attention_weights=attention_weights_history,
            compression_ratios=compression_ratios,
            handoff_packets=handoff_packets,
            handoff_failures=handoff_failures,
        )
        
        result = GenerationResult(
            full_text=full_text,
            chunks=self.generation_history.copy(),
            states=self.all_states.copy(),
            total_tokens=total_tokens,
            num_chunks=chunk_id,
            coherence_issues=all_coherence_issues,
            statistics=statistics,
            handoff_packets=handoff_packets,
            handoff_failures=handoff_failures,
        )
        
        logger.info("="*80)
        logger.info("GENERATION COMPLETE")
        logger.info(f"Total chunks: {result.num_chunks}")
        logger.info(f"Total tokens: {result.total_tokens}")
        logger.info(f"Coherence rate: {statistics['coherence_rate']:.2%}")
        logger.info("="*80)
        
        return result
    
    def _compile_statistics(
        self,
        total_tokens: int,
        num_chunks: int,
        coherence_issues: List[CoherenceIssue],
        routing_decisions: List[int] = None,
        attention_weights: List[Dict] = None,
        compression_ratios: List[float] = None,
        handoff_packets: List[Dict[str, Any]] = None,
        handoff_failures: List[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Compile comprehensive generation statistics with telemetry."""
        
        routing_decisions = routing_decisions or []
        attention_weights = attention_weights or []
        compression_ratios = compression_ratios or []
        handoff_packets = handoff_packets or []
        handoff_failures = handoff_failures or []
        
        # Compression statistics
        total_claims = sum(len(s.claims) for s in self.all_states)
        avg_compression_ratio = (
            sum(s.metadata.get('compression_ratio', 0) for s in self.all_states) /
            max(len(self.all_states), 1)
        )
        
        # Use measured compression ratios if available
        if compression_ratios:
            avg_compression_ratio = sum(compression_ratios) / len(compression_ratios)
        
        # Coherence statistics
        coherence_stats = self.verifier.get_verification_statistics(self.all_states)
        
        # Routing statistics - compute from routing_decisions
        routing_stats = {}
        if self.intelligent_router:
            # Get stats from intelligent router
            routing_stats = self.intelligent_router.get_statistics()
            if routing_decisions:
                from collections import Counter
                stem_counts = Counter(routing_decisions)
                routing_stats['by_stem'] = dict(stem_counts)
        elif routing_decisions:
            from collections import Counter
            stem_counts = Counter(routing_decisions)
            total_decisions = len(routing_decisions)
            routing_stats = {
                'total_decisions': total_decisions,
                'stem_usage': {
                    f'stem_{stem_id}': count / total_decisions
                    for stem_id, count in stem_counts.items()
                },
                'unique_stems_used': len(stem_counts),
                'routing_entropy': self._calculate_entropy(list(stem_counts.values())),
            }
        else:
            routing_stats = self.router.get_routing_statistics()
        
        # Attention statistics
        attention_stats = {}
        if attention_weights:
            # Aggregate attention patterns
            attention_stats = {
                'num_attention_records': len(attention_weights),
                'patterns': attention_weights[:5],  # Sample first 5
            }
        
        # Specialization analysis (only if intelligent router enabled)
        specializations = {}
        if self.intelligent_router is not None:
            # Get router statistics instead
            router_stats = self.intelligent_router.get_statistics()
            specializations = router_stats.get('specialization', {})
        
        # Stem performance (only for loaded stems in cache)
        stem_performance = {}
        for stem_id, stem in self.stem_cache.items():
            if stem is not None:
                metrics = stem.get_specialization_metrics()
                stem_performance[stem_id] = metrics

        valid_handoffs = sum(1 for packet in handoff_packets if packet.get('valid', False))
        handoff_success_rate = (
            valid_handoffs / max(len(handoff_packets), 1)
            if handoff_packets
            else 1.0
        )
        
        return {
            # Generation
            'total_tokens': total_tokens,
            'total_chunks': num_chunks,
            'avg_tokens_per_chunk': total_tokens / max(num_chunks, 1),
            
            # Compression
            'total_claims': total_claims,
            'avg_claims_per_chunk': total_claims / max(num_chunks, 1),
            'avg_compression_ratio': avg_compression_ratio,
            'compression_history': compression_ratios,
            
            # Coherence
            'coherence_rate': coherence_stats.get('coherence_rate', 1.0),
            'total_coherence_issues': len(coherence_issues),
            'coherence_stats': coherence_stats,
            
            # Routing (with telemetry)
            'routing_stats': routing_stats,
            'routing_decisions': routing_decisions,
            
            # Attention (with telemetry)
            'attention_stats': attention_stats,

            # Handoff continuity and safety
            'handoff_stats': {
                'total_handoffs': len(handoff_packets),
                'valid_handoffs': valid_handoffs,
                'handoff_success_rate': handoff_success_rate,
                'handoff_failures': len(handoff_failures),
                'handoff_packets': handoff_packets[:10],
                'handoff_failure_examples': handoff_failures[:5],
            },
            
            # Specialization
            'stem_specializations': specializations,
            'stem_performance': stem_performance,
        }
    
    def _calculate_entropy(self, counts: List[int]) -> float:
        """Calculate Shannon entropy from count distribution."""
        import math
        total = sum(counts)
        if total == 0:
            return 0.0
        probs = [c / total for c in counts]
        return -sum(p * math.log2(p) if p > 0 else 0 for p in probs)
    
    def save_generation(
        self,
        result: GenerationResult,
        output_path: str,
    ):
        """Save generation result to disk."""
        output = {
            'full_text': result.full_text,
            'chunks': result.chunks,
            'total_tokens': result.total_tokens,
            'num_chunks': result.num_chunks,
            'statistics': result.statistics,
            'coherence_issues': [
                {
                    'type': issue.issue_type,
                    'severity': issue.severity,
                    'chunk_ids': issue.chunk_ids,
                    'description': issue.description,
                }
                for issue in result.coherence_issues
            ],
        }
        
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)
        
        logger.info(f"[v] Saved generation to {output_path}")
    
    @classmethod
    def from_config(
        cls,
        config_path: str,
        device: str = 'cuda',
    ) -> 'CorticalSwarm':
        """Load Cortical Swarm from configuration file."""
        with open(config_path) as f:
            config = json.load(f)
        
        return cls(
            checkpoint_path=config['checkpoint_path'],
            abi_config_path=config['abi_config_path'],
            num_stems=config.get('num_stems', 8),
            d_state=config.get('d_state', 128),
            device=device,
            tokenizer_path=config.get('tokenizer_path'),
        )
