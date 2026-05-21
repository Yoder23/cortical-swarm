"""
Cortical Swarm: Infinite Sequence Architecture

This package implements the Cortical Swarm architecture for unbounded
sequence length generation without retraining on long contexts.

Components:
- AttentionBridge: Cross-stem attention mechanism
- BrainStem: Individual processing unit with overlapping windows
- StateCompressor: Semantic compression via structured IR
- ContentRouter: Dynamic assignment to specialized stems
- CoherenceVerifier: Global consistency checking
- CorticalSwarm: Main coordinator orchestrating everything

Key Innovation:
Multiple LayerCake cores work collaboratively with overlapping attention
windows, using compressed semantic states to achieve infinite context
while each core only processes 256 tokens.
"""

from .handoff_protocol import (
    BrainStemHandoffProtocol,
    BrainStemTransferPacket,
    HandoffSafetyState,
    HandoffValidationResult,
)

try:
    from .state_compressor import StateCompressor, CompressedState
    from .coherence_verifier import CoherenceVerifier, CoherenceIssue
    from .content_router import ContentRouter
    from .attention_bridge import AttentionBridge
    from .brain_stem import BrainStem
    from .cortical_swarm import CorticalSwarm
    _FULL_AVAILABLE = True
except ImportError:
    _FULL_AVAILABLE = False

__all__ = [
    'AttentionBridge',
    'BrainStem',
    'StateCompressor',
    'ContentRouter',
    'CoherenceVerifier',
    'BrainStemHandoffProtocol',
    'BrainStemTransferPacket',
    'HandoffSafetyState',
    'HandoffValidationResult',
    'CorticalSwarm',
]

__version__ = '1.0.0'
