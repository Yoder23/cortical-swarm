"""
ContentRouter: Dynamic Stem Assignment

Routes content chunks to appropriate brain stems based on:
1. Load balancing (distribute work evenly)
2. Specialization (if stems have emerged expertise)
3. Content affinity (similar content to same stem)

This enables emergent specialization - stems can become experts in
specific types of content (facts, narratives, technical, etc.)
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum

from .state_compressor import CompressedState


class RoutingStrategy(Enum):
    """Strategies for assigning chunks to stems."""
    ROUND_ROBIN = "round_robin"           # Simple rotation
    LOAD_BALANCED = "load_balanced"       # Balance by workload
    CONTENT_BASED = "content_based"       # Route by content type
    LEARNED = "learned"                   # Neural router (future)


class ContentRouter(nn.Module):
    """
    Routes content chunks to brain stems dynamically.
    
    Starts simple (round-robin) and can evolve to learned routing
    based on performance metrics.
    """
    
    def __init__(
        self,
        num_stems: int = 8,
        strategy: RoutingStrategy = RoutingStrategy.ROUND_ROBIN,
        d_state: int = 128,
        enable_learning: bool = False,
    ):
        """
        Args:
            num_stems: Number of brain stems available
            strategy: Initial routing strategy
            d_state: Compressed state dimension
            enable_learning: Whether to learn routing over time
        """
        super().__init__()
        
        self.num_stems = num_stems
        self.strategy = strategy
        self.d_state = d_state
        self.enable_learning = enable_learning
        
        # Tracking
        self.stem_workloads = [0] * num_stems
        self.stem_specializations = [None] * num_stems
        self.routing_history = []
        
        # Round-robin counter
        self.rr_counter = 0
        
        # Future: Learned router
        if enable_learning:
            self.neural_router = self._build_neural_router()
        else:
            self.neural_router = None
    
    def _build_neural_router(self) -> nn.Module:
        """Build neural router for learned assignment."""
        # Future implementation: predict best stem based on content
        return nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_stems),
            nn.Softmax(dim=-1)
        )
    
    def select_stem(
        self,
        content_embedding: Optional[torch.Tensor] = None,
        previous_states: Optional[List[CompressedState]] = None,
        context: Optional[Dict] = None,
    ) -> int:
        """
        Select which brain stem should process next chunk.
        
        Args:
            content_embedding: Optional embedding of content to route
            previous_states: History of compressed states
            context: Additional routing context
        
        Returns:
            stem_id: Index of selected brain stem
        """
        if self.strategy == RoutingStrategy.ROUND_ROBIN:
            return self._round_robin()
        
        elif self.strategy == RoutingStrategy.LOAD_BALANCED:
            return self._load_balanced()
        
        elif self.strategy == RoutingStrategy.CONTENT_BASED:
            return self._content_based(content_embedding, previous_states)
        
        elif self.strategy == RoutingStrategy.LEARNED:
            if self.neural_router is not None and content_embedding is not None:
                return self._learned_route(content_embedding)
            else:
                # Fallback to round-robin
                return self._round_robin()
        
        else:
            return self._round_robin()
    
    def _round_robin(self) -> int:
        """Simple round-robin assignment."""
        stem_id = self.rr_counter % self.num_stems
        self.rr_counter += 1
        self._update_workload(stem_id)
        return stem_id
    
    def _load_balanced(self) -> int:
        """Assign to stem with lowest workload."""
        # Find stem with minimum workload
        min_workload = min(self.stem_workloads)
        candidates = [
            i for i, w in enumerate(self.stem_workloads) 
            if w == min_workload
        ]
        
        # If multiple candidates, pick first
        stem_id = candidates[0] if candidates else 0
        self._update_workload(stem_id)
        return stem_id
    
    def _content_based(
        self,
        content_embedding: Optional[torch.Tensor],
        previous_states: Optional[List[CompressedState]],
    ) -> int:
        """
        Route based on content similarity.
        
        Idea: If stem has processed similar content before,
        send new similar content to same stem (specialization).
        """
        if not previous_states or content_embedding is None:
            return self._round_robin()
        
        # Compute similarity with each stem's history
        stem_similarities = [0.0] * self.num_stems
        
        for state in previous_states:
            stem_id = state.stem_id
            # Cosine similarity
            state_emb = state.embeddings.mean(dim=0)  # Average embedding
            similarity = torch.cosine_similarity(
                content_embedding.unsqueeze(0),
                state_emb.unsqueeze(0),
                dim=-1
            ).item()
            stem_similarities[stem_id] += similarity
        
        # Normalize by number of chunks each stem processed
        for i in range(self.num_stems):
            count = sum(1 for s in previous_states if s.stem_id == i)
            if count > 0:
                stem_similarities[i] /= count
        
        # Select stem with highest similarity
        stem_id = int(torch.tensor(stem_similarities).argmax())
        self._update_workload(stem_id)
        return stem_id
    
    def _learned_route(self, content_embedding: torch.Tensor) -> int:
        """Use neural router to select stem."""
        with torch.no_grad():
            probs = self.neural_router(content_embedding)
            stem_id = int(probs.argmax())
        self._update_workload(stem_id)
        return stem_id
    
    def _update_workload(self, stem_id: int):
        """Update workload tracking."""
        self.stem_workloads[stem_id] += 1
        self.routing_history.append(stem_id)
    
    def get_routing_statistics(self) -> Dict[str, Any]:
        """Get routing statistics for analysis."""
        total_chunks = sum(self.stem_workloads)
        
        return {
            'total_chunks_routed': total_chunks,
            'workload_per_stem': self.stem_workloads.copy(),
            'workload_balance': (
                max(self.stem_workloads) / max(min(self.stem_workloads), 1)
            ),
            'routing_history_last_100': self.routing_history[-100:],
            'stem_utilization': [
                w / max(total_chunks, 1) for w in self.stem_workloads
            ],
        }
    
    def detect_specialization(
        self,
        previous_states: List[CompressedState],
    ) -> Dict[int, Dict[str, Any]]:
        """
        Detect if stems have specialized.
        
        Analyzes routing history and content patterns to determine
        if stems have emerged domain expertise.
        
        Returns:
            specialization_map: {stem_id: {type, confidence, metrics}}
        """
        specializations = {}
        
        for stem_id in range(self.num_stems):
            # Get all states from this stem
            stem_states = [s for s in previous_states if s.stem_id == stem_id]
            
            if not stem_states:
                specializations[stem_id] = {
                    'type': 'unused',
                    'confidence': 0.0,
                    'num_chunks': 0,
                }
                continue
            
            # Analyze content patterns
            fact_count = 0
            hypothesis_count = 0
            total_claims = 0
            
            for state in stem_states:
                stats = state.metadata.get('claims_by_modality', {})
                fact_count += stats.get('FACT', 0)
                hypothesis_count += stats.get('HYPOTHESIS', 0)
                total_claims += state.metadata.get('num_claims', 0)
            
            # Compute specialization type
            if total_claims == 0:
                spec_type = 'general'
                confidence = 0.5
            elif fact_count / total_claims > 0.7:
                spec_type = 'factual'
                confidence = fact_count / total_claims
            elif hypothesis_count / total_claims > 0.7:
                spec_type = 'reasoning'
                confidence = hypothesis_count / total_claims
            else:
                spec_type = 'general'
                confidence = 0.5
            
            specializations[stem_id] = {
                'type': spec_type,
                'confidence': confidence,
                'num_chunks': len(stem_states),
                'fact_ratio': fact_count / max(total_claims, 1),
                'hypothesis_ratio': hypothesis_count / max(total_claims, 1),
            }
        
        return specializations
