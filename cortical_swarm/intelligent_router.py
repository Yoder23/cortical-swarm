"""
Intelligent Content Router for Cortical Swarm v2.0

Routes chunks to stems based on:
1. Content type classification (narrative, technical, dialogue, code)
2. Stem specialization tracking
3. Performance history
4. Load balancing

This enables emergent specialization where stems become domain experts.
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple, Any
from enum import Enum
import re
from collections import defaultdict

from .state_compressor import CompressedState


class ContentType(Enum):
    """Types of content for intelligent routing."""
    NARRATIVE = "narrative"
    TECHNICAL = "technical"
    DIALOGUE = "dialogue"
    CODE = "code"
    GENERAL = "general"


class IntelligentRouter:
    """
    Intelligent content-aware router for 32-stem architecture.
    
    Routes content to specialized stem groups:
    - Stems 0-7: Narrative content
    - Stems 8-15: Technical content
    - Stems 16-23: Dialogue content
    - Stems 24-31: Code content
    """
    
    def __init__(
        self,
        num_stems: int = 32,
        enable_specialization: bool = True,
        enable_performance_tracking: bool = True,
    ):
        """
        Args:
            num_stems: Total number of stems (should be 32)
            enable_specialization: Use stem groups for content types
            enable_performance_tracking: Track stem performance for optimization
        """
        self.num_stems = num_stems
        self.enable_specialization = enable_specialization
        self.enable_performance_tracking = enable_performance_tracking
        
        # Stem group assignments (8 stems per content type)
        self.stem_groups = {
            ContentType.NARRATIVE: list(range(0, 8)),
            ContentType.TECHNICAL: list(range(8, 16)),
            ContentType.DIALOGUE: list(range(16, 24)),
            ContentType.CODE: list(range(24, 32)),
        }
        
        # Round-robin counters per group
        self.group_counters = {ct: 0 for ct in ContentType}
        
        # Performance tracking
        if enable_performance_tracking:
            self.stem_performance = {
                i: {
                    'chunks_processed': 0,
                    'total_tokens': 0,
                    'avg_coherence': 1.0,
                    'content_types': defaultdict(int),
                }
                for i in range(num_stems)
            }
        else:
            self.stem_performance = None
        
        # Routing statistics
        self.routing_stats = {
            'total_decisions': 0,
            'by_content_type': defaultdict(int),
            'by_stem': defaultdict(int),
        }
    
    def classify_content(self, text: str) -> ContentType:
        """
        Classify content type from text.
        
        Args:
            text: Text chunk to classify
        
        Returns:
            ContentType: Detected content type
        """
        if not text or len(text.strip()) == 0:
            return ContentType.GENERAL
        
        text_lower = text.lower()
        
        # Code detection (high priority)
        code_patterns = [
            r'def\s+\w+\s*\(',  # Python functions
            r'class\s+\w+',      # Class definitions
            r'function\s+\w+\s*\(',  # JavaScript functions
            r'import\s+\w+',     # Imports
            r'#include\s*<',     # C/C++ includes
            r'public\s+class',   # Java classes
            r'=>\s*{',           # Arrow functions
            r'\w+\s*=\s*function',  # Function assignments
        ]
        
        for pattern in code_patterns:
            if re.search(pattern, text):
                return ContentType.CODE
        
        # Dialogue detection (quotes, speech patterns)
        dialogue_indicators = [
            text.count('"') >= 4,  # Multiple quotes
            text.count("'") >= 4,  # Multiple single quotes
            '"' in text and '" said' in text_lower,
            'asked' in text_lower and '"' in text,
            'replied' in text_lower and '"' in text,
        ]
        
        if sum(dialogue_indicators) >= 2:
            return ContentType.DIALOGUE
        
        # Technical detection (scientific/mathematical language)
        technical_keywords = [
            'algorithm', 'function', 'variable', 'parameter', 'compute',
            'calculate', 'formula', 'equation', 'theorem', 'proof',
            'analysis', 'system', 'method', 'process', 'mechanism',
            'implementation', 'architecture', 'protocol', 'framework',
            'optimization', 'complexity', 'performance', 'efficiency',
        ]
        
        technical_score = sum(1 for kw in technical_keywords if kw in text_lower)
        
        # Narrative detection (story-telling language)
        narrative_keywords = [
            'once upon', 'suddenly', 'meanwhile', 'later', 'before',
            'after', 'then', 'finally', 'character', 'scene', 'chapter',
            'story', 'told', 'remembered', 'thought', 'felt', 'realized',
        ]
        
        narrative_score = sum(1 for kw in narrative_keywords if kw in text_lower)
        
        # Decision based on scores
        if technical_score >= 3:
            return ContentType.TECHNICAL
        elif narrative_score >= 3:
            return ContentType.NARRATIVE
        else:
            return ContentType.GENERAL
    
    def select_stem(
        self,
        text_chunk: Optional[str] = None,
        content_type: Optional[ContentType] = None,
        previous_stem: Optional[int] = None,
    ) -> Tuple[int, ContentType]:
        """
        Select optimal stem for processing this chunk.
        
        Args:
            text_chunk: Optional text to classify
            content_type: Pre-classified content type (overrides detection)
            previous_stem: Previously used stem (for continuity)
        
        Returns:
            (stem_id, detected_content_type)
        """
        # Classify content if not provided
        if content_type is None and text_chunk:
            content_type = self.classify_content(text_chunk)
        elif content_type is None:
            content_type = ContentType.GENERAL
        
        # Get appropriate stem group
        if self.enable_specialization and content_type in self.stem_groups:
            stem_group = self.stem_groups[content_type]
            
            # Round-robin within group
            counter = self.group_counters[content_type]
            stem_id = stem_group[counter % len(stem_group)]
            self.group_counters[content_type] += 1
        else:
            # Fallback to global round-robin for GENERAL content
            # Use all stems
            counter = self.group_counters[ContentType.GENERAL]
            stem_id = counter % self.num_stems
            self.group_counters[ContentType.GENERAL] += 1
        
        # Update statistics
        self.routing_stats['total_decisions'] += 1
        self.routing_stats['by_content_type'][content_type.value] += 1
        self.routing_stats['by_stem'][stem_id] += 1
        
        # Update performance tracking
        if self.stem_performance:
            self.stem_performance[stem_id]['chunks_processed'] += 1
            self.stem_performance[stem_id]['content_types'][content_type.value] += 1
        
        return stem_id, content_type
    
    def update_performance(
        self,
        stem_id: int,
        tokens_generated: int,
        coherence_score: float,
    ):
        """Update performance metrics for a stem."""
        if not self.stem_performance:
            return
        
        perf = self.stem_performance[stem_id]
        perf['total_tokens'] += tokens_generated
        
        # Exponential moving average for coherence
        alpha = 0.2
        perf['avg_coherence'] = (
            alpha * coherence_score + 
            (1 - alpha) * perf['avg_coherence']
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get routing statistics."""
        return {
            'routing_stats': dict(self.routing_stats),
            'stem_utilization': {
                i: self.stem_performance[i]['chunks_processed']
                for i in range(self.num_stems)
            } if self.stem_performance else {},
            'specialization_by_stem': {
                i: dict(self.stem_performance[i]['content_types'])
                for i in range(self.num_stems)
            } if self.stem_performance else {},
        }
    
    def get_best_stem_for_type(self, content_type: ContentType) -> int:
        """Get the best-performing stem for a content type."""
        if content_type not in self.stem_groups:
            return 0
        
        stem_group = self.stem_groups[content_type]
        
        if not self.stem_performance:
            return stem_group[0]
        
        # Find stem in group with best average coherence
        best_stem = max(
            stem_group,
            key=lambda s: self.stem_performance[s]['avg_coherence']
        )
        
        return best_stem
