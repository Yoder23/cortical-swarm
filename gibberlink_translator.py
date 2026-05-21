"""
Gibberlink Translator - Natural Language ↔ Structured IR

This is the critical translation layer that enables CORTANA to communicate
efficiently with humans while maintaining the benefits of structured reasoning.

Gibberlink Philosophy:
- Machines don't need verbose English
- Structured IR is more precise, faster to process, less ambiguous
- But humans need natural language
- Solution: Bidirectional translation with zero information loss

Components:
1. English -> Gibberlink (Structured IR extraction)
2. Gibberlink -> English (Natural language generation)
3. Context-aware translation (domain-specific patterns)
"""

import re
import logging
from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass
from enum import Enum

from moa_ir import (
    Claim, Evidence, Action, ActionMeta, Modality, EvidenceSource,
    create_claim, create_evidence
)

logger = logging.getLogger(__name__)


# Helper function for backward compatibility
def _create_evidence_for_claim_id(claim_id: str, source: EvidenceSource, 
                                   locator: str, content: str, confidence: float) -> Evidence:
    """Helper to create evidence when we only have claim_id (not full Claim object)"""
    return Evidence(
        claim_id=claim_id,
        source=source,
        locator=locator,
        content=content,
        confidence=confidence
    )



# ============================================================================
# Translation Patterns
# ============================================================================

@dataclass
class TranslationPattern:
    """Pattern for extracting structured data from text"""
    name: str
    regex: str
    confidence: float
    modality: Modality
    extractor: callable


class PatternType(Enum):
    """Types of linguistic patterns we recognize"""
    ASSERTION = "assertion"  # "X is Y"
    ACTION = "action"  # "I did X"
    OUTCOME = "outcome"  # "X resulted in Y"
    ERROR = "error"  # "Error: X"
    HYPOTHESIS = "hypothesis"  # "X might be Y"
    NEGATION = "negation"  # "X is not Y"
    CAUSAL = "causal"  # "X caused Y"
    CONDITIONAL = "conditional"  # "If X then Y"


# ============================================================================
# Gibberlink Translator
# ============================================================================

class GibberlinkTranslator:
    """
    Translates between human natural language and CORTANA's structured IR.
    
    This is the key to making CORTANA genuinely useful - it can think
    in efficient structured formats but communicate in natural language.
    
    Design Philosophy:
    - Lossless translation (no information loss)
    - Context-aware (different domains have different patterns)
    - Confidence-scored (acknowledge uncertainty)
    - Bidirectional (English -> IR and IR -> English)
    """
    
    def __init__(self, domain: Optional[str] = None):
        """
        Initialize Gibberlink translator.
        
        Args:
            domain: Optional domain for specialized patterns (python, chess, etc.)
        """
        self.domain = domain
        self.patterns = self._build_patterns()
        logger.info(f"[OK] Gibberlink Translator initialized (domain: {domain or 'general'})")
        logger.info(f"   Loaded {len(self.patterns)} translation patterns")
    
    # ========================================================================
    # English -> Gibberlink (Claim Extraction)
    # ========================================================================
    
    def extract_claims(self, text: str, context: Optional[Dict] = None) -> List[Claim]:
        """
        Extract structured claims from natural language text.
        
        This is the core of English -> Gibberlink translation.
        
        Examples:
        - "The API was deployed" -> Claim(API, deployed, production, FACT, 0.9)
        - "NumPy might be required" -> Claim(NumPy, required, True, HYPOTHESIS, 0.6)
        - "Knights move in L-shape" -> Claim(knight, move_pattern, L-shape, FACT, 0.95)
        
        Args:
            text: Natural language input
            context: Optional context (task description, domain, etc.)
            
        Returns:
            List of extracted claims
        """
        logger.info(f"[IN] Extracting claims from text: '{text[:50]}...'")
        
        claims = []
        text_lower = text.lower()
        
        # Pattern matching for common structures
        for pattern in self.patterns:
            matches = re.finditer(pattern.regex, text, re.IGNORECASE)
            for match in matches:
                try:
                    claim = pattern.extractor(match, pattern.modality, pattern.confidence)
                    if claim:
                        claims.append(claim)
                        logger.info(f"   [v] Extracted: {claim.subject} {claim.predicate} {claim.object} [{claim.modality.value}]")
                except Exception as e:
                    logger.warning(f"   [WARN] Pattern '{pattern.name}' extraction failed: {e}")
        
        # Context-based extraction
        if context:
            context_claims = self._extract_from_context(text, context)
            claims.extend(context_claims)
        
        # Domain-specific extraction
        if self.domain:
            domain_claims = self._extract_domain_specific(text)
            claims.extend(domain_claims)
        
        # Deduplicate
        claims = self._deduplicate_claims(claims)
        
        logger.info(f"   -> Extracted {len(claims)} unique claims")
        return claims
    
    def extract_evidence(self, text: str, claim_id: Optional[str] = None) -> List[Evidence]:
        """
        Extract evidence from text.
        
        Evidence patterns:
        - "Error: X" -> Evidence(source=EXECUTION_TRACE)
        - "According to docs" -> Evidence(source=DOCUMENTATION)
        - "User reported" -> Evidence(source=HUMAN_REPORT)
        - "Test showed" -> Evidence(source=TEST_RESULT)
        
        Args:
            text: Text containing evidence
            claim_id: Optional claim this evidence supports
            
        Returns:
            List of evidence objects
        """
        logger.info(f"[IN] Extracting evidence from text: '{text[:50]}...'")
        
        evidence_list = []
        text_lower = text.lower()
        
        # Error patterns
        if 'error' in text_lower or 'exception' in text_lower or 'failed' in text_lower:
            # Extract error message
            error_match = re.search(r'(?:error|exception|failed)[:\s]+(.*?)(?:\.|$)', text, re.IGNORECASE)
            if error_match:
                error_msg = error_match.group(1).strip()
                evidence = _create_evidence_for_claim_id(
                    claim_id=claim_id or "unknown",
                    source=EvidenceSource.EXECUTION_TRACE,
                    locator="error_message",
                    content=error_msg,
                    confidence=0.95  # Errors are concrete evidence
                )
                evidence_list.append(evidence)
                logger.info(f"   [v] Found error evidence: {error_msg[:50]}")
        
        # Success patterns
        if 'success' in text_lower or 'successfully' in text_lower or 'completed' in text_lower:
            success_match = re.search(r'(?:success(?:fully)?|completed)[:\s]+(.*?)(?:\.|$)', text, re.IGNORECASE)
            if success_match:
                success_msg = success_match.group(1).strip()
                evidence = _create_evidence_for_claim_id(
                    claim_id=claim_id or "unknown",
                    source=EvidenceSource.EXECUTION_TRACE,
                    locator="success_message",
                    content=success_msg,
                    confidence=0.9
                )
                evidence_list.append(evidence)
                logger.info(f"   [v] Found success evidence: {success_msg[:50]}")
        
        # Documentation references
        doc_patterns = [
            r'according to (?:the )?(?:docs?|documentation)',
            r'the (?:docs?|documentation) (?:says?|states?)',
            r'documented in',
            r'see (?:docs?|documentation)'
        ]
        for pattern in doc_patterns:
            if re.search(pattern, text_lower):
                evidence = _create_evidence_for_claim_id(
                    claim_id=claim_id or "unknown",
                    source=EvidenceSource.CROSS_REFERENCE,
                    locator="documentation_reference",
                    content=text[:200],  # Keep context
                    confidence=0.85
                )
                evidence_list.append(evidence)
                logger.info(f"   [v] Found documentation evidence")
                break
        
        # Test results
        test_patterns = [
            r'test (?:showed|demonstrated|proved|confirmed)',
            r'testing (?:revealed|found)',
            r'verified by test'
        ]
        for pattern in test_patterns:
            if re.search(pattern, text_lower):
                evidence = _create_evidence_for_claim_id(
                    claim_id=claim_id or "unknown",
                    source=EvidenceSource.VERIFICATION_TOOL,
                    locator="test_evidence",
                    content=text[:200],
                    confidence=0.9
                )
                evidence_list.append(evidence)
                logger.info(f"   [v] Found test evidence")
                break
        
        # Human reports
        human_patterns = [
            r'(?:user|human|person) (?:reported|said|mentioned|stated)',
            r'according to (?:user|human)',
            r'feedback (?:from|indicates)'
        ]
        for pattern in human_patterns:
            if re.search(pattern, text_lower):
                evidence = _create_evidence_for_claim_id(
                    claim_id=claim_id or "unknown",
                    source=EvidenceSource.HUMAN_LABEL,
                    locator="human_feedback",
                    content=text[:200],
                    confidence=0.75  # Human reports less certain
                )
                evidence_list.append(evidence)
                logger.info(f"   [v] Found human report evidence")
                break
        
        logger.info(f"   -> Extracted {len(evidence_list)} evidence items")
        return evidence_list
    
    def extract_causal_relationships(self, text: str) -> List[Tuple[Claim, Claim]]:
        """
        Extract causal relationships (cause -> effect).
        
        Patterns:
        - "X caused Y"
        - "Because of X, Y happened"
        - "X led to Y"
        - "X resulted in Y"
        
        Returns:
            List of (cause_claim, effect_claim) tuples
        """
        logger.info(f"[IN] Extracting causal relationships from: '{text[:50]}...'")
        
        relationships = []
        
        # Pattern: "X caused Y"
        caused_match = re.search(r'(.+?)\s+caused\s+(.+)', text, re.IGNORECASE)
        if caused_match:
            cause_text = caused_match.group(1).strip()
            effect_text = caused_match.group(2).strip()
            
            cause_claim = create_claim(
                subject=cause_text,
                predicate="caused",
                object=effect_text,
                modality=Modality.FACT,
                confidence=0.8
            )
            effect_claim = create_claim(
                subject=effect_text,
                predicate="was_caused_by",
                object=cause_text,
                modality=Modality.FACT,
                confidence=0.8
            )
            relationships.append((cause_claim, effect_claim))
            logger.info(f"   [v] Causal: {cause_text} -> {effect_text}")
        
        # Pattern: "X resulted in Y"
        resulted_match = re.search(r'(.+?)\s+resulted in\s+(.+)', text, re.IGNORECASE)
        if resulted_match:
            cause_text = resulted_match.group(1).strip()
            effect_text = resulted_match.group(2).strip()
            
            cause_claim = create_claim(
                subject=cause_text,
                predicate="resulted_in",
                object=effect_text,
                modality=Modality.FACT,
                confidence=0.85
            )
            relationships.append((cause_claim, None))
            logger.info(f"   [v] Result: {cause_text} -> {effect_text}")
        
        # Pattern: "Because of X, Y"
        because_match = re.search(r'because (?:of )?(.+?),\s*(.+)', text, re.IGNORECASE)
        if because_match:
            cause_text = because_match.group(1).strip()
            effect_text = because_match.group(2).strip()
            
            cause_claim = create_claim(
                subject=cause_text,
                predicate="because_of",
                object=effect_text,
                modality=Modality.FACT,
                confidence=0.8
            )
            relationships.append((cause_claim, None))
            logger.info(f"   [v] Because: {cause_text} -> {effect_text}")
        
        # Pattern: "X leads/led to Y"
        led_match = re.search(r'(.+?)\s+leads?\s+to\s+(.+?)(?:\.|$)', text, re.IGNORECASE)
        if led_match:
            cause_text = led_match.group(1).strip()
            effect_text = led_match.group(2).strip()
            cause_claim = create_claim(subject=cause_text, predicate="leads_to",
                                       object=effect_text, modality=Modality.FACT, confidence=0.8)
            effect_claim = create_claim(subject=effect_text, predicate="caused_by",
                                        object=cause_text, modality=Modality.FACT, confidence=0.8)
            relationships.append((cause_claim, effect_claim))
            logger.info(f"   [v] LeadsTo: {cause_text} -> {effect_text}")

        # Pattern: "X causes Y"
        causes_match = re.search(r'(.+?)\s+causes?\s+(.+?)(?:\.|$)', text, re.IGNORECASE)
        if causes_match and not caused_match:
            cause_text = causes_match.group(1).strip()
            effect_text = causes_match.group(2).strip()
            cause_claim = create_claim(subject=cause_text, predicate="causes",
                                       object=effect_text, modality=Modality.FACT, confidence=0.85)
            effect_claim = create_claim(subject=effect_text, predicate="caused_by",
                                        object=cause_text, modality=Modality.FACT, confidence=0.85)
            relationships.append((cause_claim, effect_claim))
            logger.info(f"   [v] Causes: {cause_text} -> {effect_text}")

        # Pattern: "If X then Y"
        if_match = re.search(r'[Ii]f\s+(.+?),?\s+then\s+(.+?)(?:\.|$)', text, re.IGNORECASE)
        if if_match:
            cause_text = if_match.group(1).strip()
            effect_text = if_match.group(2).strip()
            cause_claim = create_claim(subject=cause_text, predicate="implies",
                                       object=effect_text, modality=Modality.HYPOTHESIS, confidence=0.7)
            relationships.append((cause_claim, None))
            logger.info(f"   [v] IfThen: {cause_text} -> {effect_text}")

        # Pattern: "X prevents/reduces Y by Z"
        prevents_match = re.search(r'(.+?)\s+(?:prevents?|reduces?)\s+(.+?)(?:\s+by\s+(.+?))?(?:\.|$)', text, re.IGNORECASE)
        if prevents_match:
            cause_text = prevents_match.group(1).strip()
            effect_text = prevents_match.group(2).strip()
            cause_claim = create_claim(subject=cause_text, predicate="prevents",
                                       object=effect_text, modality=Modality.FACT, confidence=0.8)
            relationships.append((cause_claim, None))
            logger.info(f"   [v] Prevents: {cause_text} -> {effect_text}")
        
        logger.info(f"   -> Found {len(relationships)} causal relationships")
        return relationships
    
    # ========================================================================
    # Gibberlink -> English (Natural Language Generation)
    # ========================================================================
    
    def generate_from_claim(self, claim: Claim, include_confidence: bool = True) -> str:
        """
        Generate natural language from a structured claim.
        
        This is the core of Gibberlink -> English translation.
        
        Examples:
        - Claim(API, deployed, production, FACT, 0.9) -> "The API was deployed to production (90% confidence)"
        - Claim(NumPy, required, True, HYPOTHESIS, 0.6) -> "NumPy might be required (60% confidence)"
        
        Args:
            claim: Structured claim
            include_confidence: Whether to include confidence score
            
        Returns:
            Natural language string
        """
        # Base sentence construction
        subject = claim.subject
        predicate = claim.predicate
        obj = claim.object
        
        # Modality affects language
        if claim.modality == Modality.FACT:
            sentence = f"{subject} {predicate} {obj}"
        elif claim.modality == Modality.HYPOTHESIS:
            sentence = f"{subject} might {predicate} {obj}"
        elif claim.modality == Modality.SIMULATION:
            sentence = f"In simulation: {subject} {predicate} {obj}"
        elif claim.modality == Modality.FICTION:
            sentence = f"Hypothetically: {subject} {predicate} {obj}"
        else:
            sentence = f"{subject} {predicate} {obj}"
        
        # Add confidence if requested
        if include_confidence and claim.confidence is not None:
            confidence_pct = int(claim.confidence * 100)
            sentence += f" ({confidence_pct}% confidence)"
        
        return sentence
    
    def generate_from_evidence(self, evidence: Evidence) -> str:
        """
        Generate natural language description of evidence.
        
        Args:
            evidence: Evidence object
            
        Returns:
            Human-readable evidence description
        """
        source_map = {
            EvidenceSource.EXECUTION_TRACE: "execution trace",
            EvidenceSource.VERIFICATION_TOOL: "verification tool",
            EvidenceSource.CROSS_REFERENCE: "cross-reference",
            EvidenceSource.HUMAN_LABEL: "human label",
            EvidenceSource.API_RESPONSE: "API response",
        }
        
        source_name = source_map.get(evidence.source, "unknown source")
        confidence_pct = int(evidence.confidence * 100)
        
        return f"Evidence from {source_name}: {evidence.content} ({confidence_pct}% confidence)"
    
    def generate_summary(self, claims: List[Claim], max_claims: int = 5) -> str:
        """
        Generate a natural language summary of multiple claims.
        
        Args:
            claims: List of claims to summarize
            max_claims: Maximum claims to include in summary
            
        Returns:
            Human-readable summary
        """
        if not claims:
            return "No information available."
        
        # Group by modality
        facts = [c for c in claims if c.modality == Modality.FACT]
        hypotheses = [c for c in claims if c.modality == Modality.HYPOTHESIS]
        simulations = [c for c in claims if c.modality == Modality.SIMULATION]
        
        summary_parts = []
        
        if facts:
            summary_parts.append(f"Known facts ({len(facts)}):")
            for claim in facts[:max_claims]:
                summary_parts.append(f"  * {self.generate_from_claim(claim, include_confidence=False)}")
        
        if hypotheses:
            summary_parts.append(f"\nHypotheses ({len(hypotheses)}):")
            for claim in hypotheses[:max_claims]:
                summary_parts.append(f"  * {self.generate_from_claim(claim, include_confidence=True)}")
        
        if simulations:
            summary_parts.append(f"\nSimulations ({len(simulations)}):")
            for claim in simulations[:max_claims]:
                summary_parts.append(f"  * {self.generate_from_claim(claim, include_confidence=False)}")
        
        return "\n".join(summary_parts)
    
    # ========================================================================
    # Pattern Building
    # ========================================================================
    
    def _build_patterns(self) -> List[TranslationPattern]:
        """Build regex patterns for claim extraction."""
        patterns = []
        
        # Pattern: "X is Y"
        patterns.append(TranslationPattern(
            name="is_pattern",
            regex=r'(\w+(?:\s+\w+)?)\s+is\s+(\w+(?:\s+\w+)?)',
            confidence=0.85,
            modality=Modality.FACT,
            extractor=lambda m, mod, conf: create_claim(m.group(1), "is", m.group(2), mod, conf)
        ))
        
        # Pattern: "X was Y"
        patterns.append(TranslationPattern(
            name="was_pattern",
            regex=r'(\w+(?:\s+\w+)?)\s+was\s+(\w+(?:\s+\w+)?)',
            confidence=0.85,
            modality=Modality.FACT,
            extractor=lambda m, mod, conf: create_claim(m.group(1), "was", m.group(2), mod, conf)
        ))
        
        # Pattern: "X has Y"
        patterns.append(TranslationPattern(
            name="has_pattern",
            regex=r'(\w+(?:\s+\w+)?)\s+has\s+(\w+(?:\s+\w+)?)',
            confidence=0.8,
            modality=Modality.FACT,
            extractor=lambda m, mod, conf: create_claim(m.group(1), "has", m.group(2), mod, conf)
        ))
        
        # Pattern: "X requires Y"
        patterns.append(TranslationPattern(
            name="requires_pattern",
            regex=r'(\w+(?:\s+\w+)?)\s+requires?\s+(\w+(?:\s+\w+)?)',
            confidence=0.9,
            modality=Modality.FACT,
            extractor=lambda m, mod, conf: create_claim(m.group(1), "requires", m.group(2), mod, conf)
        ))
        
        # Pattern: "X might be Y" (hypothesis)
        patterns.append(TranslationPattern(
            name="might_pattern",
            regex=r'(\w+(?:\s+\w+)?)\s+might\s+(?:be\s+)?(\w+(?:\s+\w+)?)',
            confidence=0.6,
            modality=Modality.HYPOTHESIS,
            extractor=lambda m, mod, conf: create_claim(m.group(1), "might_be", m.group(2), mod, conf)
        ))
        
        # Pattern: "X could be Y" (hypothesis)
        patterns.append(TranslationPattern(
            name="could_pattern",
            regex=r'(\w+(?:\s+\w+)?)\s+could\s+(?:be\s+)?(\w+(?:\s+\w+)?)',
            confidence=0.6,
            modality=Modality.HYPOTHESIS,
            extractor=lambda m, mod, conf: create_claim(m.group(1), "could_be", m.group(2), mod, conf)
        ))
        
        # Pattern: "X provides/stores/enables/offers/handles/manages Y"
        # Support compound subjects like "Docker containers", "JWT tokens", "API Gateway"
        # Support both singular and plural verb forms
        action_verbs = ['provide', 'store', 'enable', 'offer', 'handle', 'manage', 'use', 
                       'execute', 'render', 'build', 'distribute', 'route', 'filter', 
                       'prevent', 'encrypt', 'run', 'monitor', 'visualize', 
                       'configure', 'orchestrate', 'isolate', 'authenticate', 'automate',
                       'deliver', 'simplify', 'restrict', 'compromise', 'cache', 'provision',
                       'bottleneck', 'pause', 'impact', 'affect',
                       'learn', 'process', 'train', 'improve', 'cause', 'produce',
                       'generate', 'detect', 'predict', 'classify', 'optimize', 'transform',
                       'extract', 'encode', 'decode', 'compute', 'depend', 'reduce',
                       'increase', 'decrease', 'contain', 'support', 'implement', 'create']
        
        # Verbs ending in x/s/sh/ch need "es" for plural (index->indexes, cache->caches)
        es_verbs = ['index', 'cache']
        
        # Create patterns for both singular and plural forms
        for verb in action_verbs:
            # Statement pattern: "X <verb>s Y"
            patterns.append(TranslationPattern(
                name=f"{verb}_pattern",
                regex=r'(\w+(?:\s+\w+){0,3})\s+' + verb + r's?\s+(.+?)(?:\.|$)',  # s? for optional plural
                confidence=0.85,
                modality=Modality.FACT,
                extractor=(lambda m, mod, conf, v=verb: create_claim(m.group(1).strip(), v, m.group(2).strip(), mod, conf))
            ))
            
            # Question pattern: "What does X <verb>?"
            patterns.append(TranslationPattern(
                name=f"{verb}_question_pattern",
                regex=r'[Ww]hat\s+(?:does|do)\s+(\w+(?:\s+\w+)?)\s+' + verb + r'\??',
                confidence=0.9,
                modality=Modality.FACT,
                extractor=(lambda m, mod, conf, v=verb: create_claim(m.group(1).strip(), v, "UNKNOWN", mod, conf))
            ))
        
        # Add patterns for verbs with "es" plural (index->indexes, cache->caches)
        for verb in es_verbs:
            # Statement pattern with "es" plural
            patterns.append(TranslationPattern(
                name=f"{verb}_es_pattern",
                regex=r'(\w+(?:\s+\w+){0,3})\s+' + verb + r'(?:es)?\s+(.+?)(?:\.|$)',  # (es)? for optional plural
                confidence=0.85,
                modality=Modality.FACT,
                extractor=(lambda m, mod, conf, v=verb: create_claim(m.group(1).strip(), v, m.group(2).strip(), mod, conf))
            ))
            
            # Question pattern for es verbs
            patterns.append(TranslationPattern(
                name=f"{verb}_es_question_pattern",
                regex=r'[Ww]hat\s+(?:does|do)\s+(\w+(?:\s+\w+)?)\s+' + verb + r'\??',
                confidence=0.9,
                modality=Modality.FACT,
                extractor=(lambda m, mod, conf, v=verb: create_claim(m.group(1).strip(), v, "UNKNOWN", mod, conf))
            ))
        
        # Passive voice pattern: "X is/are <verb>ed"
        # Handles: "Disk I/O operations are bottlenecked", "requests are cached"
        # Use .+? to capture subjects with special chars like "I/O", "SSL/TLS"
        passive_verbs = ['bottleneck', 'cache', 'store', 'process', 'handle', 'filter', 'route', 'monitor']
        for verb in passive_verbs:
            patterns.append(TranslationPattern(
                name=f"{verb}_passive_pattern",
                regex=r'(.+?)\s+(?:is|are|was|were)\s+' + verb + r'ed(?:\s+by\s+(.+?))?(?:\.|$)',
                confidence=0.85,
                modality=Modality.FACT,
                extractor=(lambda m, mod, conf, v=verb: create_claim(m.group(1).strip(), f"{v}ed_by" if m.group(2) else f"is_{v}ed", m.group(2).strip() if m.group(2) else "True", mod, conf))
            ))
        
        return patterns
    
    def _extract_from_context(self, text: str, context: Dict) -> List[Claim]:
        """Extract claims using context information."""
        claims = []
        
        success_flag = context.get('success')
        if success_flag is None:
            outcome = str(context.get('outcome', '')).strip().lower()
            if outcome in {"success", "succeeded", "ok", "passed"}:
                success_flag = True
            elif outcome in {"failure", "failed", "error"}:
                success_flag = False

        # If this is a success, extract what succeeded
        if success_flag is True:
            task = context.get('task_description', 'task')
            if task == 'task':
                task = context.get('description', 'task')
            if task == 'task':
                task = text.splitlines()[0][:120] if text else 'task'
            claim = create_claim(
                subject=task,
                predicate="completed_successfully",
                object="True",
                modality=Modality.FACT,
                confidence=0.95
            )
            claims.append(claim)
            logger.info(f"   [v] Context claim: {task} completed successfully")
        
        # If this is a failure, extract what failed
        elif success_flag is False:
            task = context.get('task_description', 'task')
            if task == 'task':
                task = context.get('description', 'task')
            if task == 'task':
                task = text.splitlines()[0][:120] if text else 'task'
            error = context.get('error_message') or context.get('error') or 'unknown error'
            claim = create_claim(
                subject=task,
                predicate="failed_with_error",
                object=error,
                modality=Modality.FACT,
                confidence=0.95
            )
            claims.append(claim)
            logger.info(f"   [v] Context claim: {task} failed with {error}")
        
        return claims
    
    def _extract_domain_specific(self, text: str) -> List[Claim]:
        """Extract domain-specific claims."""
        claims = []
        
        if self.domain == "python":
            # Python-specific patterns
            import_match = re.search(r'import\s+(\w+)', text)
            if import_match:
                module = import_match.group(1)
                claim = create_claim(
                    subject=module,
                    predicate="is_python_module",
                    object="True",
                    modality=Modality.FACT,
                    confidence=0.95
                )
                claims.append(claim)
                logger.info(f"   [v] Python claim: {module} is module")
        
        elif self.domain == "chess":
            # Chess-specific patterns
            move_match = re.search(r'(\w+)\s+moves?\s+(?:to|from)\s+(\w+)', text, re.IGNORECASE)
            if move_match:
                piece = move_match.group(1)
                square = move_match.group(2)
                claim = create_claim(
                    subject=piece,
                    predicate="moves_to",
                    object=square,
                    modality=Modality.FACT,
                    confidence=0.9
                )
                claims.append(claim)
                logger.info(f"   [v] Chess claim: {piece} moves to {square}")
        
        return claims
    
    def _deduplicate_claims(self, claims: List[Claim]) -> List[Claim]:
        """Remove duplicate claims, keeping highest confidence."""
        seen: Dict[Tuple[str, str, str], Claim] = {}
        
        for claim in claims:
            key = (claim.subject.lower(), claim.predicate.lower(), str(claim.object).lower())
            
            if key not in seen or claim.confidence > seen[key].confidence:
                seen[key] = claim
        
        return list(seen.values())


# ============================================================================
# Utility Functions
# ============================================================================

def translate_to_gibberlink(text: str, domain: Optional[str] = None) -> Tuple[List[Claim], List[Evidence]]:
    """
    High-level function: English -> Gibberlink
    
    Args:
        text: Natural language input
        domain: Optional domain for specialized translation
        
    Returns:
        (claims, evidence) tuple
    """
    translator = GibberlinkTranslator(domain=domain)
    claims = translator.extract_claims(text)
    evidence = translator.extract_evidence(text)
    return claims, evidence


def translate_from_gibberlink(claims: List[Claim], evidence: List[Evidence]) -> str:
    """
    High-level function: Gibberlink -> English
    
    Args:
        claims: Structured claims
        evidence: Evidence items
        
    Returns:
        Natural language summary
    """
    translator = GibberlinkTranslator()
    
    # Generate summary
    summary_parts = [translator.generate_summary(claims)]
    
    if evidence:
        summary_parts.append("\nSupporting evidence:")
        for ev in evidence[:5]:  # Limit to 5
            summary_parts.append(f"  * {translator.generate_from_evidence(ev)}")
    
    return "\n".join(summary_parts)


# ============================================================================
# Demo
# ============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("\n" + "="*80)
    print("GIBBERLINK TRANSLATOR DEMO")
    print("="*80 + "\n")
    
    translator = GibberlinkTranslator(domain="python")
    
    # Demo 1: Extract claims
    print("Demo 1: English -> Gibberlink (Claim Extraction)")
    print("-"*80)
    text1 = "The API was deployed successfully. NumPy requires installation. The system might need more memory."
    claims = translator.extract_claims(text1)
    print(f"\nInput: {text1}")
    print(f"\nExtracted {len(claims)} claims:")
    for claim in claims:
        print(f"  * {translator.generate_from_claim(claim)}")
    
    # Demo 2: Extract evidence
    print("\n" + "-"*80)
    print("Demo 2: Evidence Extraction")
    print("-"*80)
    text2 = "Error: ModuleNotFoundError - No module named 'numpy'. According to the docs, numpy must be installed first."
    evidence = translator.extract_evidence(text2)
    print(f"\nInput: {text2}")
    print(f"\nExtracted {len(evidence)} evidence items:")
    for ev in evidence:
        print(f"  * {translator.generate_from_evidence(ev)}")
    
    # Demo 3: Causal relationships
    print("\n" + "-"*80)
    print("Demo 3: Causal Relationship Extraction")
    print("-"*80)
    text3 = "The missing dependency caused the import error. This resulted in the test failure."
    relationships = translator.extract_causal_relationships(text3)
    print(f"\nInput: {text3}")
    print(f"\nExtracted {len(relationships)} causal relationships:")
    for cause, effect in relationships:
        print(f"  * {translator.generate_from_claim(cause)}")
    
    # Demo 4: Gibberlink -> English
    print("\n" + "-"*80)
    print("Demo 4: Gibberlink -> English (Generation)")
    print("-"*80)
    print("\nGenerating English from structured claims:")
    summary = translator.generate_summary(claims)
    print(summary)
    
    print("\n" + "="*80)
    print("[v] GIBBERLINK TRANSLATOR OPERATIONAL")
    print("="*80 + "\n")
