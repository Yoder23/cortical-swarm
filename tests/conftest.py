"""pytest configuration for cortical_swarm_release tests."""
import sys
import os

# Add the release root so 'cortical_swarm' and 'moa_ir' are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
