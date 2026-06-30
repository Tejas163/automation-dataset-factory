"""Semantic analysis module for workflow graphs.

Provides data structures for representing workflows at a semantic level,
including role-annotated nodes, typed edges, pattern detection, and
complexity analysis of automation workflows.
"""

from .graph import SemanticGraph, SemanticNode, SemanticEdge, GraphPattern, SemanticRole
