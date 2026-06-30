"""Intermediate Representation (IR) module for workflow graph models.

Provides data models, schema validation, and visitor patterns for the
workflow intermediate representation used throughout the factory.
"""

from .models import (
    Workflow, Node, Edge, Parameter, Condition, Position,
    RetryConfig, TimeoutConfig, LoopConfig, CompensationConfig,
    ApprovalConfig, ParallelConfig, WorkflowMetadata,
    NodeType, EdgeType, LoopType, RetryStrategy,
    CompensationStrategy, ParallelType, DatasetType, Difficulty, Domain,
)

from .schema import IR_WORKFLOW_SCHEMA, validate_ir_schema
from .visitor import IRVisitor, IRWalker, IRTransformer

__all__ = [
    'Workflow', 'Node', 'Edge', 'Parameter', 'Condition', 'Position',
    'RetryConfig', 'TimeoutConfig', 'LoopConfig', 'CompensationConfig',
    'ApprovalConfig', 'ParallelConfig', 'WorkflowMetadata',
    'NodeType', 'EdgeType', 'LoopType', 'RetryStrategy',
    'CompensationStrategy', 'ParallelType', 'DatasetType', 'Difficulty', 'Domain',
    'IR_WORKFLOW_SCHEMA', 'validate_ir_schema',
    'IRVisitor', 'IRWalker', 'IRTransformer',
]
