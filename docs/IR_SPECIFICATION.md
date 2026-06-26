# IR Specification (Intermediate Representation)

## Overview

The IR is a canonical DAG-based representation for automation workflows. Every backend
converts from this IR rather than generating directly.

## Core Types

### Node Types
TASK, CONDITION, PARALLEL, LOOP, SUBFLOW, HUMAN_APPROVAL, COMPENSATION, TIMEOUT,
EVENT_WAIT, WEBHOOK, API, SCRIPT, LLM_CALL, RPA, DATABASE, FILESYSTEM, NOTIFICATION,
SIGNAL, SWITCH, MERGE, START, END, CRON_TRIGGER, MESSAGE_QUEUE, STATE_MACHINE,
TRY, CATCH, THROW, RETRY, TRANSFORM, VALIDATE, CUSTOM

### Edge Types
SEQUENCE, CONDITIONAL_TRUE, CONDITIONAL_FALSE, PARALLEL_FANOUT, PARALLEL_JOIN,
DEFAULT, ERROR, COMPENSATION, TIMEOUT, SIGNAL, EVENT, RETURN, BREAK, CONTINUE

### Loop Types
FOR_EACH, WHILE, UNTIL, REPEAT, FOR_RANGE, FOR_PAGINATION

### Retry Strategies
LINEAR, EXPONENTIAL_BACKOFF, FIXED_INTERVAL, JITTER

## Workflow Schema

```json
{
  "id": "uuid",
  "metadata": { "name": "", "version": "", "backend": "", "domain": "", "difficulty": "", "dataset_type": "" },
  "nodes": { "node_id": { "id": "", "name": "", "node_type": "", "parameters": {}, "retry": {}, "timeout": {}, "loop": {}, "parallel": {}, "approval": {}, "subflow_id": "" }},
  "edges": [{ "id": "", "source_id": "", "target_id": "", "edge_type": "" }],
  "inputs": {},
  "outputs": {},
  "subflows": {}
}
```

## Dataset Types

PLANNING, EXECUTION, REPAIR, DEBUGGING, TRANSFORMATION, OPTIMIZATION, VALIDATION,
CODE_GENERATION, WORKFLOW_GENERATION, GRAPH_PREDICTION, IR_PREDICTION,
INTENT_CLASSIFICATION, TOOL_SELECTION, ERROR_RECOVERY, TRACE_PREDICTION,
FAILURE_ANALYSIS, ROOT_CAUSE_ANALYSIS, STATE_PREDICTION, ACTION_PREDICTION,
CONSTRAINT_SOLVING, MULTI_AGENT_PLANNING
