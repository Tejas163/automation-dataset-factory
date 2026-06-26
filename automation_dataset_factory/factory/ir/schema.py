from typing import Any, Dict, List, Tuple

IR_WORKFLOW_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "Automation Workflow IR",
    "type": "object",
    "required": ["id", "metadata", "nodes", "edges"],
    "properties": {
        "id": {"type": "string"},
        "metadata": {
            "type": "object",
            "required": ["name", "version", "backend"],
            "properties": {
                "name": {"type": "string"},
                "version": {"type": "string"},
                "backend": {"type": "string"},
                "domain": {"type": "string"},
                "difficulty": {"type": "string", "enum": ["BEGINNER", "INTERMEDIATE", "ADVANCED", "EXPERT"]},
                "dataset_type": {"type": "string"},
                "complexity_score": {"type": "number"},
                "token_count": {"type": "integer"},
            },
        },
        "nodes": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "required": ["id", "name", "node_type"],
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "node_type": {"type": "string"},
                    "description": {"type": "string"},
                    "parameters": {"type": "object"},
                    "retry": {"type": "object"},
                    "timeout": {"type": "object"},
                    "loop": {"type": "object"},
                    "parallel": {"type": "object"},
                    "approval": {"type": "object"},
                    "subflow_id": {"type": "string"},
                },
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "source_id", "target_id", "edge_type"],
                "properties": {
                    "id": {"type": "string"},
                    "source_id": {"type": "string"},
                    "target_id": {"type": "string"},
                    "edge_type": {"type": "string"},
                    "label": {"type": "string"},
                    "condition": {"type": "object"},
                },
            },
        },
        "inputs": {"type": "object"},
        "outputs": {"type": "object"},
        "subflows": {"type": "object"},
    },
}


def validate_ir_schema(workflow_dict: dict) -> Tuple[bool, List[str]]:
    errors = []
    try:
        from jsonschema import validate, ValidationError
        try:
            validate(instance=workflow_dict, schema=IR_WORKFLOW_SCHEMA)
            return True, []
        except ValidationError as e:
            return False, [str(e)]
    except ImportError:
        if 'id' not in workflow_dict:
            errors.append("Missing required field: id")
        if 'metadata' not in workflow_dict:
            errors.append("Missing required field: metadata")
        else:
            for required in ['name', 'version', 'backend']:
                if required not in workflow_dict['metadata']:
                    errors.append(f"Missing required field: metadata.{required}")
        if 'nodes' not in workflow_dict or not workflow_dict['nodes']:
            errors.append("Must have at least one node")
        if 'edges' not in workflow_dict:
            errors.append("Missing required field: edges")
        return len(errors) == 0, errors
