import yaml
import sys
from collections import Counter

REQUIRED_ACTION_FIELDS = [
    "category",
    "inputs",
    "outputs",
    "workflow",
    "success_metrics",
    "estimated_complexity",
    "execution_mode"
]

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def validate_ontology(ontology_path, primitives_path=None):
    data = load_yaml(ontology_path)
    actions = data.get("action_mappings", {})

    errors = []
    warnings = []

    primitive_set = set()
    if primitives_path:
        p = load_yaml(primitives_path)
        primitive_set = set(p.get("primitives", {}).keys())

    names = list(actions.keys())
    dupes = [k for k,v in Counter(names).items() if v > 1]
    if dupes:
        errors.append(f"Duplicate actions: {dupes}")

    for action_name, cfg in actions.items():
        for field in REQUIRED_ACTION_FIELDS:
            if field not in cfg:
                errors.append(f"{action_name}: missing {field}")

        workflow = cfg.get("workflow", [])
        if not isinstance(workflow, list):
            errors.append(f"{action_name}: workflow must be list")
            continue

        if "rollback" in workflow and "checkpoint" not in workflow:
            errors.append(f"{action_name}: rollback requires checkpoint")

        if primitive_set:
            for item in workflow:
                if item not in primitive_set:
                    warnings.append(
                        f"{action_name}: unknown primitive '{item}'"
                    )

            for item in cfg.get("failure_path", []):
                if item not in primitive_set:
                    warnings.append(
                        f"{action_name}: unknown failure primitive '{item}'"
                    )

    print(f"Actions: {len(actions)}")
    print(f"Errors : {len(errors)}")
    print(f"Warnings: {len(warnings)}")

    if warnings:
        print("\nWARNINGS")
        for w in warnings[:100]:
            print("-", w)

    if errors:
        print("\nERRORS")
        for e in errors:
            print("-", e)
        sys.exit(1)

    print("\nValidation passed")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ontology_validator_v2.py ontology.yaml [workflow_primitives.yaml]")
        sys.exit(1)

    ontology = sys.argv[1]
    primitives = sys.argv[2] if len(sys.argv) > 2 else None
    validate_ontology(ontology, primitives)
