import yaml
import sys

REQUIRED_FIELDS = [
    "category",
    "inputs",
    "outputs",
    "workflow",
    "success_metrics",
    "estimated_complexity",
    "execution_mode"
]

def validate(path):
    with open(path, "r") as f:
        data = yaml.safe_load(f)

    actions = data.get("action_mappings", {})

    print(f"Actions found: {len(actions)}")

    errors = []

    for action_name, action in actions.items():
        for field in REQUIRED_FIELDS:
            if field not in action:
                errors.append(f"{action_name}: missing {field}")

        if not isinstance(action.get("workflow", []), list):
            errors.append(f"{action_name}: workflow must be list")

    if errors:
        print("\nValidation Errors")
        for e in errors:
            print(" -", e)
        sys.exit(1)

    print("Validation passed")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python validate_ontology.py action_to_primitive_mapping.yaml")
        sys.exit(1)

    validate(sys.argv[1])
