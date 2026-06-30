# Example: Enterprise Knowledge Extraction

This guide shows how to extract structured knowledge (APIs, patterns, errors, configs, docs, examples) from an enterprise automation repository and build an executable ontology.

## Step 1: Clone a Repository

```bash
git clone https://github.com/example/enterprise-automation.git repos/enterprise-automation
```

Or use any local directory with automation workflows:

```bash
adf analyze repos/enterprise-automation
```

Expected output:

```
Analyzing repository: repos/enterprise-automation

Files: 1243 (8450.2 KB)
  README: Yes
  License: Yes
  Tests: Yes
  Examples: Yes
  Toy: No

File categories:
  workflow: 287
  script: 198
  config: 145
  test: 312
  documentation: 89
  other: 212

Languages (by extension):
  .yaml: 445 files
  .py: 312 files
  .json: 156 files
  .tf: 89 files
  .sh: 67 files

Detected technologies:
  cloudslang                [████████░░] 92.0%
  terraform                 [███████░░░] 78.5%
  github_actions            [███████░░░] 71.2%
  kubernetes                [█████░░░░░] 55.0%
  ansible                   [████░░░░░░] 42.3%
```

## Step 2: Extract All Knowledge Types

Run all six extractors in a single command:

```bash
adf extract-knowledge repos/enterprise-automation \
  -o knowledge_sft.jsonl \
  --max-apis 100 \
  --max-errors 200 \
  --max-examples 100
```

Expected output:

```
Enterprise Knowledge Extraction (V15)
  Repository: repos/enterprise-automation
  Files: 1243
  Technologies: 5
  Output: knowledge_sft.jsonl

Extracting APIs... found 73 API definitions
Extracting patterns... found 42 automation patterns
Extracting errors... found 156 error patterns
Extracting configs... found 89 configuration artifacts
Extracting docs... found 64 documentation sections
Extracting examples... found 38 runnable examples
Building ontology... done

Knowledge extraction complete!
  Total records generated: 462
  Output: knowledge_sft.jsonl
```

## Step 3: Explore Individual Extraction Commands

### Extract APIs Only

```bash
adf extract-api repos/enterprise-automation -o api_sft.jsonl
```

Expected output:

```
API extraction complete: 89 records, 73 APIs found
  Output: api_sft.jsonl
```

Each record contains an API call, its parameters, return values, and SFT-style instruction/response pairs.

### Extract Patterns Only

```bash
adf extract-patterns repos/enterprise-automation -o patterns_sft.jsonl
```

Expected output:

```
Pattern extraction complete: 56 records, 42 patterns found
  Output: patterns_sft.jsonl
```

Patterns include retry logic, compensation transactions, parallel fan-out, approval gates, and circuit breakers.

### Extract Errors Only

```bash
adf extract-errors repos/enterprise-automation -o errors_sft.jsonl
```

Expected output:

```
Error extraction complete: 178 records, 156 errors found
  Output: errors_sft.jsonl
```

Error records include exception types, stack traces, recovery actions, and mitigations paired as SFT instruction/response.

## Step 4: Build an Enterprise Ontology

Build a structured ontology from the repository:

```bash
adf build-ontology repos/enterprise-automation \
  -o ontology.yaml \
  --format yaml
```

Expected output:

```
Ontology built: 23 services, 87 actions, 12 roles
  Output: ontology.yaml
```

Example ontology structure (view with `cat ontology.yaml`):

```yaml
services:
  - id: svc-001
    name: aws_deployment_service
    type: cloud
    technology: cloudslang
    actions:
      - deploy_ec2
      - configure_security_group
      - create_vpc
      - manage_elastic_ip
    resources:
      - ec2_instance
      - security_group
      - vpc
    dependencies:
      - iam_service
    roles:
      - devops_engineer
      - cloud_administrator

  - id: svc-002
    name: monitoring_service
    type: observability
    technology: cloudslang
    actions:
      - setup_cloudwatch_alarm
      - configure_log_retention
      - create_dashboard
    resources:
      - cloudwatch_alarm
      - log_group
    dependencies:
      - aws_deployment_service
    roles:
      - site_reliability_engineer

actions:
  - id: act-001
    name: deploy_ec2
    service: aws_deployment_service
    inputs:
      ami_id: string
      instance_type: string
      subnet_id: string
    outputs:
      instance_id: string
      public_ip: string
    error_handling:
      - retry_on: throttling_exception
        max_retries: 3
        backoff: exponential
    security_context:
      required_roles:
        - ec2:RunInstances

roles:
  - id: role-001
    name: devops_engineer
    permissions:
      - deploy
      - configure
      - monitor
    inherits: []
```

## Step 5: Examine Output SFT Records

View the first SFT record in the knowledge dataset:

```bash
head -1 knowledge_sft.jsonl | python -m json.tool
```

Example record structure:

```json
{
  "id": "api-001",
  "instruction": "Call the AWS EC2 run_instances API to deploy a new instance",
  "input": "ami_id: ami-0c55b159cbfafe1f0\ninstance_type: t3.large\nsecurity_group_ids: [sg-12345]\nsubnet_id: subnet-67890",
  "output": "response:\n  instance_id: i-0abcd1234efgh5678\n  public_ip: 203.0.113.42\n  state: pending\ndef next_steps:\n  - wait_for_instance_running\n  - associate_elastic_ip",
  "task": "api_call",
  "domain": "cloud_compute",
  "difficulty": "INTERMEDIATE",
  "metadata": {
    "backend": "cloudslang",
    "source_type": "api",
    "api_name": "ec2.run_instances",
    "technology": "cloudslang"
  }
}
```

View all error records:

```bash
python -c "
import json
with open('errors_sft.jsonl') as f:
    for i, line in enumerate(f):
        if i >= 3: break
        rec = json.loads(line)
        print(f\"--- Error {i+1} ---\")
        print(f\"Instruction: {rec['instruction'][:80]}...\")
        print(f\"Output: {rec['output'][:120]}...\")
        print()
"
```

## Step 6: Use Extracted Knowledge for Training

### Combine knowledge with workflow generation

```bash
# Generate workflow dataset
adf generate -n 50000 -o datasets/workflows.jsonl

# Build SFT records
adf build-sft -i datasets/workflows.jsonl -n 50000 -o datasets/sft.jsonl

# Append knowledge SFT records
python -c "
with open('datasets/sft.jsonl', 'a') as out:
    with open('knowledge_sft.jsonl') as f:
        for line in f:
            out.write(line)
print('Appended knowledge records')
"
```

### Register the combined dataset

```bash
adf register-dataset datasets/sft.jsonl --db datasets/index.db --scan
```

Expected output:

```
Registered dataset: d7f9a1b2-...
  Path: datasets/sft.jsonl
  SHA256: a1b2c3d4...
  Records: 500462
```

### Train with the knowledge-augmented dataset

```bash
adf train --dataset-dir dataset \
  --model unsloth/Qwen2.5-7B-bnb-4bit \
  -o output \
  --epochs 3
```

## Step 7: Run V19 Evaluation on Knowledge Quality

Evaluate how well the extracted knowledge covers the repository concepts:

```bash
# Build benchmark from extraction results
adf build-benchmark -n 100 -o benchmarks/knowledge --domains cloud_compute kubernetes

# Evaluate
adf evaluate --model-path output/merged \
  --dataset benchmarks/knowledge/planning.jsonl \
  -o evaluation \
  --backends planning cloudslang
```

Expected output:

```
Evaluating 100 samples across backends...
  Overall Accuracy: 83.45%
  Planning: 85.12%
  CloudSlang: 81.78%
Results saved to evaluation/
```
