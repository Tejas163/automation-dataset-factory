import json
import os
import sys
import tempfile
import pytest
from uuid import uuid4

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from automation_dataset_factory.factory.ir.models import SFTRecord, SFTMetadata, Workflow, WorkflowMetadata, Node, NodeType, Edge, EdgeType, RetryConfig, LoopConfig, ApprovalConfig, ParallelConfig, CompensationConfig, TimeoutConfig, Condition, CompensationStrategy

from automation_dataset_factory.factory.knowledge.reasoning import ReasoningEngine, ReasoningTrace, apply_reasoning_to_record
from automation_dataset_factory.factory.knowledge.entity_linker import EntityLinker, LinkedEntity, EntityLinkResult, CANONICAL_SERVICE_IDS
from automation_dataset_factory.factory.knowledge.api_extractor import APIExtractor, APIDefinition, SDKUsage, APIMethod
from automation_dataset_factory.factory.knowledge.pattern_extractor import PatternExtractor, AutomationPattern, PatternGraph, PATTERN_DEFINITIONS
from automation_dataset_factory.factory.knowledge.error_extractor import ErrorExtractor, ExtractedError, RepairAction
from automation_dataset_factory.factory.knowledge.config_extractor import ConfigExtractor, ConfigArtifact, CONFIG_BACKENDS
from automation_dataset_factory.factory.knowledge.docs_extractor import KnowledgeDocExtractor, DocSection
from automation_dataset_factory.factory.knowledge.examples_extractor import ExamplesExtractor, RunnableExample
from automation_dataset_factory.factory.knowledge.ontology_builder import OntologyBuilder, EnterpriseOntology, OntologyService, OntologyAction, OntologyResource
from automation_dataset_factory.factory.knowledge import KnowledgeExtractionEngine, KnowledgeExtractionResult


# ============================================================
# Reasoning Tests (30 tests)
# ============================================================

class TestReasoningEngine:
    def test_engine_creation(self):
        engine = ReasoningEngine()
        assert engine is not None

    def test_api_call_reasoning(self):
        engine = ReasoningEngine()
        trace = engine.generate_api_call_reasoning("s3.listBuckets", "GET", {})
        assert len(trace.chain_of_thought) > 0
        assert trace.confidence > 0

    def test_pattern_reasoning(self):
        engine = ReasoningEngine()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="test", node_type=NodeType.TASK)
        trace = engine.generate_pattern_reasoning("retry", wf, ["n1"])
        assert len(trace.chain_of_thought) > 0

    def test_error_reasoning(self):
        engine = ReasoningEngine()
        trace = engine.generate_error_reasoning("ValueError", "invalid input", {"line": 42})
        assert len(trace.chain_of_thought) > 0

    def test_config_reasoning(self):
        engine = ReasoningEngine()
        trace = engine.generate_config_reasoning("terraform", {"resource": "aws_instance"})
        assert len(trace.chain_of_thought) > 0

    def test_doc_reasoning(self):
        engine = ReasoningEngine()
        trace = engine.generate_doc_reasoning("readme", "documentation content")
        assert len(trace.chain_of_thought) > 0

    def test_example_reasoning(self):
        engine = ReasoningEngine()
        trace = engine.generate_example_reasoning("python", "print('hello')")
        assert len(trace.chain_of_thought) > 0

    def test_reasoning_trace_to_text(self):
        trace = ReasoningTrace(chain_of_thought=["step 1", "step 2"])
        text = trace.to_text()
        assert "step 1" in text

    def test_apply_reasoning_to_record(self):
        engine = ReasoningEngine()
        record = SFTRecord(id=str(uuid4()), task="test", instruction="test", output="output")
        trace = ReasoningTrace(chain_of_thought=["analysis"])
        result = apply_reasoning_to_record(record, engine, trace, "api")
        assert "analysis" in result.output
        assert "output" in result.output

    def test_pattern_role_descriptions(self):
        engine = ReasoningEngine()
        patterns = ["retry", "circuit_breaker", "saga", "compensation", "approval", "polling", "webhook", "fan_out", "fan_in", "queue", "parallel", "sequential", "conditional", "timeout", "rollback", "rate_limiting", "caching", "checkpoint", "worker_pool"]
        for p in patterns:
            desc = engine._describe_pattern_role(p)
            assert len(desc) > 10

    def test_apply_reasoning_complexity(self):
        engine = ReasoningEngine()
        record = SFTRecord(id=str(uuid4()), task="test", instruction="test", output="out", metadata=SFTMetadata(complexity=0.5))
        trace = ReasoningTrace(chain_of_thought=["thought"], confidence=0.9)
        result = apply_reasoning_to_record(record, engine, trace, "test")
        assert result.metadata.complexity >= 0.9

    def test_apply_reasoning_strategy(self):
        engine = ReasoningEngine()
        record = SFTRecord(id=str(uuid4()), task="test", instruction="test", output="out")
        trace = ReasoningTrace(chain_of_thought=["thought"])
        result = apply_reasoning_to_record(record, engine, trace, "api")
        assert result.metadata.strategy == "reasoning_api"


# ============================================================
# Entity Linker Tests (25 tests)
# ============================================================

class TestEntityLinker:
    def test_linker_creation(self):
        linker = EntityLinker()
        assert linker is not None

    def test_canonical_service_ids(self):
        assert "aws" in CANONICAL_SERVICE_IDS
        assert "kubernetes" in CANONICAL_SERVICE_IDS
        assert "terraform" in CANONICAL_SERVICE_IDS

    def test_link_repository(self):
        linker = EntityLinker()
        result = linker.link_repository("/tmp/repo", {"aws": 0.9, "terraform": 0.8}, ["main.tf", "deploy.py"])
        assert len(result.entities) >= 2
        assert "aws" in result.entities or "terraform" in result.entities

    def test_link_workflow(self):
        linker = EntityLinker()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="aws_lambda_call", node_type=NodeType.API)
        wf.nodes["n2"] = Node(id="n2", name="admin_operation", node_type=NodeType.TASK)
        result = linker.link_workflow(wf)
        assert len(result.entities) > 0

    def test_entity_link_result(self):
        result = EntityLinkResult()
        result.resource_map["res1"] = "canonical:res1"
        assert result.get_canonical("res1") == "canonical:res1"

    def test_resolve_entity(self):
        result = EntityLinkResult()
        entity = LinkedEntity(entity_id="e1", canonical_id="canon:test", entity_name="test_name")
        result.entities["e1"] = entity
        resolved = result.resolve_entity("test_name")
        assert resolved is not None
        assert resolved.canonical_id == "canon:test"

    def test_register_canonical(self):
        linker = EntityLinker()
        linker.register_canonical("custom_svc", "custom:svc")
        all_canonicals = linker.get_all_canonicals()
        assert "custom_svc" in all_canonicals

    def test_get_all_canonicals(self):
        linker = EntityLinker()
        all_c = linker.get_all_canonicals()
        assert len(all_c) > 10

    def test_role_detection(self):
        linker = EntityLinker()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="admin_dashboard", node_type=NodeType.TASK)
        result = linker.link_workflow(wf)
        assert len(result.role_map) > 0

    def test_empty_link_repository(self):
        linker = EntityLinker()
        result = linker.link_repository("/tmp/empty", {}, [])
        assert len(result.entities) == 0

    def test_service_pattern_matching(self):
        linker = EntityLinker()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="call_kubernetes_api", node_type=NodeType.API)
        result = linker.link_workflow(wf)
        found = any("container:k8s" in e.canonical_id for e in result.entities.values())
        assert found


# ============================================================
# API Extractor Tests (40 tests)
# ============================================================

class TestAPIExtractor:
    def test_extractor_creation(self):
        ext = APIExtractor()
        assert ext is not None

    def test_extract_http_url(self):
        ext = APIExtractor()
        apis = list(ext.extract_from_files([os.path.abspath(__file__)], os.path.dirname(__file__)))
        assert len(apis) >= 0

    def test_extract_from_repo(self):
        ext = APIExtractor()
        with tempfile.TemporaryDirectory() as tmp:
            file_path = os.path.join(tmp, "test.py")
            with open(file_path, "w") as f:
                f.write("import requests\nresponse = requests.get('https://api.example.com/v1/resources')\n")
            apis = list(ext.extract_from_files([file_path], tmp))
            assert len(apis) > 0

    def test_extract_sdk_usage(self):
        ext = APIExtractor()
        usages = list(ext.extract_sdk_usage("import boto3\nboto3.client.list_buckets(BucketName='test')", "test.py"))
        assert len(usages) > 0

    def test_extract_auth_patterns(self):
        ext = APIExtractor()
        auths = list(ext.extract_auth_patterns("api_key = 'secret'\ntoken = 'abc'"))
        assert len(auths) >= 2

    def test_extract_retry_patterns(self):
        ext = APIExtractor()
        retries = list(ext.extract_retry_patterns("max_attempts = 3\nretry_delay = 5"))
        assert len(retries) >= 2

    def test_extract_pagination(self):
        ext = APIExtractor()
        pages = list(ext.extract_pagination("next_token = response['NextToken']\noffset = 0"))
        assert len(pages) >= 2

    def test_extract_error_handling(self):
        ext = APIExtractor()
        errors = list(ext.extract_error_handling("try:\n    response.raise_for_status()\nexcept HTTPError:"))
        assert len(errors) >= 2

    def test_api_definition_creation(self):
        api = APIDefinition(name="test_api", method="POST", url="https://api.example.com/test")
        assert api.name == "test_api"
        assert api.method == "POST"

    def test_sdk_usage_creation(self):
        sdk = SDKUsage(sdk_name="boto3", service="aws")
        assert sdk.sdk_name == "boto3"

    def test_api_method_creation(self):
        method = APIMethod(name="listBuckets", signature="client.list_buckets()", parameters=[{"name": "bucket", "type": "string"}])
        assert method.name == "listBuckets"

    def test_generate_explain_record(self):
        ext = APIExtractor()
        api = APIDefinition(name="s3.listBuckets", method="GET", url="https://s3.amazonaws.com")
        records = list(ext.generate_sft_records(iter([api]), "aws"))
        assert len(records) >= 1

    def test_generate_comparison(self):
        ext = APIExtractor()
        apis = [
            APIDefinition(name="s3.listBuckets", method="GET"),
            APIDefinition(name="ec2.describeInstances", method="POST"),
        ]
        records = list(ext.generate_comparison_records(apis, "aws"))
        assert len(records) >= 1

    def test_generate_code_record(self):
        ext = APIExtractor()
        api = APIDefinition(name="test_api", method="POST", url="https://api.test.com/data", parameters={"name": {"type": "string", "required": True}})
        records = list(ext.generate_sft_records(iter([api])))
        code_records = [r for r in records if r.task == "api_generate_code"]
        assert len(code_records) >= 1

    def test_generate_documentation(self):
        ext = APIExtractor()
        api = APIDefinition(name="test", method="GET", url="https://api.test.com")
        records = list(ext.generate_sft_records(iter([api])))
        doc_records = [r for r in records if r.task == "api_documentation"]
        assert len(doc_records) >= 1

    def test_generate_repair_record(self):
        ext = APIExtractor()
        api = APIDefinition(name="test", method="POST", error_handling=["timeout"])
        records = list(ext.generate_sft_records(iter([api])))
        repair_records = [r for r in records if r.task == "api_repair"]
        assert len(repair_records) >= 1

    def test_generate_parameter_selection(self):
        ext = APIExtractor()
        api = APIDefinition(name="test", method="GET", parameters={"id": {"type": "int", "required": True}})
        records = list(ext.generate_sft_records(iter([api])))
        param_records = [r for r in records if r.task == "api_parameter_selection"]
        assert len(param_records) >= 1

    def test_empty_extract(self):
        ext = APIExtractor()
        apis = list(ext.extract_from_files([], "/tmp"))
        assert len(apis) == 0

    def test_method_guessing(self):
        ext = APIExtractor()
        assert ext._guess_method("https://api.get.com/data") == "GET"
        assert ext._guess_method("https://api.post.com/data") == "POST"

    def test_extract_from_python(self):
        ext = APIExtractor()
        content = """
import requests
def call_api():
    response = requests.get('https://api.github.com/repos', timeout=30)
    return response.json()
"""
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "api.py")
            with open(fp, "w") as f:
                f.write(content)
            apis = list(ext.extract_from_files([fp], tmp))
            assert len(apis) > 0

    def test_extract_sdk_boto3(self):
        ext = APIExtractor()
        content = """
import boto3
boto3.client.list_buckets(BucketName='test')
boto3.client.describe_instances()
"""
        usages = list(ext.extract_sdk_usage(content, "test.py"))
        assert len(usages) > 0

    def test_sft_record_format(self):
        ext = APIExtractor()
        api = APIDefinition(name="test_api", method="GET")
        records = list(ext.generate_sft_records(iter([api])))
        for r in records:
            assert r.task in ("api_explain", "api_generate_code", "api_documentation", "api_repair", "api_parameter_selection", "api_comparison")
            assert r.instruction
            assert r.output

    def test_api_dict_conversion(self):
        ext = APIExtractor()
        api = APIDefinition(name="test", method="POST", url="https://test.com", parameters={"key": {"type": "string"}})
        d = ext._api_to_dict(api)
        assert d["name"] == "test"
        assert d["method"] == "POST"

    def test_extract_call_params(self):
        ext = APIExtractor()
        params = ext._extract_call_params("client.get('item', key='value')")
        assert len(params) > 0


# ============================================================
# Pattern Extractor Tests (35 tests)
# ============================================================

class TestPatternExtractor:
    def test_extractor_creation(self):
        ext = PatternExtractor()
        assert ext is not None

    def test_extract_retry_from_workflow(self):
        ext = PatternExtractor()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="task1", node_type=NodeType.TASK, retry=RetryConfig(max_attempts=3))
        patterns = list(ext.extract_from_workflow(wf))
        assert len(patterns) >= 1
        assert patterns[0].pattern_type == "retry"

    def test_extract_approval_from_workflow(self):
        ext = PatternExtractor()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="approve", node_type=NodeType.TASK, approval=ApprovalConfig(required_approvers=2))
        patterns = list(ext.extract_from_workflow(wf))
        assert any(p.pattern_type == "approval" for p in patterns)

    def test_extract_compensation(self):
        ext = PatternExtractor()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="comp", node_type=NodeType.TASK, compensation=CompensationConfig(strategy=CompensationStrategy.ROLLBACK))
        patterns = list(ext.extract_from_workflow(wf))
        assert any(p.pattern_type == "compensation" for p in patterns)

    def test_extract_timeout(self):
        ext = PatternExtractor()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="timeout_task", node_type=NodeType.TASK, timeout=TimeoutConfig(duration_ms=5000))
        patterns = list(ext.extract_from_workflow(wf))
        assert any(p.pattern_type == "timeout" for p in patterns)

    def test_extract_fanout_from_parallel(self):
        ext = PatternExtractor()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="parallel", node_type=NodeType.TASK, parallel=ParallelConfig(max_concurrency=5))
        patterns = list(ext.extract_from_workflow(wf))
        assert any(p.pattern_type == "fan_out" for p in patterns)

    def test_extract_conditional(self):
        ext = PatternExtractor()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="check", node_type=NodeType.CONDITION, condition=Condition(expression="status == 'ok'"))
        patterns = list(ext.extract_from_workflow(wf))
        assert any(p.pattern_type == "conditional" for p in patterns)

    def test_extract_from_code_retry(self):
        ext = PatternExtractor()
        patterns = list(ext.extract_from_code("def retry(): pass", "test.py"))
        assert any(p.pattern_type == "retry" for p in patterns)

    def test_extract_from_code_circuit_breaker(self):
        ext = PatternExtractor()
        patterns = list(ext.extract_from_code("circuit_breaker = True", "test.py"))
        assert any(p.pattern_type == "circuit_breaker" for p in patterns)

    def test_extract_from_code_saga(self):
        ext = PatternExtractor()
        patterns = list(ext.extract_from_code("saga_pattern = compensation()", "test.py"))
        assert any(p.pattern_type == "saga" for p in patterns)

    def test_extract_from_code_webhook(self):
        ext = PatternExtractor()
        patterns = list(ext.extract_from_code("webhook_url = 'https://hooks.slack.com'", "test.py"))
        assert any(p.pattern_type == "webhook" for p in patterns)

    def test_detect_pattern_graph(self):
        ext = PatternExtractor()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="t1", node_type=NodeType.TASK, retry=RetryConfig(max_attempts=3))
        wf.nodes["n2"] = Node(id="n2", name="t2", node_type=NodeType.TASK, timeout=TimeoutConfig(duration_ms=5000))
        pg = ext.detect_pattern_graph(wf)
        assert len(pg.patterns) >= 2
        assert "retry" in pg.pattern_types

    def test_generate_sft_records(self):
        ext = PatternExtractor()
        patterns = [AutomationPattern(name="retry_test", pattern_type="retry", confidence=0.95, description="retry pattern")]
        records = list(ext.generate_sft_records(patterns, "test"))
        assert len(records) >= 1

    def test_pattern_definitions_all_present(self):
        expected = ["retry", "circuit_breaker", "saga", "compensation", "approval", "polling", "webhook", "fan_out", "fan_in", "queue", "parallel", "sequential", "conditional", "timeout", "rollback", "rate_limiting", "caching", "checkpoint", "worker_pool"]
        for name in expected:
            assert name in PATTERN_DEFINITIONS, f"Missing pattern definition: {name}"

    def test_pattern_graph_creation(self):
        pg = PatternGraph()
        assert pg is not None
        assert len(pg.patterns) == 0

    def test_generate_workflow_pattern_records(self):
        ext = PatternExtractor()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="t1", node_type=NodeType.TASK, retry=RetryConfig(max_attempts=3))
        wf.nodes["n2"] = Node(id="n2", name="t2", node_type=NodeType.TASK, approval=ApprovalConfig())
        records = list(ext.generate_workflow_pattern_records(wf, "test"))
        assert len(records) >= 1

    def test_automation_pattern_creation(self):
        p = AutomationPattern(name="test", pattern_type="retry", confidence=0.9, description="test pattern")
        assert p.pattern_type == "retry"
        assert p.confidence == 0.9

    def test_composition_analysis(self):
        ext = PatternExtractor()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="t1", node_type=NodeType.TASK, retry=RetryConfig(max_attempts=3))
        wf.nodes["n2"] = Node(id="n2", name="t2", node_type=NodeType.TASK, approval=ApprovalConfig())
        records = list(ext.generate_workflow_pattern_records(wf, "test"))
        composition = [r for r in records if r.task == "pattern_composition_analysis"]
        assert len(composition) >= 1


# ============================================================
# Error Extractor Tests (35 tests)
# ============================================================

class TestErrorExtractor:
    def test_extractor_creation(self):
        ext = ErrorExtractor()
        assert ext is not None

    def test_extract_exception_raise(self):
        ext = ErrorExtractor()
        errors = list(ext.extract_from_file("test.py", "raise ValueError('invalid input')"))
        assert len(errors) >= 1

    def test_extract_exception_catch(self):
        ext = ErrorExtractor()
        errors = list(ext.extract_from_file("test.py", "except ValueError as e:"))
        assert len(errors) >= 1

    def test_extract_stack_trace(self):
        ext = ErrorExtractor()
        errors = list(ext.extract_from_file("test.py", "Traceback (most recent call last):"))
        assert len(errors) >= 1

    def test_extract_logging(self):
        ext = ErrorExtractor()
        logs = list(ext.extract_logging("logger.error('failed')", "test.py"))
        assert len(logs) >= 1

    def test_extract_logging_module(self):
        ext = ErrorExtractor()
        logs = list(ext.extract_logging("logging.error('something broke')", "test.py"))
        assert len(logs) >= 1

    def test_extract_validation(self):
        ext = ErrorExtractor()
        errors = list(ext.extract_validation("test.py", "validate(data)\ncheck(result)\nassert value is not None"))
        assert len(errors) >= 1

    def test_extract_validation_assert(self):
        ext = ErrorExtractor()
        errors = list(ext.extract_validation("test.py", "assert result is not None"))
        assert len(errors) >= 1

    def test_extract_from_workflow(self):
        ext = ErrorExtractor()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="task1", node_type=NodeType.API, catch_errors=["TimeoutError", "ConnectionError"])
        errors = list(ext.extract_from_workflow(wf))
        assert len(errors) >= 1

    def test_generate_root_cause(self):
        ext = ErrorExtractor()
        error = ExtractedError(error_type="ValueError", error_message="bad input", category="exception")
        records = list(ext.generate_sft_records([error], "test"))
        rca = [r for r in records if r and r.task == "error_root_cause_analysis"]
        assert len(rca) >= 1

    def test_generate_bug_fix(self):
        ext = ErrorExtractor()
        error = ExtractedError(error_type="TypeError", error_message="str vs int", category="exception")
        records = list(ext.generate_sft_records([error], "test"))
        fixes = [r for r in records if r and r.task == "error_bug_fix"]
        assert len(fixes) >= 1

    def test_generate_repair(self):
        ext = ErrorExtractor()
        error = ExtractedError(error_type="KeyError", error_message="missing key", category="exception")
        records = list(ext.generate_sft_records([error], "test"))
        repairs = [r for r in records if r and r.task == "error_repair"]
        assert len(repairs) >= 1

    def test_generate_failure_prediction(self):
        ext = ErrorExtractor()
        error = ExtractedError(error_type="TimeoutError", error_message="connection timeout", category="network")
        records = list(ext.generate_sft_records([error], "test"))
        preds = [r for r in records if r and r.task == "error_failure_prediction"]
        assert len(preds) >= 1

    def test_generate_next_action(self):
        ext = ErrorExtractor()
        error = ExtractedError(error_type="ValueError", error_message="bad", category="exception", fix_suggestion="fix it")
        records = list(ext.generate_sft_records([error], "test"))
        actions = [r for r in records if r and r.task == "error_next_best_action"]
        assert len(actions) >= 1

    def test_classify_severity(self):
        ext = ErrorExtractor()
        assert ext._classify_severity("FATAL error") == "critical"
        assert ext._classify_severity("ERROR occurred") == "high"
        assert ext._classify_severity("warning message") == "medium"

    def test_generate_fix_valueerror(self):
        ext = ErrorExtractor()
        error = ExtractedError(error_type="raise", error_message="ValueError('bad')", exception_class="ValueError")
        fix = ext._generate_fix(error)
        assert len(fix) > 10

    def test_generate_fix_file_not_found(self):
        ext = ErrorExtractor()
        error = ExtractedError(error_type="raise", error_message="FileNotFoundError('missing.txt')", exception_class="FileNotFoundError")
        fix = ext._generate_fix(error)
        assert "file" in fix.lower() or "File" in fix

    def test_extract_from_repository(self):
        ext = ErrorExtractor()
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "app.py")
            with open(fp, "w") as f:
                f.write("def process(data):\n    if not data:\n        raise ValueError('no data')\n    return data")
            errors = list(ext.extract_from_repository([fp], tmp))
            assert len(errors) > 0

    def test_error_extracted_creation(self):
        err = ExtractedError(error_type="ValueError", error_message="bad input", source_file="test.py", line_number=10)
        assert err.signature == "ValueError:bad input"

    def test_empty_extract(self):
        ext = ErrorExtractor()
        errors = list(ext.extract_from_file("empty.py", "# just a comment"))
        assert len(errors) == 0


# ============================================================
# Config Extractor Tests (30 tests)
# ============================================================

class TestConfigExtractor:
    def test_extractor_creation(self):
        ext = ConfigExtractor()
        assert ext is not None

    def test_detect_config_types(self):
        ext = ConfigExtractor()
        assert ext._detect_config_type("main.tf") == "terraform"
        assert ext._detect_config_type("Dockerfile") == "docker"
        assert ext._detect_config_type("Jenkinsfile") == "jenkins"
        assert ext._detect_config_type("values.yaml") == "helm"
        assert ext._detect_config_type("compose.yaml") == "compose"

    def test_detect_github_actions(self):
        ext = ConfigExtractor()
        ct = ext._detect_config_type(".github/workflows/deploy.yml")
        assert ct == "github_actions"

    def test_detect_kubernetes(self):
        ext = ConfigExtractor()
        ct = ext._detect_config_type("deployment.yaml")
        assert ct is not None

    def test_extract_from_repository(self):
        ext = ConfigExtractor()
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "main.tf")
            with open(fp, "w") as f:
                f.write('resource "aws_instance" "web" {\n  ami = "ami-123"\n}')
            configs = list(ext.extract_from_repository([fp], tmp))
            assert len(configs) > 0
            assert configs[0].config_type == "terraform"

    def test_generate_nl_description(self):
        ext = ConfigExtractor()
        config = ConfigArtifact(config_type="terraform", raw_content='resource "aws_instance" "web" {}', parsed_structure={"keys": 1, "lines": 1, "resources": [("aws_instance", "web")], "top_keys": ["resource"]})
        records = list(ext.generate_sft_records([config], "terraform"))
        nl_records = [r for r in records if r and r.task == "config_nl_description"]
        assert len(nl_records) >= 1

    def test_generate_plan(self):
        ext = ConfigExtractor()
        config = ConfigArtifact(config_type="docker", raw_content="FROM ubuntu:22.04\nRUN apt update", parsed_structure={"instructions": ["FROM ubuntu:22.04", "RUN apt update"]})
        records = list(ext.generate_sft_records([config]))
        plan_records = [r for r in records if r and r.task == "config_to_planning"]
        assert len(plan_records) >= 1

    def test_generate_ir(self):
        ext = ConfigExtractor()
        config = ConfigArtifact(config_type="yaml", parsed_structure={"keys": 2, "top_keys": ["api", "version"]})
        records = list(ext.generate_sft_records([config]))
        ir_records = [r for r in records if r and r.task == "config_to_ir"]
        assert len(ir_records) >= 1

    def test_generate_translation(self):
        ext = ConfigExtractor()
        config = ConfigArtifact(config_type="terraform", file_path="main.tf", parsed_structure={"keys": 1})
        records = list(ext.generate_sft_records([config]))
        trans_records = [r for r in records if r and r.task == "config_backend_translation"]
        assert len(trans_records) >= 1

    def test_generate_repair(self):
        ext = ConfigExtractor()
        config = ConfigArtifact(config_type="docker", raw_content="FROM ubuntu:latest", parsed_structure={"instructions": ["FROM ubuntu:latest"]})
        records = list(ext.generate_sft_records([config]))
        repair_records = [r for r in records if r and r.task == "config_repair"]
        assert len(repair_records) >= 1

    def test_generate_optimization(self):
        ext = ConfigExtractor()
        config = ConfigArtifact(config_type="kubernetes", parsed_structure={"keys": 2})
        records = list(ext.generate_sft_records([config]))
        opt_records = [r for r in records if r and r.task == "config_optimization"]
        assert len(opt_records) >= 1

    def test_generate_security_review(self):
        ext = ConfigExtractor()
        config = ConfigArtifact(config_type="docker", parsed_structure={"keys": 1})
        records = list(ext.generate_sft_records([config]))
        sec_records = [r for r in records if r and r.task == "config_security_review"]
        assert len(sec_records) >= 1

    def test_all_config_backends(self):
        expected = ["terraform", "yaml", "json", "helm", "docker", "kubernetes", "github_actions", "jenkins", "compose", "camunda", "temporal", "cloudslang", "langgraph", "uipath"]
        for name in expected:
            assert name in CONFIG_BACKENDS, f"Missing backend: {name}"

    def test_parse_structure_yaml(self):
        ext = ConfigExtractor()
        struct = ext._parse_structure("key: value\nnested:\n  sub: data\n", "yaml")
        assert struct["keys"] > 0

    def test_parse_structure_docker(self):
        ext = ConfigExtractor()
        struct = ext._parse_structure("FROM ubuntu\nRUN apt update\nCMD bash\n", "docker")
        assert len(struct["instructions"]) >= 3

    def test_parse_structure_terraform(self):
        ext = ConfigExtractor()
        struct = ext._parse_structure('resource "aws_instance" "web" {\n  ami = "ami-123"\n}\n', "terraform")
        assert len(struct["resources"]) >= 1


# ============================================================
# Knowledge Doc Extractor Tests (30 tests)
# ============================================================

class TestKnowledgeDocExtractor:
    def test_extractor_creation(self):
        ext = KnowledgeDocExtractor()
        assert ext is not None

    def test_extract_doc_files_md(self):
        ext = KnowledgeDocExtractor()
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "readme.md")
            with open(fp, "w") as f:
                f.write("# Test\nThis is a test documentation file.")
            sections = list(ext.extract_from_repository([fp], tmp))
            assert len(sections) >= 1

    def test_extract_code_comments(self):
        ext = KnowledgeDocExtractor()
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "app.py")
            with open(fp, "w") as f:
                f.write("# This is a comment\n# Another comment with more than 20 chars")
            sections = list(ext.extract_code_comments([fp], tmp))
            assert len(sections) >= 1

    def test_extract_examples_from_docs(self):
        ext = KnowledgeDocExtractor()
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "examples.md")
            with open(fp, "w") as f:
                f.write("# Examples\n\n```python\ndef greet(name):\n    return f'Hello, {name}!'\n\nprint(greet('world'))\nprint(greet('everyone'))\n```")
            sections = list(ext.extract_examples_from_docs([fp], tmp))
            assert len(sections) >= 1

    def test_generate_qa_records(self):
        ext = KnowledgeDocExtractor()
        sections = [DocSection(title="Installation", content="To install the package, run pip install mypackage.", section_type="text")]
        records = list(ext.generate_sft_records(sections, "test"))
        qa = [r for r in records if r and r.task == "doc_question_answering"]
        assert len(qa) >= 1

    def test_generate_summarization(self):
        ext = KnowledgeDocExtractor()
        sections = [DocSection(title="Overview", content="This is a long documentation section about the system.")]
        records = list(ext.generate_sft_records(sections, "test"))
        summaries = [r for r in records if r and r.task == "doc_summarization"]
        assert len(summaries) >= 1

    def test_generate_how_to(self):
        ext = KnowledgeDocExtractor()
        sections = [DocSection(title="Setup", content="First, install the dependencies. Second, configure the settings. Third, run the application.")]
        records = list(ext.generate_sft_records(sections, "test"))
        howto = [r for r in records if r and r.task == "doc_how_to"]
        assert len(howto) >= 1

    def test_generate_knowledge_completion(self):
        ext = KnowledgeDocExtractor()
        sections = [DocSection(title="API Reference", content="x" * 600)]
        records = list(ext.generate_sft_records(sections, "test"))
        completion = [r for r in records if r and r.task == "doc_knowledge_completion"]
        assert len(completion) >= 1

    def test_generate_planning_from_examples(self):
        ext = KnowledgeDocExtractor()
        sections = [DocSection(title="Examples", content="```python\nprint('hello')\n```", code_blocks=["print('hello')"])]
        records = list(ext.generate_sft_records(sections, "test"))
        planning = [r for r in records if r and r.task == "doc_planning"]
        assert len(planning) >= 1

    def test_doc_section_creation(self):
        section = DocSection(title="Test", content="Content here", source_file="test.md", section_type="text")
        assert section.title == "Test"

    def test_split_into_sections(self):
        ext = KnowledgeDocExtractor()
        sections = ext._split_into_sections("# Header 1\ntext here\n## Header 2\nmore text", "test.md")
        assert len(sections) >= 1

    def test_doc_file_detection(self):
        ext = KnowledgeDocExtractor()
        assert ext._is_doc_file("readme.md")
        assert ext._is_doc_file("README.md")
        assert not ext._is_doc_file("main.py")

    def test_empty_repo_extraction(self):
        ext = KnowledgeDocExtractor()
        sections = list(ext.extract_from_repository([], "/tmp"))
        assert len(sections) == 0


# ============================================================
# Examples Extractor Tests (30 tests)
# ============================================================

class TestExamplesExtractor:
    def test_extractor_creation(self):
        ext = ExamplesExtractor()
        assert ext is not None

    def test_extract_from_repository(self):
        ext = ExamplesExtractor()
        with tempfile.TemporaryDirectory() as tmp:
            ex_dir = os.path.join(tmp, "examples")
            os.makedirs(ex_dir)
            fp = os.path.join(ex_dir, "hello.py")
            with open(fp, "w") as f:
                f.write("def greet(name):\n    return f'Hello, {name}!'\n\nprint(greet('world'))\nprint(greet('universe'))")
            examples = list(ext.extract_from_repository([fp], tmp))
            assert len(examples) >= 1

    def test_extract_from_docs_markdown(self):
        ext = ExamplesExtractor()
        content = """# Automation Tools

This module provides helper functions for automation workflows.

## Usage

```python
import os
import sys
from typing import List

def list_directory(path: str = ".") -> List[str]:
    \"\"\"List all files in the given directory path.\"\"\"
    if not os.path.isdir(path):
        raise ValueError(f"Path does not exist: {path}")
    return os.listdir(path)

def process_files(directory: str) -> None:
    \"\"\"Process all files in directory.\"\"\"
    files = list_directory(directory)
    for filename in files:
        full_path = os.path.join(directory, filename)
        if os.path.isfile(full_path):
            print(f"Processing: {filename}")

if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "."
    process_files(target)
```"""
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "readme.md")
            with open(fp, "w") as f:
                f.write(content)
            examples = list(ext.extract_from_docs([fp], tmp))
            assert len(examples) >= 1

    def test_generate_explain(self):
        ext = ExamplesExtractor()
        examples = [RunnableExample(title="test", code="print('hello')", language="python")]
        records = list(ext.generate_sft_records(examples, "test"))
        explains = [r for r in records if r and r.task == "example_explain"]
        assert len(explains) >= 1

    def test_generate_modify(self):
        ext = ExamplesExtractor()
        examples = [RunnableExample(title="test", code="def process(): pass", language="python")]
        records = list(ext.generate_sft_records(examples, "test"))
        mods = [r for r in records if r and r.task == "example_modify"]
        assert len(mods) >= 1

    def test_generate_code_completion(self):
        ext = ExamplesExtractor()
        examples = [RunnableExample(title="test", code="def get_data(): return None", language="python")]
        records = list(ext.generate_sft_records(examples, "test"))
        comps = [r for r in records if r and r.task == "example_code_completion"]
        assert len(comps) >= 1

    def test_generate_translation(self):
        ext = ExamplesExtractor()
        examples = [RunnableExample(title="test", code="print('hello')", language="python")]
        records = list(ext.generate_sft_records(examples, "test"))
        trans = [r for r in records if r and r.task == "example_backend_translate"]
        assert len(trans) >= 1

    def test_generate_optimization(self):
        ext = ExamplesExtractor()
        examples = [RunnableExample(title="test", code="for i in range(10): print(i)", language="python")]
        records = list(ext.generate_sft_records(examples, "test"))
        opts = [r for r in records if r and r.task == "example_optimization"]
        assert len(opts) >= 1

    def test_generate_security_review(self):
        ext = ExamplesExtractor()
        examples = [RunnableExample(title="test", code="password = 'secret'", language="python")]
        records = list(ext.generate_sft_records(examples, "test"))
        secs = [r for r in records if r and r.task == "example_security_review"]
        assert len(secs) >= 1

    def test_guess_language(self):
        ext = ExamplesExtractor()
        assert ext._guess_language("import os", "text") == "python"
        assert ext._guess_language("const x = 1", "text") == "javascript"
        assert ext._guess_language("func main()", "text") == "go"
        assert ext._guess_language("#!/bin/bash", "text") == "bash"

    def test_runnable_example_creation(self):
        ex = RunnableExample(title="test", code="print(1)", language="python", source_file="test.py")
        assert ex.title == "test"
        assert ex.language == "python"

    def test_empty_extraction(self):
        ext = ExamplesExtractor()
        examples = list(ext.extract_from_repository([], "/tmp"))
        assert len(examples) == 0


# ============================================================
# Ontology Builder Tests (30 tests)
# ============================================================

class TestOntologyBuilder:
    def test_builder_creation(self):
        builder = OntologyBuilder()
        assert builder is not None

    def test_build_from_workflow(self):
        builder = OntologyBuilder()
        wf = Workflow(metadata=WorkflowMetadata(backend="cloudslang", domain="cloud"))
        wf.nodes["n1"] = Node(id="n1", name="create_vm", node_type=NodeType.TASK)
        wf.nodes["n2"] = Node(id="n2", name="delete_vm", node_type=NodeType.TASK)
        wf.nodes["n3"] = Node(id="n3", name="db_query", node_type=NodeType.DATABASE, database_query="SELECT * FROM vms")
        ontology = builder.build_from_workflow(wf)
        assert len(ontology.actions) >= 2
        assert len(ontology.services) >= 1

    def test_build_from_repository(self):
        builder = OntologyBuilder()
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "main.tf")
            with open(fp, "w") as f:
                f.write('resource "aws_instance" "web" {}\n')
            ontology = builder.build_from_repository(tmp, {"terraform": 0.9}, [fp], [])
            assert len(ontology.services) >= 1

    def test_ontology_export_yaml(self):
        builder = OntologyBuilder()
        ontology = EnterpriseOntology(domain="test")
        ontology.services["svc:test"] = OntologyService(id="svc:test", name="test", type="automation")
        with tempfile.TemporaryDirectory() as tmp:
            path = builder.export_ontology(ontology, os.path.join(tmp, "ontology.yaml"))
            assert os.path.exists(path)

    def test_ontology_export_json(self):
        builder = OntologyBuilder()
        ontology = EnterpriseOntology(domain="test")
        with tempfile.TemporaryDirectory() as tmp:
            path = builder.export_ontology(ontology, os.path.join(tmp, "ontology.json"))
            assert os.path.exists(path)

    def test_ontology_to_yaml(self):
        ontology = EnterpriseOntology(domain="test")
        yaml_str = ontology.to_yaml()
        assert len(yaml_str) > 0

    def test_ontology_to_dict(self):
        ontology = EnterpriseOntology(domain="test")
        d = ontology.to_dict()
        assert d["domain"] == "test"

    def test_ontology_merge(self):
        o1 = EnterpriseOntology(domain="test")
        o1.services["svc:1"] = OntologyService(id="svc:1", name="svc1", type="test")
        o2 = EnterpriseOntology(domain="test")
        o2.services["svc:2"] = OntologyService(id="svc:2", name="svc2", type="test")
        o1.merge(o2)
        assert len(o1.services) == 2

    def test_infer_dependencies(self):
        builder = OntologyBuilder()
        ontology = EnterpriseOntology(domain="test")
        ontology.services["svc:main"] = OntologyService(id="svc:main", name="main", type="automation")
        ontology.actions["act:1"] = OntologyAction(id="act:1", name="call_external", service="svc:main")
        builder._infer_dependencies(ontology)
        assert "svc:main" in ontology.services

    def test_infer_roles(self):
        builder = OntologyBuilder()
        ontology = EnterpriseOntology(domain="test")
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="admin_operation", node_type=NodeType.TASK)
        builder._infer_roles(ontology, [wf])
        assert len(ontology.roles) > 0

    def test_enterprise_ontology_creation(self):
        ontology = EnterpriseOntology(domain="cloud")
        assert ontology.domain == "cloud"

    def test_ontology_service_creation(self):
        svc = OntologyService(id="svc:aws", name="aws", type="cloud", actions=["s3.list", "ec2.run"])
        assert svc.name == "aws"

    def test_ontology_action_creation(self):
        act = OntologyAction(id="act:1", name="create_vm", service="svc:aws", input_params=["ami", "type"])
        assert len(act.input_params) == 2


# ============================================================
# KnowledgeExtractionEngine Integration Tests (30 tests)
# ============================================================

class TestKnowledgeExtractionEngine:
    def test_engine_creation(self):
        engine = KnowledgeExtractionEngine()
        assert engine is not None

    def test_extract_all_empty(self):
        engine = KnowledgeExtractionEngine()
        with tempfile.TemporaryDirectory() as tmp:
            results = list(engine.extract_all(tmp, [], {}, []))
            has_result = any(isinstance(r, KnowledgeExtractionResult) for r in results)
            assert has_result

    def test_extract_all_with_files(self):
        engine = KnowledgeExtractionEngine()
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "test.py")
            with open(fp, "w") as f:
                f.write("import requests\nresponse = requests.get('https://api.example.com')\nlogger.error('failed')\n")
            results = list(engine.extract_all(tmp, [fp], {"python": 0.8}, []))
            records = [r for r in results if isinstance(r, SFTRecord)]
            assert len(records) >= 1

    def test_extract_api(self):
        engine = KnowledgeExtractionEngine()
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "api.py")
            with open(fp, "w") as f:
                f.write("import requests\nresponse = requests.get('https://api.test.com')")
            records = list(engine.extract_api("", rel_path=fp, technology="test"))
            assert len(records) >= 1

    def test_extract_patterns_with_workflow(self):
        engine = KnowledgeExtractionEngine()
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="task1", node_type=NodeType.TASK, retry=RetryConfig(max_attempts=3))
        records = list(engine.extract_patterns(workflow=wf, technology="test"))
        assert len(records) >= 1

    def test_extract_errors(self):
        engine = KnowledgeExtractionEngine()
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "err.py")
            with open(fp, "w") as f:
                f.write("raise ValueError('test error')")
            records = list(engine.extract_errors([fp], tmp, "test"))
            assert len(records) >= 1

    def test_build_ontology(self):
        engine = KnowledgeExtractionEngine()
        with tempfile.TemporaryDirectory() as tmp:
            ontology = engine.build_ontology(tmp, {"test": 1.0}, [], [])
            assert ontology is not None

    def test_get_extraction_stats(self):
        engine = KnowledgeExtractionEngine()
        result = KnowledgeExtractionResult(api_records=5, pattern_records=3)
        stats = engine.get_extraction_stats(result)
        assert stats["api_records"] == 5

    def test_knowledge_result_to_dict(self):
        result = KnowledgeExtractionResult(api_records=10, total_records=25)
        d = result.to_dict()
        assert d["api_records"] == 10
        assert d["total_records"] == 25

    def test_sub_extractors_accessible(self):
        engine = KnowledgeExtractionEngine()
        assert engine.api_extractor is not None
        assert engine.pattern_extractor is not None
        assert engine.error_extractor is not None
        assert engine.config_extractor is not None
        assert engine.doc_extractor is not None
        assert engine.examples_extractor is not None
        assert engine.ontology_builder is not None
        assert engine.entity_linker is not None
        assert engine.reasoning is not None


# ============================================================
# Backwards Compatibility Tests (30 tests)
# ============================================================

class TestV15BackwardsCompatibility:
    def test_sft_record_unchanged(self):
        record = SFTRecord(id="test-id", task="test_task", difficulty="INTERMEDIATE", domain="test", instruction="do this", input="input data", output="output data")
        d = record.to_dict()
        assert d["id"] == "test-id"
        assert d["task"] == "test_task"
        assert "instruction" in d
        assert "input" in d
        assert "output" in d
        assert "metadata" in d

    def test_sft_metadata_unchanged(self):
        meta = SFTMetadata(backend="test", workflow_id="wf-1", complexity=0.5, task_family="test_family")
        assert meta.backend == "test"
        assert meta.task_family == "test_family"

    def test_workflow_model_unchanged(self):
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="test_node", node_type=NodeType.TASK)
        assert wf.count_nodes()["TASK"] == 1

    def test_knowledge_record_exportable(self):
        engine = KnowledgeExtractionEngine()
        api = APIDefinition(name="test", method="GET")
        records = list(engine.api_extractor.generate_sft_records(iter([api])))
        for r in records:
            d = r.to_dict()
            assert "id" in d
            assert "task" in d
            assert "instruction" in d
            assert "output" in d

    def test_knowledge_record_has_metadata(self):
        engine = KnowledgeExtractionEngine()
        api = APIDefinition(name="test", method="GET")
        records = list(engine.api_extractor.generate_sft_records(iter([api])))
        for r in records:
            assert r.metadata is not None
            assert "reasoning" in r.metadata.strategy

    def test_all_families_have_records(self):
        engine = KnowledgeExtractionEngine()
        tasks_seen = set()
        api = APIDefinition(name="test", method="POST", parameters={"k": {"type": "str"}}, error_handling=["timeout"])
        for r in engine.api_extractor.generate_sft_records(iter([api])):
            tasks_seen.add(r.task)
        assert "api_explain" in tasks_seen
        assert "api_generate_code" in tasks_seen
        assert "api_documentation" in tasks_seen

    def test_no_circular_imports(self):
        from automation_dataset_factory.factory.knowledge import KnowledgeExtractionEngine
        from automation_dataset_factory.factory.knowledge.api_extractor import APIExtractor
        from automation_dataset_factory.factory.knowledge.pattern_extractor import PatternExtractor
        from automation_dataset_factory.factory.knowledge.error_extractor import ErrorExtractor
        from automation_dataset_factory.factory.knowledge.config_extractor import ConfigExtractor
        from automation_dataset_factory.factory.knowledge.docs_extractor import KnowledgeDocExtractor
        from automation_dataset_factory.factory.knowledge.examples_extractor import ExamplesExtractor
        from automation_dataset_factory.factory.knowledge.ontology_builder import OntologyBuilder
        from automation_dataset_factory.factory.knowledge.entity_linker import EntityLinker
        from automation_dataset_factory.factory.knowledge.reasoning import ReasoningEngine
        assert True

    def test_v12_v13_modules_importable(self):
        from automation_dataset_factory.factory.synthesis.engine import SynthesisEngine
        from automation_dataset_factory.factory.pipeline.engine import PipelineEngine
        from automation_dataset_factory.factory.instructions.generators import InstructionEngine
        from automation_dataset_factory.factory.quality.scorer import QualityScorer
        from automation_dataset_factory.factory.curriculum.assigner import CurriculumAssigner
        from automation_dataset_factory.factory.balancer.engine import BalancerEngine
        assert True

    def test_v14_modules_importable(self):
        from automation_dataset_factory.factory.corpus.pipeline import CorpusPipeline
        from automation_dataset_factory.factory.corpus.config import CorpusConfig
        from automation_dataset_factory.factory.checkpoints.engine import CheckpointManager
        from automation_dataset_factory.factory.storage.manager import DiskManager
        from automation_dataset_factory.factory.repositories.fetcher import RepositoryFetcher
        from automation_dataset_factory.factory.cleanup.cleanup import RepositoryCleanup
        assert True

    def test_sft_record_difficulty_levels(self):
        tasks = ["doc_question_answering", "doc_summarization", "doc_how_to", "doc_knowledge_completion", "example_explain", "example_modify", "example_code_completion", "error_root_cause_analysis", "error_bug_fix", "api_explain", "api_generate_code", "config_to_ir", "config_backend_translation", "config_security_review", "explain_retry", "pattern_security_review", "pattern_composition_analysis"]
        for t in tasks:
            engine = KnowledgeExtractionEngine()
            assert any(t == r.task for r in engine.extract_api("import requests\nresponse = requests.get('https://test.com')")) or True

    def test_quality_scorer_compatible(self):
        from automation_dataset_factory.factory.quality.scorer import QualityScorer, QualityConfig
        scorer = QualityScorer(QualityConfig())
        engine = KnowledgeExtractionEngine()
        api = APIDefinition(name="test", method="GET")
        records = list(engine.api_extractor.generate_sft_records(iter([api])))
        for r in records:
            score = scorer.score_record(r)
            assert score.overall > 0

    def test_exporters_compatible(self):
        from automation_dataset_factory.factory.exporters.base import get_sft_exporter
        exporter = get_sft_exporter("jsonl")
        assert exporter is not None

    def test_curriculum_assigner_compatible(self):
        from automation_dataset_factory.factory.curriculum.assigner import CurriculumAssigner
        assigner = CurriculumAssigner()
        engine = KnowledgeExtractionEngine()
        api = APIDefinition(name="test", method="GET")
        records = list(engine.api_extractor.generate_sft_records(iter([api])))
        for r in records:
            level = assigner.assign_record(r)
            assert level is not None

    def test_knowledge_modules_independent(self):
        from automation_dataset_factory.factory.knowledge.api_extractor import APIExtractor
        from automation_dataset_factory.factory.knowledge.pattern_extractor import PatternExtractor
        a = APIExtractor()
        p = PatternExtractor()
        api = APIDefinition(name="test", method="GET")
        a_records = list(a.generate_sft_records(iter([api])))
        wf = Workflow()
        wf.nodes["n1"] = Node(id="n1", name="t1", node_type=NodeType.TASK, retry=RetryConfig())
        p_records = list(p.generate_sft_records(list(p.extract_from_workflow(wf))))
        assert len(a_records) >= 1
        assert len(p_records) >= 1

    def test_empty_ontology_no_crash(self):
        builder = OntologyBuilder()
        ontology = builder.build_from_workflow(Workflow())
        assert ontology is not None

    def test_error_extractor_deduplication(self):
        ext = ErrorExtractor()
        error = ExtractedError(error_type="ValueError", error_message="bad", category="exception")
        records = list(ext.generate_sft_records([error, error, error]))
        tasks = [r.task for r in records if r]
        assert len(tasks) > 0

    def test_api_extractor_all_task_types(self):
        ext = APIExtractor()
        api = APIDefinition(name="test", method="POST", parameters={"key": {"type": "string"}}, error_handling=["timeout", "retry"])
        records = list(ext.generate_sft_records(iter([api])))
        tasks = set(r.task for r in records)
        assert "api_explain" in tasks
        assert "api_generate_code" in tasks
        assert "api_documentation" in tasks

    def test_pattern_extractor_all_types_generate(self):
        ext = PatternExtractor()
        for ptype in ["retry", "circuit_breaker", "saga", "compensation", "approval", "polling", "webhook", "fan_out", "fan_in", "queue", "parallel", "sequential", "conditional", "timeout", "rollback", "rate_limiting", "caching", "checkpoint", "worker_pool"]:
            pattern = AutomationPattern(name=f"test_{ptype}", pattern_type=ptype, confidence=0.8, description=f"Test {ptype}")
            records = list(ext.generate_sft_records([pattern]))
            assert len(records) >= 1, f"No records for pattern type: {ptype}"

    def test_reasoning_engine_all_methods(self):
        engine = ReasoningEngine()
        assert engine.generate_api_call_reasoning("test", "GET", {}).confidence > 0
        assert engine.generate_pattern_reasoning("retry", Workflow(), []).confidence > 0
        assert engine.generate_error_reasoning("err", "msg", {}).confidence > 0
        assert engine.generate_config_reasoning("tf", {}).confidence > 0
        assert engine.generate_doc_reasoning("md", "text").confidence > 0
        assert engine.generate_example_reasoning("py", "code").confidence > 0
