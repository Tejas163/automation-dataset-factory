import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automation_dataset_factory.factory.ontology import OntologyLoader, OntologyEntry, DomainOntology


def test_loader_creates_defaults():
    loader = OntologyLoader()
    loader.load_defaults()
    assert len(loader.domains) > 0
    assert "cloud_compute" in loader.domains


def test_get_domain():
    loader = OntologyLoader()
    loader.load_defaults()
    domain = loader.get_domain("cloud_compute")
    assert domain is not None
    assert len(domain.entries) > 0


def test_get_action():
    loader = OntologyLoader()
    loader.load_defaults()
    entry = loader.get_domain("cloud_compute").get_entry("provision_instance")
    assert entry is not None
    assert entry.action == "provision_instance"
    assert entry.description != ""


def test_get_all_domains():
    loader = OntologyLoader()
    loader.load_defaults()
    domains = loader.get_all_domains()
    assert len(domains) > 0


def test_get_all_actions():
    loader = OntologyLoader()
    loader.load_defaults()
    actions = loader.get_all_actions()
    assert len(actions) > 0
    assert "provision_instance" in actions


def test_search():
    loader = OntologyLoader()
    loader.load_defaults()
    results = loader.search("provision")
    assert len(results) >= 1


def test_random_action():
    loader = OntologyLoader()
    loader.load_defaults()
    action = loader.random_action()
    assert action is not None


def test_random_actions():
    loader = OntologyLoader()
    loader.load_defaults()
    actions = loader.random_actions(3)
    assert len(actions) == 3


def test_get_domain_for_action():
    loader = OntologyLoader()
    loader.load_defaults()
    domain = loader.get_domain_for_action("provision_instance")
    assert domain == "cloud_compute"


def test_ontology_entry():
    entry = OntologyEntry(action="test_action", domain="test", category="test_cat", description="A test entry")
    assert entry.action == "test_action"
    assert entry.domain == "test"


def test_domain_ontology():
    entries = {
        "act1": OntologyEntry(action="act1", domain="d", category="c"),
        "act2": OntologyEntry(action="act2", domain="d", category="c"),
    }
    domain = DomainOntology("test", entries)
    assert domain.get_actions() == ["act1", "act2"]
    assert domain.get_entry("act1") is not None
