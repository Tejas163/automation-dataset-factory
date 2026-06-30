# Templates

Workflow template engine for instantiating concrete workflows from abstract plans. Manages a library of workflow templates organized by category, domain, and complexity level.

## Major Classes

- **TemplateEngine**: Main class that loads, selects, and instantiates workflow templates to produce concrete workflow IR
- **WorkflowTemplate**: Dataclass representing a template with ID, name, category, domain, node templates, edge templates, parameters, and metadata
- **TemplateCategory**: Enum defining 18 template categories (DATA_PIPELINE, WEB_SCRAPING, FILE_PROCESSING, API_INTEGRATION, EMAIL_AUTOMATION, REPORT_GENERATION, FORM_FILLING, DATA_EXTRACTION, DATA_ENTRY, NOTIFICATION, SCHEDULER, BACKUP, SYNC, MONITORING, TESTING, DEPLOYMENT, ALERTING, APPROVAL)
- **TemplateConfig**: Configuration for template selection strategy, parameter constraints, and instantiation options
- **TemplateSelector**: Utility for selecting templates matching domain/category/difficulty constraints

## Extension Points

- New template categories can be added by extending TemplateCategory
- Custom templates can be defined programmatically or loaded from YAML/JSON files
- Template instantiation parameters are extensible for domain-specific customization

## Design Notes

- Templates are parameterized with placeholder nodes and edges that are filled during instantiation
- Template selection can be random, domain-matched, category-matched, or diversity-optimized
- Instantiating a template produces a WorkflowPlan that feeds into the synthesis pipeline
- Template categories cover common RPA and automation patterns across domains
