# Security Policy

## Supported Versions

We provide security updates for the current major release and the preceding major release.

| Version | Supported |
|---------|-----------|
| 21.x    | Yes       |
| 20.x    | Yes       |
| < 20.x  | No        |

## Reporting a Vulnerability

If you discover a security vulnerability, please report it by emailing **security@tejas163.github**. Do not open a public GitHub issue.

We will acknowledge receipt within 48 hours and provide an initial assessment within 5 business days. We will keep you informed of the remediation timeline as the fix progresses.

Once a fix is released, we will disclose the vulnerability in the release notes. We ask that you refrain from public disclosure until we have had time to release a fix.

## Security Best Practices

- Pin dependencies to specific versions in production deployments.
- Run the tool in an isolated environment (container or virtual machine) when processing untrusted input.
- Review generated datasets before using them in training pipelines to ensure they meet your content safety requirements.
- Do not commit `.env` files, API keys, or credentials to the repository.

## Known Security Considerations

### Sensitive Data in Generated Datasets

The generated workflows may include placeholder values (usernames, passwords, API keys, IP addresses) as part of realistic automation scenarios. These are synthetic placeholders and not real credentials, but you should review generated data before using it in production pipelines.

### API Keys

When using backends that require API access (e.g., LangGraph, Temporal, CrewAI), API keys should be provided via environment variables or secure configuration, never hardcoded in source files or configuration committed to the repository.

### Supply Chain

All dependencies are pinned in `uv.lock`. Review dependency updates for breaking changes or known vulnerabilities. Dependabot is enabled on this repository to automate dependency scanning.
