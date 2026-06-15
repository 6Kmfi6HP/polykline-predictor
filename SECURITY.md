# Security Policy

## Supported versions

The `main` branch is the only currently supported development line.

## Reporting a vulnerability

Please do not open a public issue for vulnerabilities involving credential exposure, unsafe trading behavior, command injection, or dependency compromise. Report privately to the maintainers first.

When reporting, include:

- A concise description of the issue.
- Steps to reproduce.
- Impact assessment.
- Suggested mitigation, if available.

## Secret handling

- Never commit `.env`, API keys, wallet keys, exchange keys, Polymarket private keys, model artifacts containing private data, or production databases.
- The default project configuration uses public market data endpoints only.
- This repository is research software. Review all code before connecting real credentials or trading infrastructure.
