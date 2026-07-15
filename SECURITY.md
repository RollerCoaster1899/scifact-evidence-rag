# Security Policy

## Supported Versions

This project is a benchmark implementation. Only the latest commit on the
main branch is supported for security patches.

## Reporting a Vulnerability

This is a research benchmark repository. It does not run a server, process
external input, or handle authentication. If you discover a vulnerability
in the dependency chain, please report it to the repository maintainer
via a GitHub issue with the `security` label.

## Known Security Posture

- No secrets or credentials are stored in the repository.
- All data is downloaded from a public, read-only archive.
- The package does not accept or process user-provided data at runtime
  except through the documented CLI arguments.
- No network requests are made during evaluation beyond the initial
  data download.
- Dependencies are pinned to specific compatible versions.

## Dependency Scanning

Dependencies should be reviewed periodically via the lock file. Use
`uv audit` or `pip-audit` to check for known vulnerabilities before
deployment.
