# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately through GitHub's private vulnerability reporting:
go to the [Security tab](https://github.com/skelf-labs/gpuabi/security) and choose
**Report a vulnerability**, or open <https://github.com/skelf-labs/gpuabi/security/advisories/new> directly.

Include what you found, the affected version or commit, and steps to reproduce it if you can.
We will acknowledge the report, keep you updated while we work on a fix, and credit you in the
advisory unless you ask us not to.

## Scope

gpuabi is pre-alpha and not meant for production use. Its model-file parsers
(`src/adapters/safetensors.cpp`, `src/adapters/tokenizer.cpp`) are not yet hardened
against malformed or hostile files: only load model files you trust. Known parser
robustness gaps are tracked as public issues.

## Supported versions

Security fixes go into the latest release and `main`.
