# Security Policy

## Built-in Safety Boundaries
`alternatives` includes several safeguards for local AI workflows:
- **Project Mode Sandbox (`ProjectSandbox`):** filesystem inspection, edits, and tool commands are confined to the active session's authorized `project_root` via canonical `os.path.realpath` checks.
- **User Approval Gates:** `write_file`, `edit_file`, and `run_command` can require explicit interactive confirmation in the UI before executing, and pre-edit file snapshots support safe revert on Undo.
- **Web SSRF Guard:** private IP ranges, loopback addresses (`127.0.0.1`, `localhost`), and `.local` / `.internal` hostnames are blocked in Web Browser tools unless explicitly enabled in Settings.
- **Isolated Plugin Environments:** heavy Python runtimes (Text to Audio, Audio to Text, Interactive Browser) live in dedicated virtual environments separate from the desktop executable.

## Reporting a Vulnerability
If you discover a sandbox escape, command-execution bypass, SSRF issue, or other security vulnerability:
1. Please do **not** publish exploit details publicly before a fix is available.
2. Open a private security advisory on GitHub (under the repository **Security -> Advisories** tab) or contact the maintainers with clear reproduction steps.
