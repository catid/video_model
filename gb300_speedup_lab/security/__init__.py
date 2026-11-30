"""Supply-chain security verification and hardening tools for gb300_speedup_lab."""

from .verify_deps_integrity import (
    Finding,
    SiteDirAuditResult,
    StartupHookAuditResult,
    VerificationReport,
    audit_startup_hooks,
    check_runtime_env_hygiene,
    discover_active_site_dirs,
    generate_env_manifest,
    generate_locked_requirements,
    scan_paths,
    scan_python_source,
    scan_shell_source,
    verify_against_manifest,
    verify_site_dir_records,
)

__all__ = [
    "Finding",
    "SiteDirAuditResult",
    "StartupHookAuditResult",
    "VerificationReport",
    "audit_startup_hooks",
    "check_runtime_env_hygiene",
    "discover_active_site_dirs",
    "generate_env_manifest",
    "generate_locked_requirements",
    "scan_paths",
    "scan_python_source",
    "scan_shell_source",
    "verify_against_manifest",
    "verify_site_dir_records",
]
