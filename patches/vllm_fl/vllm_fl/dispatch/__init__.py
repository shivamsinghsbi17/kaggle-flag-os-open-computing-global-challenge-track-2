# Copyright (c) 2026 BAAI. All rights reserved.

"""
Dispatch mechanism for vllm-plugin-FL.

This module provides a flexible operator dispatch system that allows
selecting between different backend implementations (FlagGems, PyTorch, etc.)
based on availability and policy configuration.

Usage:
    from vllm_fl.dispatch import get_default_manager, call_op

    # Call an operator through the dispatch system
    result = call_op("silu_and_mul", x)

    # Or use the manager directly
    manager = get_default_manager()
    fn = manager.resolve("rms_norm")
    result = fn(x, residual, weight, epsilon)

Environment Variables:
    VLLM_FL_CONFIG: Path to YAML configuration file (highest priority, overrides env vars)
    VLLM_FL_PREFER: Preferred backend ("flagos", "vendor", "reference")
    VLLM_FL_STRICT: Strict mode: "1" = fail immediately on error (no fallback), "0" = try fallback (default)
    VLLM_FL_DENY_VENDORS: Comma-separated list of denied vendors
    VLLM_FL_ALLOW_VENDORS: Comma-separated list of allowed vendors
    VLLM_FL_PER_OP: Per-operator order (format: op1=a|b|c;op2=x|y)
    VLLM_FL_PLUGIN_MODULES: Comma-separated list of plugin modules to load
    VLLM_FL_LOG_LEVEL: Log level for dispatch module (DEBUG, INFO, WARNING, ERROR)
    VLLM_FL_DISPATCH_DEBUG: Enable debug printing ("1" or "0", default: "0")
        When enabled, prints:
        - Detailed list of registered operators and implementations at initialization
        - Selected backend for each operator call

Configuration File (YAML):
    When VLLM_FL_CONFIG is set, the dispatch system loads configuration from the
    specified YAML file. Example:

        # vllm_fl_dispatch.yaml

        # Preferred backend type: flagos, vendor, or reference
        prefer: vendor

        # Strict mode:
        #   true  = fail immediately on error, no fallback
        #   false = try next backend on failure (default)
        strict: true

        # Vendor whitelist (optional)
        allow_vendors:
          - cuda

        # Vendor blacklist (optional)
        deny_vendors:
          - ascend

        # Per-operator backend selection order (optional)
        # Only the backends listed will be tried, in the specified order.
        # If you only list 2 options, only those 2 will be attempted.
        #
        # Supported tokens:
        #   - flagos        : FlagOS default implementation
        #   - reference     : PyTorch reference implementation
        #   - vendor        : Any available vendor backend (auto-detect)
        #   - vendor:cuda   : Only CUDA vendor backend
        #   - vendor:ascend : Only Ascend vendor backend
        op_backends:
          rms_norm:
            - vendor        # Try any available vendor first
            - flagos        # Then try flagos
            # reference not listed, so it won't be used

          silu_and_mul:
            - vendor:cuda   # Only try CUDA, not other vendors
            - flagos
            - reference
"""

import os

from .types import OpImpl, BackendImplKind, BackendPriority, match_token
from .registry import OpRegistry, OpRegistrySnapshot
from .policy import (
    SelectionPolicy,
    PolicyManager,
    get_policy,
    get_policy_epoch,
    set_global_policy,
    reset_global_policy,
    policy_context,
    policy_from_config,
    with_strict_mode,
    with_preference,
    with_allowed_vendors,
    with_denied_vendors,
    PREFER_DEFAULT,
    PREFER_VENDOR,
    PREFER_REFERENCE,
)
from .manager import OpManager, get_default_manager, reset_default_manager
from .ops import VLLMFLBackendBase
from .discovery import (
    discover_plugins,
    get_discovered_plugins,
    clear_discovered_plugins,
    PLUGIN_GROUP,
    PLUGIN_MODULES_ENV,
)
from .logger_manager import get_logger, set_log_level
from .io_dumper import (
    enable_io_dump,
    disable_io_dump,
    io_dump_step,
    is_dump_enabled,
)
from .io_common import list_model_layers, register_tensor_stat, tensor_stats


def call_op(op_name: str, *args, **kwargs):
    """
    Convenience function to call an operator through the default manager.

    Args:
        op_name: Name of the operator
        *args, **kwargs: Arguments passed to the operator

    Returns:
        Result from the operator implementation
    """
    return get_default_manager().call(op_name, *args, **kwargs)


def resolve_op(op_name: str):
    """
    Convenience function to resolve an operator through the default manager.

    Args:
        op_name: Name of the operator

    Returns:
        Callable implementation function
    """
    return get_default_manager().resolve(op_name)


from . import io_dumper as _io_dumper
from . import types as _types_mod

# Fast-path opt-out: set VLLM_FL_OP_FAST_PATH=0 to disable per-op fn caching
# in hot OOT layers and route every call back through OpManager.call.
_OP_FAST_PATH_ENABLED = os.environ.get("VLLM_FL_OP_FAST_PATH", "1") == "1"


class CachedOp:
    """Resolve an op once at the call site and refresh on policy/epoch changes.

    Hot layer paths call the resolved implementation directly in 1 integer epoch
    check without repeated singleton/policy/dump lookups, while preserving exact
    fallback and IO-dump behavior when policies change or dumping is active.
    """

    __slots__ = (
        "_op_name",
        "_impl",
        "_fn",
        "_use_manager_call",
        "_dispatch_epoch",
    )

    def __init__(self, op_name: str) -> None:
        self._op_name = op_name
        self._impl = None
        self._fn = None
        self._use_manager_call = False
        self._dispatch_epoch = -1

    def _refresh_or_slow(self, *args, **kwargs):
        mgr = get_default_manager()
        if not _OP_FAST_PATH_ENABLED or _io_dumper._enabled:
            return mgr.call(self._op_name, *args, **kwargs)

        impl = mgr._resolve_impl(self._op_name)
        mgr._record_first_use(self._op_name, impl)
        self._impl = impl
        self._fn = impl.fn
        self._use_manager_call = False
        self._dispatch_epoch = _types_mod._DISPATCH_EPOCH
        try:
            return impl.fn(*args, **kwargs)
        except Exception:
            return self._handle_exception(mgr, impl, *args, **kwargs)

    def _handle_exception(self, mgr, impl, *args, **kwargs):
        self._impl = None
        self._fn = None
        self._dispatch_epoch = -1
        if get_policy().strict:
            raise
        mgr._mark_failed_impl(self._op_name, impl.impl_id)
        self._use_manager_call = True
        return mgr.call(self._op_name, *args, **kwargs)

    def __call__(self, *args, **kwargs):
        fn = self._fn
        if (
            fn is not None
            and self._dispatch_epoch == _types_mod._DISPATCH_EPOCH
            and _OP_FAST_PATH_ENABLED
            and not _io_dumper._enabled
        ):
            try:
                return fn(*args, **kwargs)
            except Exception:
                return self._handle_exception(
                    get_default_manager(), self._impl, *args, **kwargs
                )

        if self._use_manager_call and self._dispatch_epoch == _types_mod._DISPATCH_EPOCH:
            return get_default_manager().call(self._op_name, *args, **kwargs)

        return self._refresh_or_slow(*args, **kwargs)


__all__ = [
    # Types
    "OpImpl",
    "BackendImplKind",
    "BackendPriority",
    "match_token",
    # Registry
    "OpRegistry",
    "OpRegistrySnapshot",
    # Policy
    "SelectionPolicy",
    "PolicyManager",
    "get_policy",
    "get_policy_epoch",
    "set_global_policy",
    "reset_global_policy",
    "policy_context",
    "policy_from_config",
    "with_strict_mode",
    "with_preference",
    "with_allowed_vendors",
    "with_denied_vendors",
    "PREFER_DEFAULT",
    "PREFER_VENDOR",
    "PREFER_REFERENCE",
    # Manager
    "OpManager",
    "get_default_manager",
    "reset_default_manager",
    # Backend base
    "VLLMFLBackendBase",
    # Plugin discovery
    "discover_plugins",
    "get_discovered_plugins",
    "clear_discovered_plugins",
    "PLUGIN_GROUP",
    "PLUGIN_MODULES_ENV",
    # Logging
    "get_logger",
    "set_log_level",
    # IO Dump
    "enable_io_dump",
    "disable_io_dump",
    "io_dump_step",
    "list_model_layers",
    "register_tensor_stat",
    "tensor_stats",
    # Convenience functions
    "call_op",
    "resolve_op",
    "CachedOp",
]
