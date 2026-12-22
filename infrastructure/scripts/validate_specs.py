#!/usr/bin/env python3
"""Validate frozen GPUmesh (v1.2-frozen) specifications and contracts.

Stdlib-only Python 3.12 script rooted relative to the repository root.
Prints PASS/FAIL per check and exits 0 if all checks pass, 1 otherwise.
"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def strip_c_style_comments(text: str) -> str:
    """Remove // and /* ... */ comments while preserving newlines."""
    without_block = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", without_block)


def check_proto() -> tuple[bool, list[str]]:
    path = REPO_ROOT / "shared" / "protobuf" / "gpumesh_control.proto"
    errors: list[str] = []
    if not path.is_file():
        return False, [f"Missing file: {path.relative_to(REPO_ROOT)}"]

    raw = path.read_text(encoding="utf-8")
    code = strip_c_style_comments(raw)

    required_rpcs = [
        "RegisterWorker",
        "WorkerHeartbeat",
        "ReportCapabilities",
        "RegisterModel",
        "ReportArtifactAvailability",
        "SubmitJob",
        "AllocateSession",
        "AssignPipeline",
        "CancelSession",
        "ReportWorkerFailure",
        "ReportExecutionStatus",
        "EvictSession",
    ]
    for rpc in required_rpcs:
        if not re.search(rf"\brpc\s+{re.escape(rpc)}\s*\(", code):
            errors.append(f"Missing RPC: {rpc}")

    required_enums = [
        "StageRole",
        "WorkerState",
        "SessionState",
        "ArtifactState",
        "ExecutionStatus",
    ]
    for enum_name in required_enums:
        if not re.search(rf"\benum\s+{re.escape(enum_name)}\b", code):
            errors.append(f"Missing enum: {enum_name}")

    for msg_name in ("SamplingConfig", "StopConfig"):
        if not re.search(rf"\bmessage\s+{re.escape(msg_name)}\b", code):
            errors.append(f"Missing message: {msg_name}")

    if not re.search(r"\bint32\s+eos_token_ids\b", code):
        errors.append("Missing int32 field: eos_token_ids")

    for forbidden in ("kv_cache_data", "activation_tensor"):
        if re.search(rf"\b{re.escape(forbidden)}\b", code):
            errors.append(f"Forbidden tensor field found in proto: {forbidden}")

    return not errors, errors


def check_manifest_schema() -> tuple[bool, list[str]]:
    path = REPO_ROOT / "shared" / "schemas" / "manifest.schema.json"
    errors: list[str] = []
    if not path.is_file():
        return False, [f"Missing file: {path.relative_to(REPO_ROOT)}"]

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, [f"Invalid JSON: {exc}"]

    if not isinstance(data, dict):
        return False, ["Schema root must be a JSON object"]

    required_fields = [
        "model_id",
        "architecture",
        "format",
        "version",
        "tied_embeddings",
        "artifact",
        "global_tensors",
        "tensors",
        "layers",
    ]
    declared_required = data.get("required")
    if not isinstance(declared_required, list):
        errors.append("Missing or non-list top-level 'required' array")
        return False, errors

    declared_set = set(declared_required)
    for field in required_fields:
        if field not in declared_set:
            errors.append(f"Missing required schema property: {field}")

    return not errors, errors


def _validate_wire_constants(label: str, text: str) -> list[str]:
    errors: list[str] = []

    if not re.search(r"\b0x47504D53(?:[uUlL]+)?\b", text, flags=re.IGNORECASE):
        errors.append(f"{label}: missing magic constant 0x47504D53")

    if not re.search(r"(?<!\d)54(?:[uUlL]+)?(?!\d)", text):
        errors.append(f"{label}: missing header size constant 54")

    if not re.search(r"(?i)version\D{0,40}(?<!\d)1(?:[uUlL]+)?(?!\d)", text):
        errors.append(f"{label}: missing protocol version 1")

    for dtype in ("FP32", "FP16", "BF16", "INT32"):
        if not re.search(rf"\b{re.escape(dtype)}\b", text):
            errors.append(f"{label}: missing data type {dtype}")

    msg_types = [
        "ACTIVATION_DATA",
        "TOKEN_ID",
        "PREFILL_COMPLETE",
        "DECODE_COMPLETE",
        "SESSION_ERROR",
        "HEARTBEAT",
        "CANCEL",
        "TRANSFER_ACK",
    ]
    for msg in msg_types:
        if not re.search(rf"\b{re.escape(msg)}\b", text):
            errors.append(f"{label}: missing message type {msg}")

    if not re.search(r"\bsequence_pos\b", text):
        errors.append(f"{label}: missing field sequence_pos")

    return errors


def check_wire_protocol_and_docs() -> tuple[bool, list[str]]:
    include_dir = REPO_ROOT / "compute-engine" / "core" / "include" / "gpumesh"
    header_path = include_dir / "wire_protocol.hpp"
    types_path = include_dir / "types.hpp"
    doc_path = REPO_ROOT / "docs" / "api" / "PROTOCOLS.md"
    errors: list[str] = []

    if not header_path.is_file():
        errors.append(f"Missing file: {header_path.relative_to(REPO_ROOT)}")
    else:
        header_code = strip_c_style_comments(header_path.read_text(encoding="utf-8"))
        if types_path.is_file():
            header_code += "\n" + strip_c_style_comments(types_path.read_text(encoding="utf-8"))
        label = (
            f"{header_path.relative_to(REPO_ROOT)} + {types_path.relative_to(REPO_ROOT)}"
            if types_path.is_file()
            else str(header_path.relative_to(REPO_ROOT))
        )
        errors.extend(_validate_wire_constants(label, header_code))

    if not doc_path.is_file():
        errors.append(f"Missing file: {doc_path.relative_to(REPO_ROOT)}")
    else:
        doc_text = doc_path.read_text(encoding="utf-8")
        errors.extend(_validate_wire_constants(str(doc_path.relative_to(REPO_ROOT)), doc_text))

    return not errors, errors


def check_pom_xml() -> tuple[bool, list[str]]:
    path = REPO_ROOT / "backend" / "gpumesh-server" / "pom.xml"
    if not path.is_file():
        return False, [f"Missing file: {path.relative_to(REPO_ROOT)}"]

    try:
        ET.parse(path)
    except ET.ParseError as exc:
        return False, [f"Invalid XML: {exc}"]

    return True, []


def check_compute_backend_hpp() -> tuple[bool, list[str]]:
    path = REPO_ROOT / "compute-engine" / "core" / "include" / "gpumesh" / "compute_backend.hpp"
    errors: list[str] = []
    if not path.is_file():
        return False, [f"Missing file: {path.relative_to(REPO_ROOT)}"]

    code = strip_c_style_comments(path.read_text(encoding="utf-8"))
    if not re.search(r"\bclass\s+IComputeBackend\b|\bstruct\s+IComputeBackend\b", code):
        errors.append("Missing IComputeBackend declaration")

    methods = [
        "initialize",
        "load_model_shard",
        "allocate_kv_cache",
        "run_prefill",
        "run_decode_step",
        "evict_session",
    ]
    for method in methods:
        if not re.search(rf"\b{re.escape(method)}\s*\(", code):
            errors.append(f"Missing IComputeBackend method: {method}")

    return not errors, errors


def main() -> int:
    checks = [
        ("1. Control-plane protobuf (gpumesh_control.proto)", check_proto),
        ("2. Manifest JSON schema (manifest.schema.json)", check_manifest_schema),
        ("3. Wire protocol constants (wire_protocol.hpp & PROTOCOLS.md)", check_wire_protocol_and_docs),
        ("4. Server Maven POM XML (pom.xml)", check_pom_xml),
        ("5. Compute backend interface (compute_backend.hpp)", check_compute_backend_hpp),
    ]

    print(f"GPUmesh Spec Validator — repo root: {REPO_ROOT}")
    all_passed = True
    for name, fn in checks:
        passed, errors = fn()
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")
        for err in errors:
            print(f"       - {err}")
        if not passed:
            all_passed = False

    print()
    print("Result:", "ALL CHECKS PASSED" if all_passed else "VALIDATION FAILED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
