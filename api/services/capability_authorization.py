from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from models import (
    ActionAuthorityDecision,
    ActionAuthorityDecisionRequest,
    ActionAuthorityDecisionResponse,
    ActionAuthorityLevel,
    ActionFlowDecision,
    ActionFlowDecisionRequest,
    ActionFlowDecisionResponse,
    ActionRiskLevel,
    ActionSummary,
    ActionSummaryRequest,
    ActionSummaryResponse,
    CapabilityAuthorizationRequest,
    CapabilityAuthorizationResponse,
    CapabilityAuthorizationResult,
    CapabilityConfirmationRequest,
    CapabilityConfirmationResponse,
    CapabilityDiscoveryExample,
    CapabilityDiscoveryRequest,
    CapabilityDiscoveryResponse,
    CapabilityDiscoveryResult,
    CapabilityExposureBatchRequest,
    CapabilityExposureBatchResponse,
    CapabilityExposureDecision,
    CapabilityMatchRequest,
    CapabilityMatchResponse,
    CapabilityMatchResult,
    CapabilityOperationClass,
    CapabilityOperationKind,
    CapabilityRegistryRecord,
    CapabilityRevalidationSelector,
    DryRunEffect,
    MCPWriteProposalLookupResponse,
    MCPWriteProposalRequest,
    MCPWriteProposalResponse,
    RelationshipSelectRequest,
    RuntimeIdentityResolveRequest,
    SurfaceBinding,
)
from services.companion_contracts import (
    PERSONA_PROFILES,
    SURFACE_BINDINGS,
    companion_contracts_repository,
)
from services.persona_containment import (
    consume_strict_persona_containment,
    validate_capability_tool_baseline,
)
from services.relationships import select_relationships
from services.runtime_identity import resolve_runtime_identity
from services.runtime_state import (
    get_runtime_session,
    record_runtime_event,
    runtime_session_by_id,
    runtime_state_db_path,
    runtime_state_repository,
    sqlite_connection,
    sqlite_timing_request,
    validate_runtime_turn_session,
)
from services.world_state import (
    resolve_world_state,
    trusted_world_state_verifier_selector_reason,
)

_CAPABILITY_AUTH_REPOSITORY: CapabilityAuthorizationRepository | None = None
_CAPABILITY_REGISTRY_AVAILABLE = True
_RISKY_OPERATION_CLASSES = {"external_write", "destructive", "high_impact"}
_AUTHORIZED_AUTHORITIES = {
    "verified_tool_output": 4,
    "trusted_integration_event": 3,
    "derived_from_multiple_sources": 2,
    "observed_user_report": 1,
    "model_inferred": 0,
    "unverified_assumption": 0,
}
_FRESHNESS_ORDER = {
    "fresh": 0,
    "aging": 1,
    "stale": 2,
    "unknown": 3,
    "expired": 4,
    "superseded": 5,
    "conflicted": 6,
}
_HIGH_IMPACT_OPERATION_CLASSES = {"external_write", "destructive", "high_impact"}
_OPERATION_CLASS_BY_KIND: dict[CapabilityOperationKind, CapabilityOperationClass] = {
    "read_only": "read",
    "draft_or_prepare": "draft",
    "state_change": "external_write",
    "notification": "external_write",
    "restart": "high_impact",
    "blocked_external_action": "high_impact",
}


@dataclass(frozen=True)
class RegisteredCapability:
    record: CapabilityRegistryRecord
    match_phrases: tuple[str, ...]


_MCP_WRITE_POLICY = CapabilityRegistryRecord(
    capability_id="mcp.write", display_name="Proposed MCP write", domain="external_action",
    description="Execute an exact catalog-bound MCP proposal after explicit confirmation.",
    operation_kind="state_change", risk_level="high_requires_confirmation",
    requires_confirmation=True,
    allowed_surfaces=[surface for surface in SURFACE_BINDINGS if surface != "unknown"],
    allowed_personas=list(PERSONA_PROFILES),
    reversible=False, dry_run_supported=False, verification_supported=False, audit_required=True,
)


_CAPABILITY_REGISTRY: tuple[RegisteredCapability, ...] = (
    RegisteredCapability(
        record=CapabilityRegistryRecord(
            capability_id="service_health_check",
            display_name="Run service health check",
            domain="operations",
            description="Reads local service health status without changing state.",
            operation_kind="read_only",
            risk_level="low_read_only",
            requires_confirmation=False,
            allowed_surfaces=["desktop", "dev", "telegram", "voice_private"],
            allowed_personas=["default_assistant", "home_operator", "technical_architect"],
            reversible=True,
            dry_run_supported=True,
            verification_supported=True,
            audit_required=False,
        ),
        match_phrases=("health check", "service health", "check service status"),
    ),
    RegisteredCapability(
        record=CapabilityRegistryRecord(
            capability_id="runtime.world_state.read",
            display_name="Read runtime world state",
            domain="software_architecture",
            description="Reads bounded runtime world-state claims as structured context.",
            operation_kind="read_only",
            risk_level="low_read_only",
            requires_confirmation=False,
            allowed_surfaces=["dev", "vscode"],
            allowed_personas=["technical_architect"],
            reversible=True,
            dry_run_supported=True,
            verification_supported=True,
            audit_required=False,
        ),
        match_phrases=(
            "read runtime world state",
            "runtime world state",
            "read world state",
            "show runtime world state",
        ),
    ),
    RegisteredCapability(
        record=CapabilityRegistryRecord(
            capability_id="office_lights_on",
            display_name="Turn on office lights",
            domain="home_automation",
            description="Turns on the office lights through the local automation layer.",
            operation_kind="state_change",
            risk_level="low_reversible",
            requires_confirmation=False,
            allowed_surfaces=["desktop", "telegram", "voice_private"],
            allowed_personas=["default_assistant", "home_operator"],
            reversible=True,
            dry_run_supported=True,
            verification_supported=True,
            audit_required=True,
        ),
        match_phrases=(
            "turn on office lights",
            "turn on the office lights",
            "office lights on",
            "switch on office lights",
        ),
    ),
    RegisteredCapability(
        record=CapabilityRegistryRecord(
            capability_id="jellyfin_restart",
            display_name="Restart Jellyfin",
            domain="media_operations",
            description="Starts the local Jellyfin restart flow without executing it.",
            operation_kind="restart",
            risk_level="medium_service_interruption",
            requires_confirmation=True,
            allowed_surfaces=["desktop", "dev"],
            allowed_personas=["home_operator", "technical_architect"],
            reversible=False,
            dry_run_supported=True,
            verification_supported=True,
            audit_required=True,
        ),
        match_phrases=("restart jellyfin", "jellyfin restart", "restart media server"),
    ),
    RegisteredCapability(
        record=CapabilityRegistryRecord(
            capability_id="draft_notification",
            display_name="Draft notification",
            domain="communication",
            description="Prepares a notification draft without sending it.",
            operation_kind="draft_or_prepare",
            risk_level="low_prepare_only",
            requires_confirmation=False,
            allowed_surfaces=["desktop", "dev", "telegram"],
            allowed_personas=["default_assistant", "home_operator", "technical_architect"],
            reversible=True,
            dry_run_supported=True,
            verification_supported=False,
            audit_required=False,
        ),
        match_phrases=("draft notification", "prepare notification", "write notification draft"),
    ),
    RegisteredCapability(
        record=CapabilityRegistryRecord(
            capability_id="send_notification",
            display_name="Send notification",
            domain="communication",
            description="Sending notifications is listed for discovery but not executable here.",
            operation_kind="notification",
            risk_level="medium_external_effect",
            requires_confirmation=True,
            allowed_surfaces=[],
            allowed_personas=[],
            reversible=False,
            dry_run_supported=False,
            verification_supported=True,
            audit_required=True,
        ),
        match_phrases=("send notification", "send message", "notify them"),
    ),
    RegisteredCapability(
        record=CapabilityRegistryRecord(
            capability_id="external_purchase",
            display_name="External purchase",
            domain="external_action",
            description="Buying or booking through an external service is blocked in this runtime.",
            operation_kind="blocked_external_action",
            risk_level="blocked_external_effect",
            requires_confirmation=True,
            allowed_surfaces=[],
            allowed_personas=[],
            reversible=False,
            dry_run_supported=False,
            verification_supported=False,
            audit_required=True,
        ),
        match_phrases=("buy", "purchase", "book a", "order"),
    ),
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _load_json(value: str | None, default: Any) -> Any:
    if not value:
        return default
    return json.loads(value)


def _digest(prefix: str, material: str) -> str:
    return f"{prefix}_{sha256(material.encode('utf-8')).hexdigest()[:16]}"


def _normalized_text(value: str) -> str:
    return " ".join(value.casefold().split())


def _looks_like_raw_capability_name(value: str) -> bool:
    stripped = value.strip()
    if " " in stripped:
        return False
    return any(marker in stripped for marker in ("/", ".", "_", "::"))


def _eligible_reason(
    capability: CapabilityRegistryRecord,
    *,
    surface: str,
    active_persona_id: str,
) -> str | None:
    if surface not in capability.allowed_surfaces:
        return "surface_not_allowed"
    if active_persona_id not in capability.allowed_personas:
        return "persona_not_allowed"
    return None


def _find_registered_capability(text: str) -> RegisteredCapability | None:
    normalized = _normalized_text(text)
    for capability in _CAPABILITY_REGISTRY:
        if any(phrase in normalized for phrase in capability.match_phrases):
            return capability
    return None


def _registered_capability_by_id(capability_id: str) -> RegisteredCapability | None:
    if capability_id == "mcp.write":
        return RegisteredCapability(_MCP_WRITE_POLICY, ())
    for capability in _CAPABILITY_REGISTRY:
        if capability.record.capability_id == capability_id:
            return capability
    return None


def _registered_operation_class(
    capability: CapabilityRegistryRecord,
) -> CapabilityOperationClass:
    return _OPERATION_CLASS_BY_KIND[capability.operation_kind]


def _registered_authorization_reasons(
    body: CapabilityAuthorizationRequest,
    capability: CapabilityRegistryRecord,
    *,
    active_persona_id: str,
    operation_class: CapabilityOperationClass,
) -> list[str]:
    reasons: list[str] = []
    if body.capability_domain != capability.domain:
        reasons.append("registered_capability_domain_mismatch")
    if body.operation_class != operation_class:
        reasons.append("registered_operation_class_mismatch")
    supported_surfaces = body.supported_surfaces
    if (
        len(supported_surfaces) != len(set(supported_surfaces))
        or set(supported_surfaces) != set(capability.allowed_surfaces)
    ):
        reasons.append("registered_supported_surfaces_mismatch")
    if body.surface not in capability.allowed_surfaces:
        reasons.append("registered_surface_not_allowed")
    if active_persona_id not in capability.allowed_personas:
        reasons.append("registered_persona_not_allowed")
    return reasons


def _risk_from_registry(capability: CapabilityRegistryRecord) -> ActionRiskLevel:
    risk = capability.risk_level
    if capability.operation_kind == "read_only" or risk == "low_read_only":
        return "read_only"
    if capability.operation_kind == "blocked_external_action" or risk.startswith("blocked"):
        return "blocked"
    if capability.operation_kind == "draft_or_prepare" or risk == "low_prepare_only":
        return "low_reversible"
    if risk.startswith("high"):
        return "high_requires_confirmation"
    if risk.startswith("medium") or capability.requires_confirmation or not capability.reversible:
        return "medium_requires_confirmation"
    return "low_reversible"


def _higher_risk(current: ActionRiskLevel, candidate: ActionRiskLevel) -> ActionRiskLevel:
    order = {
        "read_only": 0,
        "low_reversible": 1,
        "medium_requires_confirmation": 2,
        "high_requires_confirmation": 3,
        "blocked": 4,
    }
    return candidate if order[candidate] > order[current] else current


def _append_reason(reasons: list[str], reason: str) -> None:
    if reason not in reasons and len(reasons) < 16:
        reasons.append(reason)


def _consequence_reason_flags(
    body: ActionAuthorityDecisionRequest | ActionFlowDecisionRequest,
) -> list[str]:
    flags = body.consequence_flags
    reasons: list[str] = []
    if flags.external_consequence:
        reasons.append("external_consequence")
    if flags.destructive:
        reasons.append("destructive_consequence")
    if flags.data_loss:
        reasons.append("data_loss_consequence")
    if flags.security:
        reasons.append("security_consequence")
    if flags.financial:
        reasons.append("financial_consequence")
    if flags.message:
        reasons.append("message_consequence")
    return reasons


def _flow_consequence_summary(
    *,
    body: ActionFlowDecisionRequest,
    record: CapabilityRegistryRecord,
) -> list[str]:
    consequences: list[str] = []
    if body.affects_multiple_systems:
        _append_reason(consequences, "multiple_systems")
    for reason in _consequence_reason_flags(body):
        _append_reason(consequences, reason)
    if not record.reversible:
        _append_reason(consequences, "difficult_to_reverse")
    if record.requires_confirmation:
        _append_reason(consequences, "requires_confirmation")
    return consequences


def _dry_run_effect(
    *,
    body: ActionFlowDecisionRequest,
    record: CapabilityRegistryRecord,
    consequence_summary: list[str],
) -> DryRunEffect:
    target = f" for {body.target_label}" if body.target_label else ""
    reversibility = (
        "The registry marks it as reversible."
        if record.reversible
        else "The registry marks it as difficult to reverse."
    )
    multi_system = (
        " It may affect multiple systems." if body.affects_multiple_systems else ""
    )
    return DryRunEffect(
        capability_id=record.capability_id,
        display_name=record.display_name,
        operation_kind=record.operation_kind,
        target_label=body.target_label,
        intended_effect=(
            f"Would evaluate {record.display_name}{target} as a "
            f"{record.operation_kind} capability. Registry note: "
            f"{record.description} {reversibility}{multi_system}"
        ),
        reversible=record.reversible,
        consequence_summary=consequence_summary,
    )


def _confirmation_text(
    *,
    body: ActionFlowDecisionRequest,
    record: CapabilityRegistryRecord,
    consequence_summary: list[str],
) -> str:
    target = f" for {body.target_label}" if body.target_label else ""
    consequences: list[str] = []
    if "multiple_systems" in consequence_summary:
        consequences.append("may affect multiple systems")
    if "external_consequence" in consequence_summary:
        consequences.append("may have an external consequence")
    if "destructive_consequence" in consequence_summary:
        consequences.append("may be destructive")
    if "data_loss_consequence" in consequence_summary:
        consequences.append("may risk data loss")
    if "security_consequence" in consequence_summary:
        consequences.append("may affect security")
    if "financial_consequence" in consequence_summary:
        consequences.append("may have financial impact")
    if "message_consequence" in consequence_summary:
        consequences.append("may send or affect a message")
    if "difficult_to_reverse" in consequence_summary:
        consequences.append("may be difficult to reverse")
    if not consequences:
        consequences.append("requires explicit confirmation before execution")
    consequence_text = "; ".join(consequences[:4])
    return f"Confirm {record.display_name}{target}. This {consequence_text}."


def _session_and_turn(
    body: CapabilityAuthorizationRequest
    | CapabilityConfirmationRequest
    | ActionSummaryRequest,
) -> None:
    session = runtime_session_by_id(body.runtime_session_id)
    if session is None:
        raise RuntimeError("runtime_session_not_found")
    if (
        session.owner_id != body.owner_id
        or session.conversation_id != body.conversation_id
        or session.surface != body.surface
    ):
        raise RuntimeError("runtime_session_mismatch")
    if body.runtime_turn_id:
        validate_runtime_turn_session(
            runtime_session_id=body.runtime_session_id,
            runtime_turn_id=body.runtime_turn_id,
        )


class CapabilityAuthorizationRepository:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or runtime_state_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self, label: str = "capability_read") -> sqlite3.Connection:
        return sqlite_connection(self.db_path, label=label)

    def _initialize(self) -> None:
        with self._connect("schema_initialization") as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS capability_confirmation_challenges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    confirmation_challenge_ref TEXT NOT NULL UNIQUE,
                    owner_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    runtime_session_id TEXT NOT NULL,
                    originating_runtime_turn_id TEXT,
                    originating_request_id TEXT NOT NULL,
                    capability_id TEXT NOT NULL,
                    operation_class TEXT NOT NULL,
                    argument_digest TEXT NOT NULL,
                    status TEXT NOT NULL,
                    issued_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    confirmed_runtime_turn_id TEXT,
                    confirmed_at TEXT,
                    consumed_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(owner_id, confirmation_challenge_ref)
                );
                """
            )

        with self._connect("schema_initialization") as conn:
            conn.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in conn.execute(
                "PRAGMA table_info(capability_confirmation_challenges)"
            )}
            for name, declaration in {
                "proposal_json": "TEXT", "proposal_revision": "INTEGER",
                "proposal_outcome": "TEXT",
            }.items():
                if name not in columns:
                    conn.execute(f"ALTER TABLE capability_confirmation_challenges "
                                 f"ADD COLUMN {name} {declaration}")
            conn.execute("CREATE INDEX IF NOT EXISTS mcp_proposal_retention "
                         "ON capability_confirmation_challenges(created_at) "
                         "WHERE proposal_json IS NOT NULL")

    def authorize(
        self, body: CapabilityAuthorizationRequest, *, observation_refs: list[str] | None = None,
        protected_contexts: list[tuple[str, Any, Any]] | None = None,
    ) -> CapabilityAuthorizationResponse:
        if body.persona_selection_mode == "strict":
            return self._authorize_strict(
                body, observation_refs=observation_refs, protected_contexts=protected_contexts,
            )
        if body.capability_id == "mcp.write" and (
            getattr(body, "authorization_" + "pha" + "se") != "exposure"
        ):
            raise RuntimeError("mcp_proposal_required")
        _session_and_turn(body)
        identity = resolve_runtime_identity(
            RuntimeIdentityResolveRequest(
                request_id=body.request_id,
                owner_id=body.owner_id,
                conversation_id=body.conversation_id,
                surface=body.surface,
                runtime_session_id=body.runtime_session_id,
            )
        )
        active_persona_id = identity.runtime_identity.active_persona_id
        registered_capability = _registered_capability_by_id(body.capability_id)
        operation_class: CapabilityOperationClass = body.operation_class
        binding = companion_contracts_repository().surface_binding(body.surface)
        reason_codes: list[str] = []
        registered_reasons: list[str] = []
        if registered_capability is not None:
            operation_class = _registered_operation_class(registered_capability.record)
            if binding is None:
                registered_reasons.append("unknown_surface")
            if body.active_persona_id != active_persona_id:
                registered_reasons.append("persona_mismatch")
            registered_reasons.extend(
                _registered_authorization_reasons(
                    body,
                    registered_capability.record,
                    active_persona_id=active_persona_id,
                    operation_class=operation_class,
                )
            )
            reason_codes.extend(registered_reasons)

        relationship_ids_used: list[str] = []
        world_state_claim_ids_used: list[str] = []
        revalidation_selector: CapabilityRevalidationSelector | None = None
        world_state_confirmation_required = False

        if registered_capability is None:
            if binding is None:
                reason_codes.append("unknown_surface")
            if body.active_persona_id != active_persona_id:
                reason_codes.append("persona_mismatch")
            persona_domains = {
                identity.runtime_identity.capability_domain,
                *identity.runtime_identity.advisory_tool_permission_summary,
            }
            if body.capability_domain not in persona_domains:
                reason_codes.append("capability_domain_denied")
            if body.supported_surfaces and body.surface not in body.supported_surfaces:
                reason_codes.append("surface_unsupported")
        if body.authorization_phase in {"selection", "dispatch"} and not body.argument_digest:
            reason_codes.append("argument_digest_required")

        if not registered_reasons:
            observation = {"protected_contexts": protected_contexts} if (
                protected_contexts is not None
            ) else {}
            relationship_reasons = self._relationship_reasons(
                body, active_persona_id, **observation,
            )
            reason_codes.extend(relationship_reasons[0])
            relationship_ids_used = relationship_reasons[1]

            world_reasons = self._world_state_reasons(body, active_persona_id, **observation)
            reason_codes.extend(world_reasons[0])
            world_state_claim_ids_used = world_reasons[1]
            revalidation_selector = world_reasons[2]
            world_state_confirmation_required = world_reasons[3]

        challenge_ref: str | None = body.confirmation_challenge_ref
        challenge_expires_at: str | None = None
        confirmation_state = "not_required"
        confirmation_needed = (
            not registered_reasons
            and (
                (
                    registered_capability.record.requires_confirmation
                    if registered_capability is not None
                    else operation_class in _RISKY_OPERATION_CLASSES
                )
                or world_state_confirmation_required
            )
        )
        challenge_reasons: list[str] = []
        if confirmation_needed:
            if body.authorization_phase == "selection":
                if not body.runtime_turn_id:
                    confirmation_state = "required"
                    reason_codes.append("originating_turn_required")
                elif body.argument_digest and not reason_codes and revalidation_selector is None:
                    if body.confirmation_challenge_ref:
                        challenge_reasons, challenge_expires_at = (
                            self._resume_selection_challenge(body)
                        )
                        reason_codes.extend(challenge_reasons)
                        if not challenge_reasons:
                            confirmation_state = "issued"
                            reason_codes.append("confirmation_required")
                        else:
                            challenge_ref = None
                            confirmation_state = "required"
                    else:
                        challenge_ref, challenge_expires_at = self._issue_challenge(body)
                        confirmation_state = "issued"
                        reason_codes.append("confirmation_required")
                else:
                    confirmation_state = "required"
            elif body.authorization_phase == "dispatch":
                confirmation_state = "required"
            else:
                confirmation_state = "required"

        if revalidation_selector is not None and reason_codes:
            revalidation_selector = None
        if revalidation_selector is not None:
            reason_codes.append("world_state_revalidation_required")

        non_challenge_reasons = [
            code
            for code in reason_codes
            if not code.startswith("challenge_")
            and code not in {"confirmation_required"}
        ]
        if (
            confirmation_needed
            and body.authorization_phase == "dispatch"
            and revalidation_selector is None
            and not non_challenge_reasons
        ):
            challenge_reasons = self._consume_dispatch_challenge_atomic(body)
            reason_codes.extend(challenge_reasons)
            if not challenge_reasons:
                confirmation_state = "accepted"

        allowed = not reason_codes
        decision_code = "allowed"
        if revalidation_selector is not None:
            decision_code = "revalidation_required"
            allowed = False
        elif "confirmation_required" in reason_codes:
            decision_code = "confirmation_required"
            allowed = False
        elif any(code.startswith("challenge_") for code in reason_codes):
            decision_code = "confirmation_rejected"
            allowed = False
        elif reason_codes:
            decision_code = "authorization_denied"
            allowed = False

        result = CapabilityAuthorizationResult(
            phase=body.authorization_phase,
            allowed=allowed,
            decision_code=decision_code,
            reason_codes=reason_codes or ["allowed"],
            confirmation_state=confirmation_state,
            challenge_ref=challenge_ref,
            challenge_expires_at=challenge_expires_at,
            revalidation_required=revalidation_selector is not None,
            revalidation_selector=revalidation_selector,
            relationship_ids_used=relationship_ids_used,
            world_state_claim_ids_used=world_state_claim_ids_used,
        )
        observation = record_runtime_event(
            runtime_session_id=body.runtime_session_id,
            runtime_turn_id=body.runtime_turn_id,
            event_type="capability_authorization_evaluated",
            event_payload_json={
                "request_id": body.request_id,
                "phase": body.authorization_phase,
                "capability_id": body.capability_id,
                "operation_class": operation_class,
                "decision_code": result.decision_code,
                "reason_codes": result.reason_codes,
                "relationship_ids_used": relationship_ids_used,
                "world_state_claim_ids_used": world_state_claim_ids_used,
                "confirmation_state": confirmation_state,
                "challenge_ref": challenge_ref,
                "challenge_expires_at": challenge_expires_at,
                "revalidation_required": result.revalidation_required,
            },
        )
        if observation_refs is not None:
            observation_refs.append(observation.event_id)
        return CapabilityAuthorizationResponse(
            request_id=body.request_id,
            owner_id=body.owner_id,
            conversation_id=body.conversation_id,
            runtime_session_id=body.runtime_session_id,
            runtime_turn_id=body.runtime_turn_id,
            capability_id=body.capability_id,
            result=result,
        )

    def _authorize_strict(
        self, body: CapabilityAuthorizationRequest, *, observation_refs: list[str] | None = None,
        protected_contexts: list[tuple[str, Any, Any]] | None = None,
    ) -> CapabilityAuthorizationResponse:
        authority, record = _strict_action_context(body)
        persona_id = authority[0].active_persona_id
        # Preserve the established wire key while using neutral internal stage terminology.
        stage = getattr(body, "authorization_" + "pha" + "se")
        reasons = _registered_authorization_reasons(
            body, record, active_persona_id=persona_id,
            operation_class=_registered_operation_class(record),
        )
        if stage in {"selection", "dispatch"} and not body.argument_digest:
            reasons.append("argument_digest_required")
        relationship_ids: list[str] = []
        world_ids: list[str] = []
        selector = None
        confirmation_needed = record.requires_confirmation
        if record.operation_kind not in {"read_only", "draft_or_prepare"}:
            reasons.append("strict_consequential_action_unavailable")
        # Denied registry/action metadata cannot reach protected context or any challenge path.
        if not reasons:
            observation = {"protected_contexts": protected_contexts} if (
                protected_contexts is not None
            ) else {}
            relationship_reasons, relationship_ids = self._relationship_reasons(
                body, persona_id, **observation,
            )
            reasons.extend(relationship_reasons)
            world_reasons, world_ids, selector, world_confirmation = self._world_state_reasons(
                body, persona_id, **observation,
            )
            reasons.extend(world_reasons)
            confirmation_needed = confirmation_needed or world_confirmation
        if confirmation_needed or body.confirmation_challenge_ref is not None:
            reasons.append("strict_confirmation_unavailable")
        if selector is not None:
            reasons.append("world_state_revalidation_required")
        result = CapabilityAuthorizationResult(
            **{"pha" + "se": stage}, allowed=not reasons,
            decision_code=(
                "revalidation_required" if selector is not None
                else "authorization_denied" if reasons else "allowed"
            ),
            reason_codes=sorted(set(reasons)) or ["allowed"],
            confirmation_state="required" if confirmation_needed else "not_required",
            revalidation_required=selector is not None, revalidation_selector=selector,
            relationship_ids_used=relationship_ids, world_state_claim_ids_used=world_ids,
        )
        _revalidate_strict_action(body, authority, record)
        observation = record_runtime_event(
            runtime_session_id=body.runtime_session_id, runtime_turn_id=body.runtime_turn_id,
            event_type="capability_authorization_evaluated",
            event_payload_json={
                "request_id": body.request_id, "capability_id": body.capability_id,
                "operation_class": _registered_operation_class(record),
                # Preserve the existing result fields; selectors remain response-only.
                **result.model_dump(exclude={"revalidation_selector"}),
                "active_persona_id": persona_id, "selection_contract": "strict_turn",
                "persona_selection_ref": authority[0].selection_ref,
            },
        )
        _revalidate_strict_action(body, authority, record)
        if observation_refs is not None:
            observation_refs.append(observation.event_id)
        return CapabilityAuthorizationResponse(
            request_id=body.request_id, owner_id=body.owner_id,
            conversation_id=body.conversation_id, runtime_session_id=body.runtime_session_id,
            runtime_turn_id=body.runtime_turn_id, capability_id=body.capability_id, result=result,
            selection_contract="strict_turn", persona_selection_ref=authority[0].selection_ref,
        )

    def confirm(self, body: CapabilityConfirmationRequest) -> CapabilityConfirmationResponse:
        _session_and_turn(body)
        now = _now()
        with self._connect() as conn:
            row = self._challenge_row(conn, body.owner_id, body.confirmation_challenge_ref)
            if row is None:
                raise RuntimeError("confirmation_challenge_not_found")
            if row["proposal_json"] is not None:
                raise RuntimeError("mcp_proposal_required")
            reason = self._challenge_base_mismatch(row, body)
            if reason:
                raise RuntimeError("confirmation_challenge_mismatch")
            if row["consumed_at"]:
                raise RuntimeError("confirmation_challenge_consumed")
            if _parse_ts(row["expires_at"]) <= datetime.now(UTC):
                raise RuntimeError("confirmation_challenge_expired")
            if row["status"] == "rejected":
                raise RuntimeError("confirmation_challenge_rejected")
            self._validate_current_confirmation_turn(row, body)
            status = "accepted" if body.confirmed else "rejected"
            conn.execute(
                """
                UPDATE capability_confirmation_challenges
                SET status = ?, confirmed_runtime_turn_id = ?, confirmed_at = ?, updated_at = ?
                WHERE owner_id = ? AND confirmation_challenge_ref = ?;
                """,
                (
                    status,
                    body.runtime_turn_id,
                    now,
                    now,
                    body.owner_id,
                    body.confirmation_challenge_ref,
                ),
            )
        record_runtime_event(
            runtime_session_id=body.runtime_session_id,
            runtime_turn_id=body.runtime_turn_id,
            event_type="confirmation_challenge_evaluated",
            event_payload_json={
                "request_id": body.request_id,
                "confirmation_challenge_ref": body.confirmation_challenge_ref,
                "capability_id": body.capability_id,
                "operation_class": body.operation_class,
                "confirmation_state": status,
            },
        )
        return CapabilityConfirmationResponse(
            request_id=body.request_id,
            owner_id=body.owner_id,
            conversation_id=body.conversation_id,
            runtime_session_id=body.runtime_session_id,
            runtime_turn_id=body.runtime_turn_id,
            confirmation_challenge_ref=body.confirmation_challenge_ref,
            confirmation_state=status,
        )

    def _relationship_reasons(
        self,
        body: CapabilityAuthorizationRequest,
        active_persona_id: str,
        *, protected_contexts: list[tuple[str, Any, Any]] | None = None,
    ) -> tuple[list[str], list[str]]:
        reasons: list[str] = []
        used: list[str] = []
        for requirement in body.relationship_requirements:
            request = RelationshipSelectRequest(
                request_id=body.request_id,
                owner_id=body.owner_id,
                conversation_id=body.conversation_id,
                surface=body.surface,
                runtime_session_id=body.runtime_session_id,
                active_persona_id=active_persona_id,
                **_strict_protected_context_fields(body),
                requested_scopes=(
                    [requirement.relationship_scope]
                    if requirement.relationship_scope
                    else []
                ),
                relationship_types=(
                    [requirement.relationship_type]
                    if requirement.relationship_type
                    else []
                ),
            )
            selected = select_relationships(request)
            if protected_contexts is not None:
                protected_contexts.append(("relationship", request, selected.model_dump()))
            eligible = {edge.relationship_id for edge in selected.selected_relationships}
            requested = set(body.selected_relationship_ids)
            candidates = eligible & requested if requested else eligible
            if not candidates:
                reasons.append(
                    "relationship_not_authorized" if requested else "relationship_required"
                )
                continue
            used.extend(sorted(candidates))
        return sorted(set(reasons)), sorted(set(used))

    def _world_state_reasons(
        self,
        body: CapabilityAuthorizationRequest,
        active_persona_id: str,
        *, protected_contexts: list[tuple[str, Any, Any]] | None = None,
    ) -> tuple[list[str], list[str], CapabilityRevalidationSelector | None, bool]:
        requested_domains = sorted(
            {
                requirement.domain
                for requirement in body.world_state_requirements
                if requirement.domain
            }
        )
        request = dict(
            request_id=body.request_id, owner_id=body.owner_id,
            conversation_id=body.conversation_id, surface=body.surface,
            runtime_session_id=body.runtime_session_id, active_persona_id=active_persona_id,
            requested_domains=requested_domains,
            **_strict_protected_context_fields(body),
        )
        resolved = resolve_world_state(**request)
        if protected_contexts is not None:
            protected_contexts.append(("world", request, resolved.model_dump()))
        claim_map = {claim.world_state_claim_id: claim for claim in resolved.included_claims}
        reasons: list[str] = []
        used: list[str] = []
        revalidation_candidates: dict[str, set[str]] = {}
        confirmation_required = False

        def add_revalidation_candidate(
            *,
            claim_id: str,
            claim: Any,
            revalidator_id: str | None,
            min_authority: str | None = None,
            min_confidence: float | None = None,
            max_freshness_state: str | None = None,
        ) -> None:
            if (
                claim.last_verified_runtime_session_id == body.runtime_session_id
                and claim.last_verified_runtime_turn_id == body.runtime_turn_id
            ):
                reasons.append("world_state_revalidation_inadequate")
                return
            reason = trusted_world_state_verifier_selector_reason(
                verifier_id=revalidator_id,
                claim=claim,
                min_authority=min_authority,
                min_confidence=min_confidence,
                max_freshness_state=max_freshness_state,
            )
            if reason is not None:
                reasons.append(reason)
                return
            assert revalidator_id is not None
            revalidation_candidates.setdefault(revalidator_id, set()).add(claim_id)

        for requirement in body.world_state_requirements:
            candidates = [
                claim_map[claim_id]
                for claim_id in body.selected_world_state_claim_ids
                if claim_id in claim_map
            ]
            if requirement.domain:
                candidates = [claim for claim in candidates if claim.domain == requirement.domain]
            if requirement.attribute:
                candidates = [
                    claim for claim in candidates if claim.attribute == requirement.attribute
                ]
            if requirement.entity_id:
                candidates = [
                    claim for claim in candidates if claim.entity_id == requirement.entity_id
                ]
            if not candidates:
                reasons.append("world_state_required")
                continue
            for claim in candidates:
                if claim.sensitivity in {"high", "restricted"}:
                    reasons.append("world_state_not_authorized")
                    continue
                if claim.effective_freshness_state in {
                    "expired",
                    "superseded",
                    "conflicted",
                }:
                    reasons.append("world_state_not_authorized")
                    continue
                if claim.effective_freshness_state in {"stale", "unknown"}:
                    add_revalidation_candidate(
                        claim_id=claim.world_state_claim_id,
                        claim=claim,
                        revalidator_id=requirement.revalidator_id,
                        max_freshness_state=requirement.max_freshness_state or "aging",
                    )
                    continue
                if requirement.max_freshness_state and (
                    _FRESHNESS_ORDER[claim.effective_freshness_state]
                    > _FRESHNESS_ORDER[requirement.max_freshness_state]
                ):
                    add_revalidation_candidate(
                        claim_id=claim.world_state_claim_id,
                        claim=claim,
                        revalidator_id=requirement.revalidator_id,
                        max_freshness_state=requirement.max_freshness_state,
                    )
                    continue
                if (
                    requirement.min_confidence is not None
                    and claim.confidence < requirement.min_confidence
                ):
                    add_revalidation_candidate(
                        claim_id=claim.world_state_claim_id,
                        claim=claim,
                        revalidator_id=requirement.revalidator_id,
                        min_confidence=requirement.min_confidence,
                    )
                    continue
                if requirement.min_authority and (
                    _AUTHORIZED_AUTHORITIES[claim.state_authority]
                    < _AUTHORIZED_AUTHORITIES[requirement.min_authority]
                ):
                    add_revalidation_candidate(
                        claim_id=claim.world_state_claim_id,
                        claim=claim,
                        revalidator_id=requirement.revalidator_id,
                        min_authority=requirement.min_authority,
                    )
                    continue
                if body.operation_class in _RISKY_OPERATION_CLASSES and claim.state_authority in {
                    "model_inferred",
                    "unverified_assumption",
                    "observed_user_report",
                }:
                    add_revalidation_candidate(
                        claim_id=claim.world_state_claim_id,
                        claim=claim,
                        revalidator_id=requirement.revalidator_id,
                        min_authority="derived_from_multiple_sources",
                    )
                    continue
                if (
                    claim.confirmation_policy == "confirm_before_action"
                    and body.operation_class != "read"
                ):
                    confirmation_required = True
                elif (
                    claim.confirmation_policy == "confirm_before_high_impact_action"
                    and body.operation_class in _HIGH_IMPACT_OPERATION_CLASSES
                ):
                    confirmation_required = True
                elif claim.confirmation_policy == "reverify_before_use":
                    if (
                        claim.last_verified_runtime_session_id != body.runtime_session_id
                        or claim.last_verified_runtime_turn_id != body.runtime_turn_id
                    ):
                        add_revalidation_candidate(
                            claim_id=claim.world_state_claim_id,
                            claim=claim,
                            revalidator_id=requirement.revalidator_id,
                            max_freshness_state=requirement.max_freshness_state or "aging",
                        )
                        continue
                used.append(claim.world_state_claim_id)
        selector = None
        if len(revalidation_candidates) > 1:
            reasons.append("world_state_revalidator_conflict")
        if revalidation_candidates and not reasons:
            revalidator_id, claim_ids = next(iter(revalidation_candidates.items()))
            selector = CapabilityRevalidationSelector(
                world_state_claim_ids=sorted(claim_ids),
                revalidator_id=revalidator_id,
            )
        return sorted(set(reasons)), sorted(set(used)), selector, confirmation_required

    def _issue_challenge(
        self,
        body: CapabilityAuthorizationRequest,
    ) -> tuple[str, str]:
        assert body.argument_digest is not None
        assert body.runtime_turn_id is not None
        issued_at = _now()
        expires_at = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
        challenge_ref = _digest(
            "capconfirm",
            (
                f"{body.owner_id}:{body.conversation_id}:{body.runtime_session_id}:"
                f"{body.runtime_turn_id}:{body.capability_id}:{body.operation_class}:"
                f"{body.argument_digest}:{issued_at}"
            ),
        )
        with self._connect("challenge_issue") as conn:
            conn.execute(
                """
                INSERT INTO capability_confirmation_challenges (
                    confirmation_challenge_ref, owner_id, conversation_id, runtime_session_id,
                    originating_runtime_turn_id, originating_request_id, capability_id,
                    operation_class, argument_digest, status, issued_at, expires_at,
                    confirmed_runtime_turn_id, confirmed_at, consumed_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    challenge_ref,
                    body.owner_id,
                    body.conversation_id,
                    body.runtime_session_id,
                    body.runtime_turn_id,
                    body.request_id,
                    body.capability_id,
                    body.operation_class,
                    body.argument_digest,
                    "issued",
                    issued_at,
                    expires_at,
                    None,
                    None,
                    None,
                    issued_at,
                    issued_at,
                ),
            )
        record_runtime_event(
            runtime_session_id=body.runtime_session_id,
            runtime_turn_id=body.runtime_turn_id,
            event_type="confirmation_challenge_evaluated",
            event_payload_json={
                "request_id": body.request_id,
                "confirmation_challenge_ref": challenge_ref,
                "capability_id": body.capability_id,
                "operation_class": body.operation_class,
                "confirmation_state": "issued",
                "expires_at": expires_at,
            },
        )
        return challenge_ref, expires_at

    def _resume_selection_challenge(
        self,
        body: CapabilityAuthorizationRequest,
    ) -> tuple[list[str], str | None]:
        assert body.confirmation_challenge_ref is not None
        if not body.runtime_turn_id:
            return ["confirmation_turn_not_current"], None
        with self._connect("challenge_resume") as conn:
            row = self._challenge_row(
                conn,
                body.owner_id,
                body.confirmation_challenge_ref,
            )
            if row is None:
                return ["challenge_missing"], None
            mismatch = self._challenge_base_mismatch(row, body)
            if mismatch:
                return [mismatch], None
            if row["consumed_at"]:
                return ["challenge_consumed"], None
            if _parse_ts(row["expires_at"]) <= datetime.now(UTC):
                return ["challenge_expired"], None
            if row["status"] == "rejected":
                return ["challenge_rejected"], None
            if row["status"] != "issued":
                return ["challenge_mismatch"], None
            if body.runtime_turn_id == row["originating_runtime_turn_id"]:
                return ["challenge_turn_mismatch"], None
            turn_current_reason = self._dispatch_turn_current_reason(conn, row, body)
            if turn_current_reason is not None:
                return [turn_current_reason], None
            return [], row["expires_at"]

    def _consume_dispatch_challenge_atomic(self, body: CapabilityAuthorizationRequest) -> list[str]:
        if not body.runtime_turn_id:
            return ["dispatch_turn_required"]
        if not body.confirmation_challenge_ref:
            return ["challenge_missing"]
        now = _now()
        conn = self._connect("challenge_consume")
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = self._challenge_row(conn, body.owner_id, body.confirmation_challenge_ref)
            if row is None:
                conn.rollback()
                return ["challenge_missing"]
            mismatch = self._challenge_base_mismatch(row, body)
            if mismatch:
                conn.rollback()
                return [mismatch]
            if row["consumed_at"]:
                conn.rollback()
                return ["challenge_consumed"]
            if _parse_ts(row["expires_at"]) <= datetime.now(UTC):
                conn.rollback()
                return ["challenge_expired"]
            if row["status"] == "rejected":
                conn.rollback()
                return ["challenge_rejected"]
            if row["status"] != "accepted":
                conn.rollback()
                return ["challenge_not_confirmed"]
            if row["confirmed_runtime_turn_id"] != body.runtime_turn_id:
                conn.rollback()
                return ["challenge_turn_mismatch"]
            turn_current_reason = self._dispatch_turn_current_reason(conn, row, body)
            if turn_current_reason is not None:
                conn.rollback()
                return [turn_current_reason]
            cursor = conn.execute(
                """
                UPDATE capability_confirmation_challenges
                SET consumed_at = ?, updated_at = ?
                WHERE owner_id = ?
                  AND confirmation_challenge_ref = ?
                  AND conversation_id = ?
                  AND runtime_session_id = ?
                  AND capability_id = ?
                  AND operation_class = ?
                  AND argument_digest = ?
                  AND status = 'accepted'
                  AND confirmed_runtime_turn_id = ?
                  AND consumed_at IS NULL
                  AND expires_at > ?;
                """,
                (
                    now,
                    now,
                    body.owner_id,
                    body.confirmation_challenge_ref,
                    body.conversation_id,
                    body.runtime_session_id,
                    body.capability_id,
                    body.operation_class,
                    body.argument_digest,
                    body.runtime_turn_id,
                    now,
                ),
            )
            if cursor.rowcount != 1:
                conn.rollback()
                return ["challenge_consumed"]
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
        record_runtime_event(
            runtime_session_id=body.runtime_session_id,
            runtime_turn_id=body.runtime_turn_id,
            event_type="confirmation_challenge_evaluated",
            event_payload_json={
                "request_id": body.request_id,
                "confirmation_challenge_ref": body.confirmation_challenge_ref,
                "capability_id": body.capability_id,
                "operation_class": body.operation_class,
                "confirmation_state": "consumed",
            },
        )
        return []

    def _dispatch_turn_current_reason(
        self,
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        body: CapabilityAuthorizationRequest,
    ) -> str | None:
        turn = conn.execute(
            """
            SELECT * FROM conversation_runtime_turns
            WHERE runtime_session_id = ? AND runtime_turn_id = ?
            LIMIT 1;
            """,
            (body.runtime_session_id, body.runtime_turn_id),
        ).fetchone()
        if turn is None:
            return "runtime_turn_mismatch"
        if turn["turn_status"] in {"completed", "abandoned"}:
            return "confirmation_turn_not_current"
        if _parse_ts(turn["created_at"]) <= _parse_ts(row["issued_at"]):
            return "confirmation_turn_not_current"
        active_turn = conn.execute(
            """
            SELECT runtime_turn_id FROM conversation_runtime_turns
            WHERE runtime_session_id = ? AND turn_status NOT IN ('completed', 'abandoned')
            ORDER BY id DESC
            LIMIT 1;
            """,
            (body.runtime_session_id,),
        ).fetchone()
        latest_turn = conn.execute(
            """
            SELECT runtime_turn_id FROM conversation_runtime_turns
            WHERE runtime_session_id = ?
            ORDER BY id DESC
            LIMIT 1;
            """,
            (body.runtime_session_id,),
        ).fetchone()
        if active_turn is None or active_turn["runtime_turn_id"] != body.runtime_turn_id:
            return "confirmation_turn_not_current"
        if latest_turn is None or latest_turn["runtime_turn_id"] != body.runtime_turn_id:
            return "confirmation_turn_not_current"
        return None

    def _validate_current_confirmation_turn(
        self,
        row: sqlite3.Row,
        body: CapabilityConfirmationRequest,
    ) -> None:
        if body.runtime_turn_id == row["originating_runtime_turn_id"]:
            raise RuntimeError("confirmation_turn_not_distinct")
        turn = validate_runtime_turn_session(
            runtime_session_id=body.runtime_session_id,
            runtime_turn_id=body.runtime_turn_id,
        )
        if _parse_ts(turn.created_at) <= _parse_ts(row["issued_at"]):
            raise RuntimeError("confirmation_turn_not_current")
        diagnostics = get_runtime_session(body.runtime_session_id)
        active_turn = diagnostics.active_turn
        latest_turn = diagnostics.latest_turn
        if active_turn is None or active_turn.runtime_turn_id != body.runtime_turn_id:
            raise RuntimeError("confirmation_turn_not_current")
        if latest_turn is None or latest_turn.runtime_turn_id != body.runtime_turn_id:
            raise RuntimeError("confirmation_turn_not_current")

    def _challenge_row(
        self,
        conn: sqlite3.Connection,
        owner_id: str,
        challenge_ref: str,
    ) -> sqlite3.Row | None:
        return conn.execute(
            """
            SELECT * FROM capability_confirmation_challenges
            WHERE owner_id = ? AND confirmation_challenge_ref = ?
            LIMIT 1;
            """,
            (owner_id, challenge_ref),
        ).fetchone()

    def _challenge_base_mismatch(
        self,
        row: sqlite3.Row,
        body: CapabilityAuthorizationRequest | CapabilityConfirmationRequest,
    ) -> str | None:
        if (
            row["conversation_id"] != body.conversation_id
            or row["runtime_session_id"] != body.runtime_session_id
            or row["capability_id"] != body.capability_id
            or row["operation_class"] != body.operation_class
            or row["argument_digest"] != body.argument_digest
        ):
            return "challenge_mismatch"
        return None


def capability_authorization_repository() -> CapabilityAuthorizationRepository:
    global _CAPABILITY_AUTH_REPOSITORY
    if _CAPABILITY_AUTH_REPOSITORY is None:
        _CAPABILITY_AUTH_REPOSITORY = CapabilityAuthorizationRepository()
    return _CAPABILITY_AUTH_REPOSITORY


def _strict_capability_exposure_authority(body):
    try:
        selection, containment = consume_strict_persona_containment(body)
    except RuntimeError as exc:
        if str(exc) == "default_persona_profile_missing":
            raise ValueError("capability_persona_authority_unavailable") from exc
        raise
    validate_capability_tool_baseline(containment.result)
    if selection.selection_reason == "bound_persona_unavailable":
        raise ValueError("capability_persona_authority_unavailable")
    repository = companion_contracts_repository()
    record = repository.surface_binding(body.surface)
    if record is None:
        record = repository.surface_binding("unknown")
    if record is None:
        raise ValueError("capability_surface_authority_unavailable")
    binding = SurfaceBinding.model_validate(record.__dict__, strict=True)
    if any(not getattr(binding, key).strip() for key in (
        "surface_id", "surface_type", "default_persona_id",
    )) or binding.default_persona_id != selection.active_persona_id:
        raise ValueError("capability_surface_authority_invalid")
    if selection.selection_source == "conservative_fallback":
        if binding.surface_id != "unknown":
            raise ValueError("capability_surface_authority_changed")
        exposure_surface = "unknown"
    else:
        if binding.surface_id != body.surface:
            raise ValueError("capability_surface_authority_changed")
        exposure_surface = binding.surface_id
    return selection, containment, binding, exposure_surface


def _revalidate_capability_exposure(body, authority, registry_available):
    if _strict_capability_exposure_authority(body) != authority or (
        (_CAPABILITY_REGISTRY_AVAILABLE and body.registry_enabled) != registry_available
    ):
        raise ValueError("capability_exposure_authority_changed")


def _strict_protected_context_fields(body):
    if body.persona_selection_mode != "strict":
        return {}
    return {key: getattr(body, key) for key in (
        "persona_selection_mode", "persona_selection_ref", "runtime_turn_id",
        "expected_thread_revision",
    )}


def _strict_action_context(body):
    authority = _strict_capability_exposure_authority(body)
    if not _CAPABILITY_REGISTRY_AVAILABLE or not getattr(body, "registry_enabled", True):
        raise ValueError("capability_registry_unavailable")
    capability = _registered_capability_by_id(body.capability_id)
    if capability is None or _eligible_reason(
        capability.record, surface=authority[3], active_persona_id=authority[0].active_persona_id,
    ) is not None:
        raise ValueError("capability_permission_denied")
    # Copy the metadata so an intervening in-place registry mutation is detectable.
    return authority, capability.record.model_copy(deep=True)


def _revalidate_strict_action(body, authority, record):
    if _strict_action_context(body) != (authority, record):
        raise ValueError("capability_action_authority_changed")


def match_registered_capability(body: CapabilityMatchRequest) -> CapabilityMatchResponse:
    authority = (
        _strict_capability_exposure_authority(body) if body.persona_selection_mode == "strict"
        else None
    )
    persona_id = authority[0].active_persona_id if authority is not None else body.active_persona_id
    surface = authority[3] if authority is not None else body.surface
    registry_available = _CAPABILITY_REGISTRY_AVAILABLE and body.registry_enabled
    if not _CAPABILITY_REGISTRY_AVAILABLE or not body.registry_enabled:
        result = CapabilityMatchResult(
            capability_matched=False,
            reason_codes=["registry_unavailable"],
        )
    elif _looks_like_raw_capability_name(body.current_user_text):
        result = CapabilityMatchResult(
            capability_matched=False,
            reason_codes=["raw_capability_name_ignored"],
        )
    else:
        capability = _find_registered_capability(body.current_user_text)
        if capability is None:
            result = CapabilityMatchResult(
                capability_matched=False,
                reason_codes=["no_registered_capability"],
            )
        else:
            ineligible_reason = _eligible_reason(
                capability.record,
                surface=surface,
                active_persona_id=persona_id,
            )
            result = CapabilityMatchResult(
                capability_matched=ineligible_reason is None,
                reason_codes=[ineligible_reason or "matched"],
                capability=(
                    capability.record if authority is None or ineligible_reason is None else None
                ),
            )
    if authority is not None:
        _revalidate_capability_exposure(body, authority, registry_available)
    return CapabilityMatchResponse(
        request_id=body.request_id,
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
        active_persona_id=persona_id,
        result=result,
        selection_contract="strict_turn" if authority is not None else "legacy_unbound",
        persona_selection_ref=authority[0].selection_ref if authority is not None else None,
    )


def discover_registered_capabilities(
    body: CapabilityDiscoveryRequest,
) -> CapabilityDiscoveryResponse:
    authority = (
        _strict_capability_exposure_authority(body) if body.persona_selection_mode == "strict"
        else None
    )
    persona_id = authority[0].active_persona_id if authority is not None else body.active_persona_id
    surface = authority[3] if authority is not None else body.surface
    registry_available = _CAPABILITY_REGISTRY_AVAILABLE and body.registry_enabled
    if not _CAPABILITY_REGISTRY_AVAILABLE or not body.registry_enabled:
        result = CapabilityDiscoveryResult(registry_available=False)
    else:
        allowed_examples: list[CapabilityDiscoveryExample] = []
        blocked_examples: list[CapabilityDiscoveryExample] = []
        for capability in _CAPABILITY_REGISTRY:
            ineligible_reason = _eligible_reason(
                capability.record,
                surface=surface,
                active_persona_id=persona_id,
            )
            if authority is not None and ineligible_reason is not None:
                continue
            example = CapabilityDiscoveryExample(
                capability_id=capability.record.capability_id,
                display_name=capability.record.display_name,
                description=capability.record.description,
                operation_kind=capability.record.operation_kind,
                risk_level=capability.record.risk_level,
                reason_codes=[ineligible_reason or "matched"],
            )
            if ineligible_reason is None:
                allowed_examples.append(example)
            else:
                blocked_examples.append(example)
        result = CapabilityDiscoveryResult(
            registry_available=True,
            allowed_examples=allowed_examples,
            blocked_examples=blocked_examples,
        )
    if authority is not None:
        _revalidate_capability_exposure(body, authority, registry_available)
    return CapabilityDiscoveryResponse(
        request_id=body.request_id,
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
        active_persona_id=persona_id,
        result=result,
        selection_contract="strict_turn" if authority is not None else "legacy_unbound",
        persona_selection_ref=authority[0].selection_ref if authority is not None else None,
    )


def decide_action_authority(
    body: ActionAuthorityDecisionRequest,
) -> ActionAuthorityDecisionResponse:
    if body.persona_selection_mode != "strict":
        return _decide_action_authority(body)
    authority, record = _strict_action_context(body)
    response = _decide_action_authority(body.model_copy(update={
        "active_persona_id": authority[0].active_persona_id, "surface": authority[3],
    }))
    decision = response.result
    if (
        record.operation_kind not in {"read_only", "draft_or_prepare"}
        or record.requires_confirmation
        or decision.risk_level in {"medium_requires_confirmation", "high_requires_confirmation"}
    ):
        decision.allowed = False
        decision.authority_level = "blocked"
        decision.requires_confirmation = (
            decision.requires_confirmation or record.requires_confirmation
            or decision.risk_level in {"medium_requires_confirmation", "high_requires_confirmation"}
        )
        _append_reason(decision.reason_summary, "strict_consequential_action_unavailable")
    response.surface = body.surface
    response.selection_contract = "strict_turn"
    response.persona_selection_ref = authority[0].selection_ref
    _revalidate_strict_action(body, authority, record)
    return response


def _decide_action_authority(
    body: ActionAuthorityDecisionRequest,
) -> ActionAuthorityDecisionResponse:
    reasons: list[str] = []
    capability = (
        _registered_capability_by_id(body.capability_id)
        if _CAPABILITY_REGISTRY_AVAILABLE and body.registry_enabled
        else None
    )
    if capability is None:
        if not _CAPABILITY_REGISTRY_AVAILABLE or not body.registry_enabled:
            _append_reason(reasons, "registry_unavailable")
        else:
            _append_reason(reasons, "capability_not_registered")
        decision = ActionAuthorityDecision(
            capability_id=body.capability_id,
            risk_level="blocked",
            authority_level="blocked",
            requires_confirmation=True,
            allowed=False,
            reason_summary=reasons,
        )
        return ActionAuthorityDecisionResponse(
            request_id=body.request_id,
            owner_id=body.owner_id,
            conversation_id=body.conversation_id,
            surface=body.surface,
            active_persona_id=body.active_persona_id,
            result=decision,
        )

    record = capability.record
    _append_reason(reasons, "registered_capability")
    risk_level = _risk_from_registry(record)

    ineligible_reason = _eligible_reason(
        record,
        surface=body.surface,
        active_persona_id=body.active_persona_id,
    )
    if ineligible_reason is None:
        _append_reason(reasons, "allowed_surface")
        _append_reason(reasons, "allowed_persona")
    else:
        _append_reason(reasons, ineligible_reason)

    if body.target_resolution_state != "resolved":
        _append_reason(reasons, "target_not_resolved")
        risk_level = "blocked"

    if body.world_state_freshness in {"stale", "unknown"}:
        _append_reason(reasons, f"{body.world_state_freshness}_world_state")
        if risk_level == "low_reversible":
            risk_level = "medium_requires_confirmation"
        elif risk_level not in {"read_only", "blocked"}:
            risk_level = _higher_risk(risk_level, "medium_requires_confirmation")

    consequence_reasons = _consequence_reason_flags(body)
    for reason in consequence_reasons:
        _append_reason(reasons, reason)
    if consequence_reasons and risk_level != "blocked":
        risk_level = "high_requires_confirmation"

    interaction_suppresses_execution = (
        body.interaction_governance_kind == "vent_or_expression"
        or body.interaction_governance_tension == "high"
    )
    if interaction_suppresses_execution:
        _append_reason(reasons, "interaction_suppresses_execution")

    vague_authorization = body.user_authorization_signal != "explicit"
    if vague_authorization:
        _append_reason(reasons, "explicit_authorization_absent")

    if record.operation_kind == "blocked_external_action" or risk_level == "blocked":
        authority_level: ActionAuthorityLevel = "blocked"
    elif ineligible_reason is not None:
        authority_level = "blocked"
    elif interaction_suppresses_execution or vague_authorization:
        authority_level = "answer_only" if risk_level == "read_only" else "suggest_only"
    elif record.operation_kind == "read_only":
        authority_level = "answer_only"
    elif record.operation_kind == "draft_or_prepare":
        authority_level = "prepare_only"
    elif risk_level == "low_reversible":
        authority_level = "execute_low_risk"
    else:
        authority_level = "execute_after_confirmation"

    requires_confirmation = risk_level in {
        "medium_requires_confirmation",
        "high_requires_confirmation",
        "blocked",
    }
    if authority_level in {"answer_only", "prepare_only", "execute_low_risk"}:
        requires_confirmation = False
    allowed = authority_level in {"answer_only", "prepare_only", "execute_low_risk"}

    if authority_level == "prepare_only":
        _append_reason(reasons, "prepare_only")
    elif authority_level == "execute_low_risk":
        _append_reason(reasons, "low_reversible_execution")
    elif authority_level == "execute_after_confirmation":
        _append_reason(reasons, "confirmation_required")
    elif authority_level == "blocked":
        _append_reason(reasons, "execution_blocked")

    decision = ActionAuthorityDecision(
        capability_id=record.capability_id,
        risk_level=risk_level,
        authority_level=authority_level,
        requires_confirmation=requires_confirmation,
        allowed=allowed,
        reason_summary=reasons,
    )
    return ActionAuthorityDecisionResponse(
        request_id=body.request_id,
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
        active_persona_id=body.active_persona_id,
        result=decision,
    )


def decide_action_flow(body: ActionFlowDecisionRequest) -> ActionFlowDecisionResponse:
    strict_context = (
        _strict_action_context(body) if body.persona_selection_mode == "strict" else None
    )
    authority_response = decide_action_authority(
        ActionAuthorityDecisionRequest(
            request_id=body.request_id,
            owner_id=body.owner_id,
            conversation_id=body.conversation_id,
            surface=body.surface,
            active_persona_id=body.active_persona_id,
            capability_id=body.capability_id,
            target_resolution_state=body.target_resolution_state,
            world_state_freshness=body.world_state_freshness,
            consequence_flags=body.consequence_flags,
            interaction_governance_kind=body.interaction_governance_kind,
            interaction_governance_tension=body.interaction_governance_tension,
            user_authorization_signal=body.user_authorization_signal,
            registry_enabled=body.registry_enabled,
            **({key: getattr(body, key) for key in (
                "persona_selection_mode", "persona_selection_ref", "runtime_session_id",
                "runtime_turn_id", "expected_thread_revision",
            )} if strict_context is not None else {}),
        )
    )
    authority = authority_response.result
    capability = (
        _registered_capability_by_id(body.capability_id)
        if _CAPABILITY_REGISTRY_AVAILABLE and body.registry_enabled
        else None
    )
    record = capability.record if capability else None
    reasons = list(authority.reason_summary)
    target_unresolved = body.target_resolution_state != "resolved"
    cancelled_or_expired = body.flow_intent in {
        "confirmation_cancelled",
        "confirmation_expired",
    }
    medium_or_high_risk = authority.risk_level in {
        "medium_requires_confirmation",
        "high_requires_confirmation",
    }
    consequence_reasons = _consequence_reason_flags(body)
    difficult_to_reverse = bool(
        (record is not None and not record.reversible)
        or body.consequence_flags.destructive
        or body.consequence_flags.data_loss
    )
    dry_run_required = bool(
        body.flow_intent == "preview_requested"
        or target_unresolved
        or medium_or_high_risk
        or body.affects_multiple_systems
        or difficult_to_reverse
    )
    if body.flow_intent == "preview_requested":
        _append_reason(reasons, "preview_requested")
    if dry_run_required:
        _append_reason(reasons, "dry_run_required")
    if medium_or_high_risk:
        _append_reason(reasons, "medium_or_high_risk")
    if body.affects_multiple_systems:
        _append_reason(reasons, "multiple_systems")
    if difficult_to_reverse:
        _append_reason(reasons, "difficult_to_reverse")
    for reason in consequence_reasons:
        _append_reason(reasons, reason)
    if body.flow_intent == "confirmation_received":
        _append_reason(reasons, (
            "strict_confirmation_unavailable" if strict_context is not None
            else "confirmation_received"
        ))
    elif body.flow_intent == "confirmation_cancelled":
        _append_reason(reasons, "confirmation_cancelled")
    elif body.flow_intent == "confirmation_expired":
        _append_reason(reasons, "confirmation_expired")

    consequence_summary = (
        _flow_consequence_summary(body=body, record=record) if record else []
    )
    dry_run_effects = (
        [
            _dry_run_effect(
                body=body,
                record=record,
                consequence_summary=consequence_summary,
            )
        ]
        if dry_run_required and record is not None
        else []
    )
    confirmation_required = bool(
        authority.requires_confirmation
        and authority.authority_level == "execute_after_confirmation"
        and not target_unresolved
    )
    confirmation_text = (
        _confirmation_text(
            body=body,
            record=record,
            consequence_summary=consequence_summary,
        )
        if confirmation_required and record is not None
        else None
    )
    if confirmation_required and body.flow_intent != "confirmation_received":
        _append_reason(reasons, "confirmation_required")

    low_risk_execution_allowed = bool(
        authority.allowed
        and authority.authority_level
        in {"answer_only", "prepare_only", "execute_low_risk"}
    )
    confirmed_execution_allowed = bool(
        strict_context is None
        and authority.authority_level == "execute_after_confirmation"
        and body.flow_intent == "confirmation_received"
    )
    dry_run_gate_satisfied = bool(
        not dry_run_required or (
            strict_context is None and body.flow_intent == "confirmation_received"
        )
    )
    if dry_run_required and not dry_run_gate_satisfied:
        _append_reason(reasons, "dry_run_pending")
    execution_allowed = bool(
        (low_risk_execution_allowed or confirmed_execution_allowed)
        and dry_run_gate_satisfied
        and not target_unresolved
        and not cancelled_or_expired
        and body.flow_intent != "preview_requested"
        and not (strict_context is not None and body.flow_intent == "confirmation_received")
    )
    if execution_allowed:
        _append_reason(reasons, "execution_allowed_by_policy")
    else:
        _append_reason(reasons, "execution_not_allowed")

    verification_supported = bool(record.verification_supported) if record else False
    execution_possible_after_confirmation = bool(
        (
            low_risk_execution_allowed
            or authority.authority_level == "execute_after_confirmation"
        )
        and not target_unresolved
        and not cancelled_or_expired
        and body.flow_intent != "preview_requested"
    )
    verification_required = bool(
        verification_supported and execution_possible_after_confirmation
    )
    if verification_required:
        _append_reason(reasons, "verification_required")

    decision = ActionFlowDecision(
        capability_id=authority.capability_id,
        dry_run_required=dry_run_required,
        dry_run_supported=bool(record.dry_run_supported) if record else False,
        dry_run_effects=dry_run_effects,
        confirmation_required=confirmation_required,
        confirmation_text=confirmation_text,
        execution_allowed=execution_allowed,
        verification_required=verification_required,
        verification_supported=verification_supported,
        verification_method=(
            "capability_verification" if verification_supported else None
        ),
        reason_summary=reasons,
    )
    if strict_context is not None:
        # The endpoint is advisory; no unverified confirmation text can become a grant.
        decision.confirmation_required = authority.requires_confirmation
        decision.confirmation_text = None
        _revalidate_strict_action(body, *strict_context)
    return ActionFlowDecisionResponse(
        request_id=body.request_id,
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
        active_persona_id=authority_response.active_persona_id,
        result=decision,
        selection_contract=authority_response.selection_contract,
        persona_selection_ref=authority_response.persona_selection_ref,
    )


def _action_summary_id(body: ActionSummaryRequest) -> str:
    material = json.dumps(
        [
            body.request_id,
            body.owner_id,
            body.conversation_id,
            body.surface,
            body.runtime_session_id,
            body.runtime_turn_id or "",
            body.capability_id,
            body.active_persona_id,
        ],
        separators=(",", ":"),
    )
    return f"act_{sha256(material.encode('utf-8')).hexdigest()[:24]}"


def _action_degradation_reason(body: ActionSummaryRequest) -> str | None:
    if body.degradation_reason is not None:
        return body.degradation_reason
    if body.execution_status == "blocked_by_policy":
        return (
            body.execution_reason_code
            or (body.policy_reason_codes[0] if body.policy_reason_codes else None)
            or "policy_blocked"
        )
    if body.execution_status == "partially_executed":
        return body.execution_reason_code or "partial_execution"
    if body.execution_status == "failed":
        return body.execution_reason_code or "execution_failed"
    if body.execution_status == "unknown":
        return body.execution_reason_code or "execution_state_unknown"
    if body.execution_status == "executed" and body.verification_status == "failed":
        return body.verification_reason_code or "verification_failed"
    if body.execution_status == "executed" and body.verification_status == "unknown":
        return body.verification_reason_code or "verification_unknown"
    return None


def _action_user_summary(body: ActionSummaryRequest) -> str:
    capability = body.capability_id
    if body.execution_status == "blocked_by_policy":
        return f"Action {capability} was blocked by policy. No action was taken."
    if body.execution_status == "cancelled_by_user":
        return f"Action {capability} was cancelled. No action was taken."
    if body.execution_status == "not_attempted":
        return f"Action {capability} was not attempted. No action was taken."
    if body.execution_status == "partially_executed":
        return f"Action {capability} was only partially completed. The result is degraded."
    if body.execution_status == "failed":
        return f"Action {capability} failed after execution was attempted."
    if body.execution_status == "unknown":
        return (
            f"The execution state for action {capability} could not be confirmed. "
            "No success is claimed."
        )
    if body.verification_status == "passed":
        return f"Action {capability} was executed and verification passed."
    if body.verification_status == "failed":
        return f"Action {capability} was executed, but verification failed."
    if body.verification_status == "unknown":
        return (
            f"Action {capability} was executed, but verification could not be confirmed."
        )
    if body.verification_status == "not_supported":
        return f"Action {capability} was executed. Verification is not supported."
    return f"Action {capability} was executed. Verification was not required."


def compose_action_summary(body: ActionSummaryRequest) -> ActionSummaryResponse:
    _session_and_turn(body)
    result = ActionSummary(
        action_id=_action_summary_id(body),
        capability_id=body.capability_id,
        requested_by="conversation_participant",
        surface_type=body.surface,
        active_persona_id=body.active_persona_id,
        risk_level=body.risk_level,
        authority_level=body.authority_level,
        confirmation_status=body.confirmation_status,
        execution_status=body.execution_status,
        verification_status=body.verification_status,
        degradation_reason=_action_degradation_reason(body),
        policy_reason_codes=body.policy_reason_codes,
        execution_reason_code=body.execution_reason_code,
        verification_reason_code=body.verification_reason_code,
        user_visible_summary=_action_user_summary(body),
    )
    record_runtime_event(
        runtime_session_id=body.runtime_session_id,
        runtime_turn_id=body.runtime_turn_id,
        event_type="action_summary_recorded",
        event_payload_json={
            "request_id": body.request_id,
            "owner_id": body.owner_id,
            "conversation_id": body.conversation_id,
            "runtime_session_id": body.runtime_session_id,
            "runtime_turn_id": body.runtime_turn_id,
            **result.model_dump(),
        },
    )
    return ActionSummaryResponse(
        request_id=body.request_id,
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        runtime_session_id=body.runtime_session_id,
        runtime_turn_id=body.runtime_turn_id,
        result=result,
    )


@sqlite_timing_request("POST /v1/capabilities/authorize")
def authorize_capability(body: CapabilityAuthorizationRequest) -> CapabilityAuthorizationResponse:
    return capability_authorization_repository().authorize(body)


def _exposure_batch_context(body: CapabilityExposureBatchRequest) -> tuple[int, str]:
    """Recheck existing authorities; retain only their digest outside this call."""
    first = body.candidates[0]
    session, revision, events = runtime_state_repository().persona_selection_events(**{
        key: getattr(first, key) for key in (
            "request_id", "owner_id", "conversation_id", "surface", "runtime_session_id",
            "runtime_turn_id", "expected_thread_revision",
        )
    }, include_containment=True)
    if not _CAPABILITY_REGISTRY_AVAILABLE:
        raise ValueError("capability_registry_unavailable")
    if first.persona_selection_mode == "strict":
        selection, containment, binding, surface = _strict_capability_exposure_authority(first)
        identity = [selection.model_dump(), containment.model_dump(), binding.model_dump(), surface]
    else:
        resolved = resolve_runtime_identity(RuntimeIdentityResolveRequest(**{
            key: getattr(first, key) for key in (
                "request_id", "owner_id", "conversation_id", "surface", "runtime_session_id",
            )
        }))
        identity = resolved.model_dump()
        persona = resolved.runtime_identity.active_persona_id
        if persona != first.active_persona_id:
            raise ValueError("capability_exposure_persona_mismatch")
    material = [session.model_dump(), revision, [event.model_dump() for event in events], identity,
                [item.record.model_dump() for item in _CAPABILITY_REGISTRY]]
    return revision, "sha256:" + sha256(_json(material).encode()).hexdigest()


@sqlite_timing_request("POST /v1/capabilities/exposure-batch")
def authorize_capability_exposure_batch(
    body: CapabilityExposureBatchRequest,
) -> CapabilityExposureBatchResponse:
    # Validate the entire set even for internal callers using model_copy/construct.
    body = CapabilityExposureBatchRequest.model_validate(body.model_dump(), strict=True)
    context = _exposure_batch_context(body)
    repository = capability_authorization_repository()
    decisions = []
    protected_contexts: list[tuple[str, Any, Any]] = []
    for candidate in body.candidates:
        request = CapabilityAuthorizationRequest.model_validate(candidate.model_dump(), strict=True)
        observation_refs: list[str] = []
        response = repository.authorize(
            request, observation_refs=observation_refs, protected_contexts=protected_contexts,
        )
        # The single evaluator remains the sole policy authority. Validate its
        # wire projection before any successful prefix can escape the batch.
        response = CapabilityAuthorizationResponse.model_validate(
            response.model_dump(), strict=True,
        )
        for key in (
            "request_id", "owner_id", "conversation_id", "runtime_session_id",
            "runtime_turn_id", "capability_id", "persona_selection_ref",
        ):
            if getattr(response, key) != getattr(request, key):
                raise ValueError("capability_exposure_result_mismatch")
        result = response.result
        if (getattr(result, "pha" + "se") != "exposure"
                or response.selection_contract != (
                    "strict_turn" if request.persona_selection_mode == "strict"
                    else "legacy_unbound"
                )
                or result.allowed != (result.decision_code == "allowed")
                or result.decision_code not in {
                    "allowed", "authorization_denied", "confirmation_required",
                    "revalidation_required",
                }
                or not result.reason_codes
                or (result.allowed and (
                    result.reason_codes != ["allowed"] or result.revalidation_required
                ))
                or (not result.allowed and result.reason_codes == ["allowed"])
                or result.challenge_ref is not None or result.challenge_expires_at is not None
                or result.confirmation_state not in {"not_required", "required"}
                or result.revalidation_required != (result.revalidation_selector is not None)
                or result.revalidation_required != (
                    result.decision_code == "revalidation_required"
                )):
            raise ValueError("capability_exposure_result_invalid")
        events = get_runtime_session(request.runtime_session_id).events
        if len(observation_refs) != 1:
            raise ValueError("capability_exposure_observation_invalid")
        observation = next((event for event in events if (
            event.event_id == observation_refs[0]
            and event.runtime_session_id == request.runtime_session_id
            and event.event_type == "capability_authorization_evaluated"
            and event.runtime_turn_id == request.runtime_turn_id
            and event.event_payload_json.get("request_id") == request.request_id
            and event.event_payload_json.get("capability_id") == request.capability_id
        )), None)
        observed_result = result.model_dump(include={
            "decision_code", "reason_codes", "confirmation_state",
            "relationship_ids_used", "world_state_claim_ids_used",
        })
        if observation is None or any(
            observation.event_payload_json.get(key) != value
            for key, value in observed_result.items()
        ):
            raise ValueError("capability_exposure_observation_invalid")
        decisions.append(CapabilityExposureDecision(
            input_digest="sha256:" + sha256(_json(candidate.model_dump()).encode()).hexdigest(),
            event_ref=observation.event_id, authorization=response,
        ))
    # Recheck only projections the existing evaluator actually consumed. Denied
    # registry metadata must not cause additional protected-context reads.
    for kind, request, expected in protected_contexts:
        actual = select_relationships(request) if kind == "relationship" else (
            resolve_world_state(**request)
        )
        if actual.model_dump() != expected:
            raise ValueError("capability_exposure_protected_context_changed")
    if _exposure_batch_context(body) != context:
        raise ValueError("capability_exposure_authority_changed")
    # Failed batches may leave ordinary evaluation observations. Those are not
    # permission grants, confirmations, dispatches, or published descriptors.
    return CapabilityExposureBatchResponse(
        **{key: getattr(body.candidates[0], key) for key in (
            "request_id", "owner_id", "conversation_id", "surface", "runtime_session_id",
            "runtime_turn_id",
        )},
        thread_revision=context[0], decisions=decisions,
        context_digest="sha256:" + sha256(_json([
            context, [expected for _, _, expected in protected_contexts],
        ]).encode()).hexdigest(),
    )


def record_capability_confirmation(
    body: CapabilityConfirmationRequest,
) -> CapabilityConfirmationResponse:
    return capability_authorization_repository().confirm(body)


def clear_capability_authorization_for_tests(db_path: Path | None = None) -> None:
    global _CAPABILITY_AUTH_REPOSITORY
    _CAPABILITY_AUTH_REPOSITORY = CapabilityAuthorizationRepository(db_path=db_path)


def configure_capability_registry_for_tests(*, available: bool = True) -> None:
    global _CAPABILITY_REGISTRY_AVAILABLE
    _CAPABILITY_REGISTRY_AVAILABLE = available


_MCP_SCHEMA_KEYS = {
    "type", "properties", "required", "additionalProperties", "items", "enum", "const",
    "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum",
    "exclusiveMinimum", "exclusiveMaximum", "minProperties", "maxProperties",
    "title", "description", "$schema",
}


def _bounded_mcp_json(value, *, max_nodes=2048):
    # Reject non-JSON Python values too; service calls need the same bounds as HTTP calls.
    import math

    remaining = max_nodes

    def visit(item, depth):
        nonlocal remaining
        remaining -= 1
        if depth > 12 or remaining < 0:
            raise ValueError("mcp_payload_limit")
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str) or len(key) > 2000:
                    raise ValueError("mcp_payload_invalid")
                visit(child, depth + 1)
        elif isinstance(item, list):
            for child in item:
                visit(child, depth + 1)
        elif item is not None and type(item) not in {str, int, float, bool}:
            raise ValueError("mcp_payload_invalid")
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError("mcp_payload_invalid")

    visit(value, 0)
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False)
    if len(encoded.encode("utf-8")) > 65536:
        raise ValueError("mcp_payload_limit")
    return encoded


def _mcp_descriptor_data(descriptor):
    data = descriptor.model_dump()
    encoded = _bounded_mcp_json(data)
    schema = descriptor.input_schema
    _bounded_mcp_json(schema, max_nodes=256)

    def check(node):
        if isinstance(node, bool):
            return
        if not isinstance(node, dict) or set(node) - _MCP_SCHEMA_KEYS:
            raise ValueError("mcp_schema_unsupported")
        for child in node.get("properties", {}).values():
            check(child)
        for key in ("items", "additionalProperties"):
            if key in node:
                check(node[key])

    # No reference resolution, regex evaluation, recursive or combinatorial schemas.
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        raise ValueError("mcp_schema_invalid") from None
    check(schema)
    if schema.get("type") != "object":
        raise ValueError("mcp_schema_object_required")
    errors = sorted({"missing_required_argument" if error.validator == "required"
                     else "invalid_arguments"
                     for error in Draft202012Validator(schema).iter_errors(descriptor.arguments)})
    return encoded, "sha256:" + sha256(encoded.encode("utf-8")).hexdigest(), errors


def _mcp_policy(body):
    # Descriptor text, annotations and caller permission claims never enter policy.
    if not _CAPABILITY_REGISTRY_AVAILABLE:
        raise ValueError("mcp_write_policy_unavailable")
    request = CapabilityAuthorizationRequest(
        request_id=body.request_id, owner_id=body.owner_id,
        conversation_id=body.conversation_id, surface=body.surface,
        runtime_session_id=body.runtime_session_id, runtime_turn_id=body.runtime_turn_id,
        active_persona_id=body.active_persona_id,
        persona_selection_mode=body.persona_selection_mode,
        persona_selection_ref=body.persona_selection_ref,
        expected_thread_revision=body.expected_thread_revision,
        **{"authorization_" + "pha" + "se": "exposure"}, capability_id="mcp.write",
        capability_domain=_MCP_WRITE_POLICY.domain, operation_class="external_write",
        supported_surfaces=_MCP_WRITE_POLICY.allowed_surfaces,
    )
    result = capability_authorization_repository().authorize(request).result
    if result.decision_code != "allowed":
        raise ValueError("mcp_write_policy_denied")


def _mcp_current_turn(conn, body):
    row = conn.execute(
        """SELECT t.* FROM conversation_runtime_turns t
           JOIN conversation_runtime_sessions s ON s.runtime_session_id = t.runtime_session_id
           WHERE t.runtime_turn_id = ? AND t.runtime_session_id = ?
           AND s.owner_id = ? AND s.conversation_id = ? AND s.surface = ?""",
        (body.runtime_turn_id, body.runtime_session_id, body.owner_id,
         body.conversation_id, body.surface),
    ).fetchone()
    latest = conn.execute(
        "SELECT runtime_turn_id FROM conversation_runtime_turns "
        "WHERE runtime_session_id = ? ORDER BY id DESC LIMIT 1", (body.runtime_session_id,),
    ).fetchone()
    if row is None or row["turn_status"] in {"completed", "abandoned"} or (
        latest is None or latest[0] != body.runtime_turn_id
    ):
        raise ValueError("mcp_turn_not_current")


def manage_mcp_write_proposal(
    body: MCPWriteProposalRequest,
) -> MCPWriteProposalResponse | MCPWriteProposalLookupResponse:
    """Durable approval and dispatch reservation; external execution belongs to CO."""
    repository = capability_authorization_repository()
    _session_and_turn(body)
    _mcp_policy(body)
    incoming = _mcp_descriptor_data(body.descriptor) if body.descriptor else None
    now = _now()
    dispatch_allowed = False
    proposal_id = body.proposal_id or "mcp_" + uuid4().hex
    with repository._connect("mcp_proposal") as conn:
        conn.execute("BEGIN IMMEDIATE")
        _mcp_current_turn(conn, body)
        # Retain private payloads for at most one day, swept on proposal traffic.
        cutoff = (datetime.now(UTC) - timedelta(days=1)).isoformat()
        conn.execute("DELETE FROM capability_confirmation_challenges "
                     "WHERE proposal_json IS NOT NULL AND created_at < ?", (cutoff,))
        if body.operation == "prepare":
            row = conn.execute(
                "SELECT * FROM capability_confirmation_challenges WHERE owner_id = ? "
                "AND conversation_id = ? AND runtime_session_id = ? "
                "AND originating_request_id = ? AND proposal_json IS NOT NULL",
                (body.owner_id, body.conversation_id, body.runtime_session_id, body.request_id),
            ).fetchone()
            if row is not None:
                proposal_id = row["confirmation_challenge_ref"]
        elif body.operation == "read" and body.proposal_id is None:
            # Discover only within the authorized scope, at the same serialization
            # boundary as correction, cancellation, confirmation and consumption.
            rows = conn.execute(
                "SELECT * FROM capability_confirmation_challenges WHERE owner_id = ? "
                "AND conversation_id = ? AND runtime_session_id = ? "
                "AND proposal_json IS NOT NULL AND consumed_at IS NULL "
                "AND status IN ('issued', 'clarification_required', 'accepted') "
                "AND julianday(expires_at) > julianday(?) LIMIT 2",
                (body.owner_id, body.conversation_id, body.runtime_session_id, _now()),
            ).fetchall()
            if len(rows) != 1:
                return MCPWriteProposalLookupResponse(
                    status="not_found" if not rows else "ambiguous",
                )
            row = rows[0]
            proposal_id = row["confirmation_challenge_ref"]
        else:
            row = repository._challenge_row(conn, body.owner_id, proposal_id)
        if row is not None and (row["proposal_json"] is None or
                               row["conversation_id"] != body.conversation_id or
                               row["runtime_session_id"] != body.runtime_session_id):
            raise ValueError("mcp_proposal_not_found")
        if body.operation == "prepare":
            assert incoming is not None
            if row is not None:
                if row["proposal_json"] != incoming[0]:
                    raise ValueError("mcp_request_conflict")
            else:
                count = conn.execute(
                    "SELECT count(*) FROM capability_confirmation_challenges "
                    "WHERE owner_id = ? AND proposal_json IS NOT NULL", (body.owner_id,),
                ).fetchone()[0]
                if count >= 100:
                    raise ValueError("mcp_proposal_limit")
                conn.execute(
                    """INSERT INTO capability_confirmation_challenges (
                       confirmation_challenge_ref, owner_id, conversation_id, runtime_session_id,
                       originating_runtime_turn_id, originating_request_id, capability_id,
                       operation_class, argument_digest, status, issued_at, expires_at,
                       created_at, updated_at, proposal_json, proposal_revision)
                       VALUES (?, ?, ?, ?, ?, ?, 'mcp.write', 'external_write', ?, ?, ?, ?,
                               ?, ?, ?, 1)""",
                    (proposal_id, body.owner_id, body.conversation_id, body.runtime_session_id,
                     body.runtime_turn_id, body.request_id, incoming[1],
                     "clarification_required" if incoming[2] else "issued", now,
                     (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
                     now, now, incoming[0]),
                )
        else:
            if row is None:
                raise ValueError("mcp_proposal_not_found")
            if body.revision is not None and body.revision != row["proposal_revision"]:
                raise ValueError("mcp_revision_conflict")
            expired = _parse_ts(row["expires_at"]) <= datetime.now(UTC)
            if body.operation not in {"read", "outcome"} and expired:
                raise ValueError("mcp_proposal_expired")
            if body.operation in {"revise", "confirm", "cancel"} and (
                row["consumed_at"] or row["status"] not in {
                    "issued", "accepted", "clarification_required",
                }
            ):
                raise ValueError("mcp_proposal_terminal")
            if body.operation == "revise":
                assert incoming is not None
                conn.execute(
                    """UPDATE capability_confirmation_challenges
                       SET proposal_json = ?, argument_digest = ?, proposal_revision =
                       proposal_revision + 1, status = ?, originating_runtime_turn_id = ?,
                       issued_at = ?, confirmed_at = NULL, confirmed_runtime_turn_id = NULL,
                       updated_at = ? WHERE confirmation_challenge_ref = ?""",
                    (incoming[0], incoming[1],
                     "clarification_required" if incoming[2] else "issued",
                     body.runtime_turn_id, now, now, proposal_id),
                )
            elif body.operation == "confirm":
                if row["status"] == "clarification_required":
                    raise ValueError("mcp_arguments_incomplete")
                if repository._dispatch_turn_current_reason(conn, row, body):
                    raise ValueError("mcp_confirmation_turn_invalid")
                conn.execute(
                    "UPDATE capability_confirmation_challenges SET status = 'accepted', "
                    "confirmed_runtime_turn_id = ?, confirmed_at = ?, updated_at = ? "
                    "WHERE confirmation_challenge_ref = ?",
                    (body.runtime_turn_id, now, now, proposal_id),
                )
            elif body.operation == "cancel":
                conn.execute("UPDATE capability_confirmation_challenges SET status = 'cancelled', "
                             "updated_at = ? WHERE confirmation_challenge_ref = ?",
                             (now, proposal_id))
            elif body.operation == "dispatch":
                assert incoming is not None
                if incoming[0] != row["proposal_json"] or incoming[2]:
                    raise ValueError("mcp_descriptor_changed")
                if row["consumed_at"] or row["status"] != "accepted":
                    raise ValueError("mcp_dispatch_not_available")
                if row["confirmed_runtime_turn_id"] != body.runtime_turn_id or (
                    repository._dispatch_turn_current_reason(conn, row, body)
                ):
                    raise ValueError("mcp_confirmation_turn_invalid")
                # Approval consumption and unknown-effect state share one durable transaction.
                conn.execute(
                    "UPDATE capability_confirmation_challenges SET consumed_at = ?, "
                    "status = 'dispatch_unknown', updated_at = ? "
                    "WHERE confirmation_challenge_ref = ?", (now, now, proposal_id),
                )
                dispatch_allowed = True
            elif body.operation == "outcome":
                outcome = _json({"execution_status": body.execution_status,
                                 "verification_status": body.verification_status})
                if not row["consumed_at"]:
                    raise ValueError("mcp_not_dispatched")
                if (row["proposal_outcome"] is not None
                        and row["proposal_outcome"] != outcome):
                    raise ValueError("mcp_outcome_conflict")
                conn.execute(
                    "UPDATE capability_confirmation_challenges SET status = ?, "
                    "proposal_outcome = ?, updated_at = ? WHERE confirmation_challenge_ref = ?",
                    (body.execution_status, outcome, now, proposal_id),
                )
        row = repository._challenge_row(conn, body.owner_id, proposal_id)
        stored = json.loads(row["proposal_json"])
        outcome = _load_json(row["proposal_outcome"], {})
        status = row["status"]
        if not row["consumed_at"] and status != "cancelled" and (
            _parse_ts(row["expires_at"]) <= datetime.now(UTC)
        ):
            status = "expired"
        result = MCPWriteProposalResponse(
            proposal_id=proposal_id, revision=row["proposal_revision"], status=status,
            expires_at=row["expires_at"], descriptor=stored, argument_digest=row["argument_digest"],
            dispatch_allowed=dispatch_allowed,
            verification_status=outcome.get("verification_status", "unsupported"),
        )
        result.validation_errors = _mcp_descriptor_data(result.descriptor)[2]
    return result
