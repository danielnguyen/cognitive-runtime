from __future__ import annotations

from fastapi import FastAPI, HTTPException, Path, Query, Request
from models import (
    ActionAuthorityDecisionRequest,
    ActionAuthorityDecisionResponse,
    ActionFlowDecisionRequest,
    ActionFlowDecisionResponse,
    ActionSummaryRequest,
    ActionSummaryResponse,
    CapabilityAuthorizationRequest,
    CapabilityAuthorizationResponse,
    CapabilityConfirmationRequest,
    CapabilityConfirmationResponse,
    CapabilityDiscoveryRequest,
    CapabilityDiscoveryResponse,
    CapabilityExposureBatchRequest,
    CapabilityExposureBatchResponse,
    CapabilityMatchRequest,
    CapabilityMatchResponse,
    ClaimCalibrationEvaluateRequest,
    ClaimCalibrationEvaluateResponse,
    ClaimSupportEvaluateRequest,
    ClaimSupportEvaluateResponse,
    CompanionPolicyCompileRequest,
    CompanionPolicyCompileResponse,
    CompanionProfileActiveResponse,
    ContinuationSelectionRequest,
    ContinuationSelectionResponse,
    EvidenceNextStepSelectRequest,
    EvidenceNextStepSelectResponse,
    EvidencePlanCompileRequest,
    EvidencePlanCompileResponse,
    EvidenceShapeDeriveRequest,
    EvidenceShapeDeriveResponse,
    EvidenceSufficiencyEvaluateRequest,
    EvidenceSufficiencyEvaluateResponse,
    EvidenceTerminalEvaluateRequest,
    EvidenceTerminalEvaluateResponse,
    EvidenceTerminalEvaluateResponseV2,
    HumanCompatibilityDiagnosticsRequest,
    HumanCompatibilityDiagnosticsResponse,
    HumanCompatibilityReviewRequest,
    HumanCompatibilityReviewResponse,
    InteractionContractValidateRequest,
    InteractionContractValidateResponse,
    InteractionGovernanceEvaluateRequest,
    InteractionGovernanceEvaluateResponse,
    InterruptEvaluateRequest,
    InterruptEvaluateResponse,
    InterruptExecutionRequest,
    InterruptExecutionResponse,
    InterruptLifecycleDebugResponse,
    MemoryHygieneEvaluateRequest,
    MemoryHygieneEvaluateResponse,
    PersonaContainmentEvaluateRequest,
    PersonaContainmentEvaluateResponse,
    PrivacyContextEvaluateRequest,
    PrivacyContextEvaluateResponse,
    RelationshipDiagnosticsResponse,
    RelationshipEdgeConfirmRequest,
    RelationshipEdgeResponse,
    RelationshipEdgeRevokeRequest,
    RelationshipEdgeUpsertRequest,
    RelationshipEntityResponse,
    RelationshipEntityUpsertRequest,
    RelationshipGraphDiagnosticsRequest,
    RelationshipSelectRequest,
    RelationshipSelectResponse,
    RepairSimulateRequest,
    RepairSimulateResponse,
    RestraintEvaluateRequest,
    RestraintEvaluateResponse,
    RetirementReservationCancelRequest,
    RetirementReservationCancelResponse,
    RetirementReservationFinalizeRequest,
    RetirementReservationFinalizeResponse,
    RetirementReservationRequest,
    RetirementReservationResponse,
    RuntimeIdentityResolveRequest,
    RuntimeIdentityResolveRequestV2,
    RuntimeIdentityResolveResponse,
    RuntimeIdentityResolveResponseV2,
    RuntimeOverlayResponse,
    RuntimePresenceEvaluateRequest,
    RuntimePresenceEvaluateResponse,
    RuntimeSessionDiagnosticsResponse,
    RuntimeSessionResolveRequest,
    RuntimeSessionResponse,
    RuntimeStateResetRequest,
    RuntimeStateResetResponse,
    RuntimeStateResolveRequest,
    RuntimeStateResponse,
    RuntimeStateUpdateRequest,
    RuntimeThreadProjection,
    RuntimeThreadResolveRequest,
    RuntimeTimingEvaluateRequest,
    RuntimeTimingEvaluateResponse,
    RuntimeTurnCompleteRequest,
    RuntimeTurnResponse,
    RuntimeTurnsReconcileRequest,
    RuntimeTurnsReconcileResponse,
    RuntimeTurnStartRequest,
    RuntimeTurnUpdateRequest,
    SceneOverrideRequest,
    SceneOverrideResponse,
    ScenePolicyDetail,
    SceneResolveRequest,
    SceneResolveResponse,
    SituatedPresenceEvaluateRequest,
    SituatedPresenceEvaluateResponse,
    SocialContextDiagnosticsRequest,
    SocialContextDiagnosticsResponse,
    SocialContextItemResponse,
    SocialContextItemUpsertRequest,
    SocialContextUsageEventRecordRequest,
    SocialContextUsageEventResponse,
    SurfacePresencePublishRequest,
    SurfacePresencePublishResponse,
    SurfacePresenceReadRequest,
    SurfacePresenceReadResponse,
    WorldStateClaimResponse,
    WorldStateClaimUpsertRequest,
    WorldStateClaimVerifyRequest,
    WorldStateDiagnosticsRequest,
    WorldStateDiagnosticsResponse,
    WorldStateResolveRequest,
    WorldStateResolveResponse,
)
from services.capability_authorization import (
    authorize_capability,
    authorize_capability_exposure_batch,
    compose_action_summary,
    decide_action_authority,
    decide_action_flow,
    discover_registered_capabilities,
    match_registered_capability,
    record_capability_confirmation,
)
from services.claim_calibration import evaluate_claim_calibration, evaluate_claim_support
from services.companion_contracts import companion_contracts_repository
from services.companion_policy import (
    active_profile,
    companion_policy_state,
    compile_policy,
    resolve_interaction_contract,
    resolve_scene,
)
from services.evidence_next_steps import (
    evaluate_evidence_terminal,
    evaluate_evidence_terminal_v2,
    select_evidence_next_step,
)
from services.evidence_planning import compile_evidence_plan
from services.evidence_shape import derive_evidence_shape
from services.evidence_sufficiency import evaluate_evidence_sufficiency
from services.human_compatibility import (
    get_human_compatibility_diagnostics,
    submit_human_compatibility_review,
)
from services.interaction_diagnostics import (
    simulate_repair_text,
    summarize_text,
    validate_interaction_text,
)
from services.interaction_governance import evaluate_interaction_governance
from services.interrupt_policy import (
    InterruptHistoryInvalid,
    evaluate_interrupt_policy,
    execute_interrupt,
    interrupt_debug,
)
from services.memory_hygiene import evaluate_memory_hygiene
from services.persona_containment import evaluate_persona_containment
from services.privacy_context import evaluate_privacy_context
from services.relationships import (
    confirm_relationship_edge,
    get_relationship_diagnostics,
    get_relationship_edge,
    get_relationship_entity,
    revoke_relationship_edge,
    select_relationships,
    upsert_relationship_edge,
    upsert_relationship_entity,
)
from services.restraint import evaluate_restraint
from services.runtime_identity import resolve_runtime_identity, resolve_runtime_identity_v2
from services.runtime_state import (
    build_overlay,
    cancel_runtime_retirement,
    complete_turn,
    evaluate_runtime_presence,
    evaluate_runtime_timing,
    finalize_runtime_retirement,
    get_runtime_session,
    reconcile_interrupted_turns,
    record_runtime_event,
    reserve_runtime_retirement,
    reset_state,
    resolve_runtime_session,
    resolve_runtime_thread,
    resolve_state,
    runtime_state_repository,
    select_runtime_continuation,
    start_turn,
    update_state,
    update_turn,
)
from services.situated_presence import evaluate_situated_presence
from services.social_context import (
    get_social_context_diagnostics,
    record_social_context_usage_event,
    upsert_social_context_item,
)
from services.world_state import (
    get_world_state_diagnostics,
    resolve_world_state,
    upsert_world_state_claim,
    verify_world_state_claim,
)

app = FastAPI(title="Cognitive Runtime", version="0.1.0")


@app.post("/v1/runtime/surface-presence/publish", response_model=SurfacePresencePublishResponse)
async def publish_surface_presence(body: SurfacePresencePublishRequest):
    from services.runtime_state import runtime_state_repository

    try:
        return runtime_state_repository().publish_surface_presence(body)
    except Exception as exc:
        status = 409 if isinstance(exc, RuntimeError) else 503
        raise HTTPException(status_code=status,
                            detail="surface_presence_publication_rejected") from None


@app.post("/v1/runtime/surface-presence/read", response_model=SurfacePresenceReadResponse)
async def read_surface_presence(body: SurfacePresenceReadRequest):
    from services.runtime_state import runtime_state_repository

    try:
        return runtime_state_repository().read_surface_presence(body)
    except RuntimeError as exc:
        status = 400 if str(exc) == "surface_presence_cursor_invalid" else 503
        raise HTTPException(status_code=status, detail=str(exc) if status == 400
                            else "surface_presence_unavailable") from None
    except Exception:
        raise HTTPException(status_code=503, detail="surface_presence_unavailable") from None


_RELATIONSHIP_DOMAIN_ERROR_STATUS = {
    "relationship_source_refs_required": 400,
    "model_inference_cannot_create_active_relationship": 400,
    "model_inference_socialish_relationship_requires_confirmation": 400,
    "relationship_confirmation_evidence_required": 400,
    "social_context_source_refs_required": 400,
    "trusted_provenance_required_for_active_socialish_relationship": 403,
    "relationship_entity_not_found": 404,
    "relationship_edge_not_found": 404,
    "social_context_item_not_found": 404,
    "relationship_edge_status_not_confirmable": 409,
    "social_context_requires_approved_relationship_edge": 409,
}

_WORLD_STATE_ERROR_STATUS = {
    "invalid_verification_source": 400,
    "invalid_verification_authority": 400,
    "invalid_verification_freshness": 400,
    "trusted_verifier_required": 400,
    "unknown_trusted_verifier": 400,
    "verification_source_mismatch": 400,
    "verification_source_ref_not_allowed": 403,
    "verification_authority_escalation": 403,
    "verification_confidence_escalation": 403,
    "verification_freshness_escalation": 403,
    "verification_ttl_escalation": 403,
    "verification_revalidation_interval_escalation": 403,
    "verification_timestamp_invalid": 400,
    "verification_timestamp_in_future": 400,
    "verification_expiry_escalation": 403,
    "verification_domain_not_allowed": 403,
    "verification_selector_not_allowed": 403,
    "trusted_verifier_registry_invalid": 500,
    "runtime_session_mismatch": 400,
    "runtime_turn_session_mismatch": 400,
    "expected_value_mismatch": 409,
    "world_state_claim_superseded": 409,
    "world_state_claim_expired": 409,
    "world_state_claim_conflicted": 409,
    "runtime_session_not_found": 404,
    "runtime_turn_not_found": 404,
    "world_state_claim_not_found": 404,
}

_CAPABILITY_ERROR_STATUS = {
    "mcp_proposal_required": 409,
    "trusted_verifier_registry_invalid": 500,
    "runtime_session_mismatch": 400,
    "runtime_turn_session_mismatch": 400,
    "confirmation_challenge_mismatch": 400,
    "confirmation_turn_not_distinct": 400,
    "confirmation_turn_not_current": 409,
    "confirmation_challenge_rejected": 409,
    "runtime_session_not_found": 404,
    "runtime_turn_not_found": 404,
    "confirmation_challenge_not_found": 404,
    "confirmation_challenge_expired": 409,
    "confirmation_challenge_consumed": 409,
}

_CLAIM_CALIBRATION_ERROR_STATUS = {
    "runtime_session_mismatch": 400,
    "runtime_turn_session_mismatch": 400,
    "runtime_session_not_found": 404,
    "runtime_turn_not_found": 404,
}

_EVIDENCE_SUFFICIENCY_ERROR_STATUS = {
    "runtime_session_mismatch": 400,
    "runtime_turn_session_mismatch": 400,
    "runtime_session_not_found": 404,
    "runtime_turn_not_found": 404,
}

_EVIDENCE_NEXT_STEP_ERROR_STATUS = {
    "runtime_session_mismatch": 400,
    "runtime_turn_session_mismatch": 400,
    "evidence_sufficiency_association_mismatch": 400,
    "evidence_sufficiency_event_invalid": 400,
    "evaluated_requirements_mismatch": 400,
    "current_acquisition_premise_mismatch": 400,
    "runtime_session_not_found": 404,
    "runtime_turn_not_found": 404,
    "evidence_sufficiency_evaluation_not_found": 404,
}

_EVIDENCE_PLANNING_ERROR_STATUS = {
    "runtime_session_mismatch": 400,
    "runtime_turn_session_mismatch": 400,
    "runtime_session_not_found": 404,
    "runtime_turn_not_found": 404,
}

_EVIDENCE_SHAPE_ERROR_STATUS = {
    "runtime_session_mismatch": 400,
    "runtime_turn_session_mismatch": 400,
    "runtime_session_not_found": 404,
    "runtime_turn_not_found": 404,
}

_RUNTIME_STATE_ERROR_STATUS = {
    "runtime_timing_inputs_invalid": 503,
    "runtime_session_mismatch": 400,
    "runtime_session_transition_invalid": 400,
    "runtime_retirement_reservation_conflict": 409,
    "runtime_retirement_reservation_invariant_conflict": 409,
    "runtime_retirement_reservation_not_found": 404,
    "runtime_retirement_reservation_revision_conflict": 409,
    "runtime_thread_contended": 409,
    "runtime_thread_retirement_reserved": 409,
    "runtime_thread_revision_conflict": 409,
    "runtime_thread_unavailable": 503,
    "runtime_turn_not_current": 409,
    "runtime_turn_session_mismatch": 400,
    "runtime_session_not_found": 404,
    "runtime_turn_not_found": 404,
}


def _relationship_domain_http_error(exc: RuntimeError) -> HTTPException | None:
    detail = str(exc)
    status_code = _RELATIONSHIP_DOMAIN_ERROR_STATUS.get(detail)
    if status_code is None:
        return None
    return HTTPException(status_code=status_code, detail=detail)


def _bounded_http_error(exc: RuntimeError, status_map: dict[str, int]) -> HTTPException | None:
    detail = str(exc)
    status_code = status_map.get(detail)
    if status_code is None:
        return None
    return HTTPException(status_code=status_code, detail=detail)


def _runtime_state_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, RuntimeError):
        detail = str(exc)
        status_code = _RUNTIME_STATE_ERROR_STATUS.get(detail)
        if status_code is not None:
            return HTTPException(status_code=status_code, detail=detail)
    return HTTPException(status_code=503, detail="runtime_state_persistence_unavailable")


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "cognitive-runtime"}


@app.post("/v1/runtime/state/resolve", response_model=RuntimeStateResponse)
async def resolve_runtime_state(body: RuntimeStateResolveRequest) -> RuntimeStateResponse:
    state = resolve_state(
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
    )
    return RuntimeStateResponse(runtime_state=state)


@app.post("/v1/runtime/sessions/resolve", response_model=RuntimeSessionResponse)
async def resolve_runtime_session_endpoint(
    body: RuntimeSessionResolveRequest,
) -> RuntimeSessionResponse:
    try:
        session = resolve_runtime_session(
            request_id=body.request_id,
            owner_id=body.owner_id,
            conversation_id=body.conversation_id,
            surface=body.surface,
            surface_session_id=body.surface_session_id,
            active_mode=body.active_mode,
        )
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None
    return RuntimeSessionResponse(runtime_session=session)


@app.post("/v1/runtime/threads/resolve", response_model=RuntimeThreadProjection)
async def resolve_runtime_thread_endpoint(
    body: RuntimeThreadResolveRequest,
) -> RuntimeThreadProjection:
    try:
        return resolve_runtime_thread(
            owner_id=body.owner_id,
            conversation_id=body.conversation_id,
        )
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None


@app.post(
    "/v1/runtime/presence/evaluate",
    response_model=RuntimePresenceEvaluateResponse,
)
async def evaluate_runtime_presence_endpoint(
    body: RuntimePresenceEvaluateRequest,
) -> RuntimePresenceEvaluateResponse:
    try:
        return evaluate_runtime_presence(body)
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None


@app.post(
    "/v1/runtime/timing/evaluate",
    response_model=RuntimeTimingEvaluateResponse,
)
async def evaluate_runtime_timing_endpoint(
    body: RuntimeTimingEvaluateRequest,
) -> RuntimeTimingEvaluateResponse:
    try:
        return evaluate_runtime_timing(body)
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None


@app.post(
    "/v1/runtime/continuations/select",
    response_model=ContinuationSelectionResponse,
)
async def select_runtime_continuation_endpoint(
    body: ContinuationSelectionRequest,
) -> ContinuationSelectionResponse:
    try:
        return select_runtime_continuation(body)
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None


@app.post(
    "/v1/runtime/retirements/reserve",
    response_model=RetirementReservationResponse,
    response_model_exclude_none=True,
)
async def reserve_runtime_retirement_endpoint(
    body: RetirementReservationRequest,
) -> RetirementReservationResponse:
    try:
        return reserve_runtime_retirement(body)
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None


@app.post(
    "/v1/runtime/retirements/cancel",
    response_model=RetirementReservationCancelResponse,
)
async def cancel_runtime_retirement_endpoint(
    body: RetirementReservationCancelRequest,
) -> RetirementReservationCancelResponse:
    try:
        return cancel_runtime_retirement(body)
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None


@app.post(
    "/v1/runtime/retirements/finalize",
    response_model=RetirementReservationFinalizeResponse,
)
async def finalize_runtime_retirement_endpoint(
    body: RetirementReservationFinalizeRequest,
) -> RetirementReservationFinalizeResponse:
    try:
        return finalize_runtime_retirement(body)
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None


@app.get(
    "/v1/runtime/sessions/{runtime_session_id}",
    response_model=RuntimeSessionDiagnosticsResponse,
)
async def runtime_session_diagnostics(
    runtime_session_id: str,
) -> RuntimeSessionDiagnosticsResponse:
    try:
        return get_runtime_session(runtime_session_id)
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None


@app.post("/v1/runtime/turns/start", response_model=RuntimeTurnResponse)
async def runtime_turn_start(body: RuntimeTurnStartRequest) -> RuntimeTurnResponse:
    try:
        session, turn, event = start_turn(
            request_id=body.request_id,
            owner_id=body.owner_id,
            conversation_id=body.conversation_id,
            surface=body.surface,
            surface_session_id=body.surface_session_id,
            active_mode=body.active_mode,
            input_message_id=body.input_message_id,
            intent_class=body.intent_class,
            timing_policy=body.timing_policy,
            restraint_policy=body.restraint_policy,
            continuation_state=body.continuation_state,
            expected_thread_revision=body.expected_thread_revision,
            surface_presence_state=body.surface_presence_state,
        )
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None
    return RuntimeTurnResponse(runtime_session=session, runtime_turn=turn, event=event)


@app.post("/v1/runtime/turns/update", response_model=RuntimeTurnResponse)
async def runtime_turn_update(body: RuntimeTurnUpdateRequest) -> RuntimeTurnResponse:
    try:
        session, turn, event = update_turn(
            request_id=body.request_id,
            runtime_session_id=body.runtime_session_id,
            runtime_turn_id=body.runtime_turn_id,
            turn_status=body.turn_status,
            timing_policy=body.timing_policy,
            restraint_policy=body.restraint_policy,
            continuation_state=body.continuation_state,
        )
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None
    return RuntimeTurnResponse(runtime_session=session, runtime_turn=turn, event=event)


@app.post("/v1/runtime/turns/complete", response_model=RuntimeTurnResponse)
async def runtime_turn_complete(body: RuntimeTurnCompleteRequest) -> RuntimeTurnResponse:
    try:
        session, turn, event = complete_turn(
            request_id=body.request_id,
            runtime_session_id=body.runtime_session_id,
            runtime_turn_id=body.runtime_turn_id,
            turn_status=body.turn_status,
            continuation_state=body.continuation_state,
            session_transition=body.session_transition,
            assistant_message_id=body.assistant_message_id,
            response_continuation_state=body.response_continuation_state,
        )
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None
    return RuntimeTurnResponse(runtime_session=session, runtime_turn=turn, event=event)


@app.post(
    "/v1/runtime/turns/reconcile-interrupted",
    response_model=RuntimeTurnsReconcileResponse,
)
async def runtime_turns_reconcile(
    body: RuntimeTurnsReconcileRequest,
) -> RuntimeTurnsReconcileResponse:
    try:
        count = reconcile_interrupted_turns(request_id=body.request_id)
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None
    return RuntimeTurnsReconcileResponse(interrupted_count=count)


@app.post(
    "/v1/runtime/human-compatibility/review",
    response_model=HumanCompatibilityReviewResponse,
)
async def runtime_human_compatibility_review(
    body: HumanCompatibilityReviewRequest,
) -> HumanCompatibilityReviewResponse:
    return submit_human_compatibility_review(body)


@app.post(
    "/v1/runtime/human-compatibility/diagnostics",
    response_model=HumanCompatibilityDiagnosticsResponse,
)
async def runtime_human_compatibility_diagnostics(
    body: HumanCompatibilityDiagnosticsRequest,
) -> HumanCompatibilityDiagnosticsResponse:
    return get_human_compatibility_diagnostics(body)


@app.post("/v1/runtime/state/update", response_model=RuntimeStateResponse)
async def update_runtime_state(body: RuntimeStateUpdateRequest) -> RuntimeStateResponse:
    state = update_state(
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
        updates=body.updates,
    )
    return RuntimeStateResponse(runtime_state=state)


@app.post("/v1/runtime/state/reset", response_model=RuntimeStateResetResponse)
async def reset_runtime_state(body: RuntimeStateResetRequest) -> RuntimeStateResetResponse:
    state = reset_state(
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
    )
    return RuntimeStateResetResponse(runtime_state=state, reset=True)


@app.post("/v1/runtime/overlay", response_model=RuntimeOverlayResponse)
async def runtime_overlay(body: RuntimeStateResolveRequest) -> RuntimeOverlayResponse:
    state = resolve_state(
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
    )
    overlay, omission_reason = build_overlay(state)
    return RuntimeOverlayResponse(
        runtime_state=state,
        overlay=overlay,
        omitted=overlay is None,
        omission_reason=omission_reason,
    )


@app.post(
    "/v1/runtime/memory-hygiene/evaluate",
    response_model=MemoryHygieneEvaluateResponse,
)
async def runtime_memory_hygiene(
    body: MemoryHygieneEvaluateRequest,
) -> MemoryHygieneEvaluateResponse:
    try:
        return evaluate_memory_hygiene(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post(
    "/v1/runtime/claim-calibration/evaluate",
    response_model=ClaimCalibrationEvaluateResponse,
)
async def runtime_claim_calibration_evaluate(
    body: ClaimCalibrationEvaluateRequest,
) -> ClaimCalibrationEvaluateResponse:
    try:
        return evaluate_claim_calibration(body)
    except RuntimeError as exc:
        error = _bounded_http_error(exc, _CLAIM_CALIBRATION_ERROR_STATUS)
        if error is not None:
            raise error from exc
        raise


@app.post(
    "/v1/runtime/claim-support/evaluate",
    response_model=ClaimSupportEvaluateResponse,
)
async def runtime_claim_support_evaluate(
    body: ClaimSupportEvaluateRequest,
) -> ClaimSupportEvaluateResponse:
    try:
        return evaluate_claim_support(body)
    except RuntimeError as exc:
        error = _bounded_http_error(exc, _CLAIM_CALIBRATION_ERROR_STATUS)
        if error is not None:
            raise error from exc
        raise


@app.post(
    "/v1/runtime/evidence-shapes/derive",
    response_model=EvidenceShapeDeriveResponse,
)
async def runtime_evidence_shape_derive(
    body: EvidenceShapeDeriveRequest,
) -> EvidenceShapeDeriveResponse:
    try:
        return derive_evidence_shape(body)
    except RuntimeError as exc:
        error = _bounded_http_error(exc, _EVIDENCE_SHAPE_ERROR_STATUS)
        if error is not None:
            raise error from exc
        raise


@app.post(
    "/v1/runtime/evidence-plans/compile",
    response_model=EvidencePlanCompileResponse,
)
async def runtime_evidence_plan_compile(
    body: EvidencePlanCompileRequest,
) -> EvidencePlanCompileResponse:
    try:
        return compile_evidence_plan(body)
    except RuntimeError as exc:
        error = _bounded_http_error(exc, _EVIDENCE_PLANNING_ERROR_STATUS)
        if error is not None:
            raise error from exc
        raise


@app.post(
    "/v1/runtime/evidence-sufficiency/evaluate",
    response_model=EvidenceSufficiencyEvaluateResponse,
)
async def runtime_evidence_sufficiency_evaluate(
    body: EvidenceSufficiencyEvaluateRequest,
) -> EvidenceSufficiencyEvaluateResponse:
    try:
        return evaluate_evidence_sufficiency(body)
    except RuntimeError as exc:
        error = _bounded_http_error(exc, _EVIDENCE_SUFFICIENCY_ERROR_STATUS)
        if error is not None:
            raise error from exc
        raise


@app.post(
    "/v1/runtime/evidence-next-steps/select",
    response_model=EvidenceNextStepSelectResponse,
)
async def runtime_evidence_next_step_select(
    body: EvidenceNextStepSelectRequest,
) -> EvidenceNextStepSelectResponse:
    try:
        return select_evidence_next_step(body)
    except RuntimeError as exc:
        error = _bounded_http_error(exc, _EVIDENCE_NEXT_STEP_ERROR_STATUS)
        if error is not None:
            raise error from exc
        raise


@app.post(
    "/v1/runtime/evidence-terminal/evaluate",
    response_model=EvidenceTerminalEvaluateResponse,
)
async def runtime_evidence_terminal_evaluate(
    body: EvidenceTerminalEvaluateRequest,
) -> EvidenceTerminalEvaluateResponse:
    try:
        return evaluate_evidence_terminal(body)
    except RuntimeError as exc:
        error = _bounded_http_error(
            exc,
            {**_EVIDENCE_SUFFICIENCY_ERROR_STATUS, **_EVIDENCE_NEXT_STEP_ERROR_STATUS},
        )
        if error is not None:
            raise error from exc
        raise


@app.post(
    "/v2/runtime/evidence-terminal/evaluate",
    response_model=EvidenceTerminalEvaluateResponseV2,
)
async def runtime_evidence_terminal_evaluate_v2(
    body: EvidenceTerminalEvaluateRequest,
) -> EvidenceTerminalEvaluateResponseV2:
    try:
        return evaluate_evidence_terminal_v2(body)
    except RuntimeError as exc:
        error = _bounded_http_error(
            exc,
            {**_EVIDENCE_SUFFICIENCY_ERROR_STATUS, **_EVIDENCE_NEXT_STEP_ERROR_STATUS,
             "evidence_terminal_provenance_invalid": 409,
             "evidence_terminal_provenance_ambiguous": 409},
        )
        if error is not None:
            raise error from exc
        raise


@app.post(
    "/v1/runtime/privacy-context/evaluate",
    response_model=PrivacyContextEvaluateResponse,
)
async def runtime_privacy_context_evaluate(
    body: PrivacyContextEvaluateRequest,
) -> PrivacyContextEvaluateResponse:
    try:
        return evaluate_privacy_context(body)
    except ValueError as exc:
        detail = str(exc)
        if detail == "runtime_session_not_found":
            raise HTTPException(status_code=404, detail=detail) from exc
        if detail in {"runtime_session_mismatch", "surface_context_mismatch"}:
            raise HTTPException(status_code=400, detail=detail) from exc
        raise HTTPException(status_code=400, detail=detail) from exc
    except RuntimeError as exc:
        detail = str(exc)
        if detail == "runtime_turn_not_found":
            raise HTTPException(status_code=404, detail=detail) from exc
        if detail == "runtime_turn_session_mismatch":
            raise HTTPException(status_code=400, detail=detail) from exc
        raise


@app.post("/v1/runtime/identity/resolve", response_model=RuntimeIdentityResolveResponse)
async def runtime_identity_resolve(
    body: RuntimeIdentityResolveRequest,
) -> RuntimeIdentityResolveResponse:
    try:
        resolution = resolve_runtime_identity(body)
    except ValueError as exc:
        if body.persona_selection_mode != "strict":
            raise
        detail = str(exc)
        raise HTTPException(
            status_code=404 if detail in {"runtime_session_not_found", "runtime_turn_not_found"}
            else 409,
            detail="persona_selection_rejected",
        ) from exc
    record_runtime_event(
        runtime_session_id=resolution.runtime_session.runtime_session_id,
        runtime_turn_id=body.runtime_turn_id if body.persona_selection_mode == "strict" else None,
        event_type="identity_resolved",
        event_payload_json={
            "request_id": body.request_id,
            "active_persona_id": resolution.trace.active_persona_id,
            "persona_resolution_reason": resolution.trace.persona_resolution_reason,
            "surface_id": resolution.trace.surface_id,
            **({"persona_selection_ref": resolution.persona_selection.selection_ref}
               if resolution.persona_selection else {}),
        },
    )
    return resolution


@app.post("/v2/runtime/identity/resolve", response_model=RuntimeIdentityResolveResponseV2)
async def runtime_identity_resolve_v2(
    body: RuntimeIdentityResolveRequestV2,
) -> RuntimeIdentityResolveResponseV2:
    try:
        response = resolve_runtime_identity_v2(body)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail="persona_selection_rejected") from exc
    resolution = response.result
    record_runtime_event(
        runtime_session_id=body.runtime_session_id, runtime_turn_id=body.runtime_turn_id,
        event_type="identity_resolved",
        event_payload_json={
            "request_id": body.request_id,
            "active_persona_id": resolution.trace.active_persona_id,
            "persona_resolution_reason": resolution.trace.persona_resolution_reason,
            "surface_id": resolution.trace.surface_id,
            "persona_selection_ref": resolution.persona_selection.selection_ref,
        },
    )
    return response


@app.post("/v1/relationships/entities/upsert", response_model=RelationshipEntityResponse)
async def relationship_entity_upsert(
    body: RelationshipEntityUpsertRequest,
) -> RelationshipEntityResponse:
    entity = upsert_relationship_entity(owner_id=body.owner_id, entity=body.entity)
    return RelationshipEntityResponse(entity=entity)


@app.post("/v1/relationships/edges/upsert", response_model=RelationshipEdgeResponse)
async def relationship_edge_upsert(
    body: RelationshipEdgeUpsertRequest,
) -> RelationshipEdgeResponse:
    try:
        return upsert_relationship_edge(
            owner_id=body.owner_id,
            edge=body.edge,
            evidence=body.evidence,
        )
    except RuntimeError as exc:
        http_error = _relationship_domain_http_error(exc)
        if http_error is None:
            raise
        raise http_error from exc


@app.post("/v1/relationships/edges/confirm", response_model=RelationshipEdgeResponse)
async def relationship_edge_confirm(
    body: RelationshipEdgeConfirmRequest,
) -> RelationshipEdgeResponse:
    try:
        return confirm_relationship_edge(owner_id=body.owner_id, body=body)
    except RuntimeError as exc:
        http_error = _relationship_domain_http_error(exc)
        if http_error is None:
            raise
        raise http_error from exc


@app.post("/v1/relationships/edges/revoke", response_model=RelationshipEdgeResponse)
async def relationship_edge_revoke(
    body: RelationshipEdgeRevokeRequest,
) -> RelationshipEdgeResponse:
    try:
        return revoke_relationship_edge(owner_id=body.owner_id, body=body)
    except RuntimeError as exc:
        http_error = _relationship_domain_http_error(exc)
        if http_error is None:
            raise
        raise http_error from exc


@app.get("/v1/relationships/entities/{entity_id}", response_model=RelationshipEntityResponse)
async def relationship_entity_get(entity_id: str, owner_id: str) -> RelationshipEntityResponse:
    entity = get_relationship_entity(owner_id=owner_id, entity_id=entity_id)
    if entity is None:
        raise HTTPException(status_code=404, detail="relationship_entity_not_found")
    return RelationshipEntityResponse(entity=entity)


@app.get("/v1/relationships/edges/{relationship_id}", response_model=RelationshipEdgeResponse)
async def relationship_edge_get(relationship_id: str, owner_id: str) -> RelationshipEdgeResponse:
    relationship = get_relationship_edge(owner_id=owner_id, relationship_id=relationship_id)
    if relationship is None:
        raise HTTPException(status_code=404, detail="relationship_edge_not_found")
    return RelationshipEdgeResponse(relationship=relationship, evidence=[])


@app.post("/v1/relationships/diagnostics", response_model=RelationshipDiagnosticsResponse)
async def relationship_diagnostics(
    body: RelationshipGraphDiagnosticsRequest,
) -> RelationshipDiagnosticsResponse:
    return get_relationship_diagnostics(body)


@app.post("/v1/relationships/select", response_model=RelationshipSelectResponse)
async def relationship_select(body: RelationshipSelectRequest) -> RelationshipSelectResponse:
    try:
        return select_relationships(body)
    except (ValueError, TypeError) as exc:
        if body.persona_selection_mode != "strict":
            raise
        raise HTTPException(status_code=409, detail="relationship_authority_rejected") from exc


@app.post("/v1/social-context/items/upsert", response_model=SocialContextItemResponse)
async def social_context_item_upsert(
    body: SocialContextItemUpsertRequest,
) -> SocialContextItemResponse:
    try:
        item = upsert_social_context_item(owner_id=body.owner_id, item=body.item)
    except RuntimeError as exc:
        http_error = _relationship_domain_http_error(exc)
        if http_error is None:
            raise
        raise http_error from exc
    return SocialContextItemResponse(item=item)


@app.post("/v1/social-context/usage-events/record", response_model=SocialContextUsageEventResponse)
async def social_context_usage_event_record(
    body: SocialContextUsageEventRecordRequest,
) -> SocialContextUsageEventResponse:
    try:
        event = record_social_context_usage_event(owner_id=body.owner_id, event=body.event)
    except RuntimeError as exc:
        http_error = _relationship_domain_http_error(exc)
        if http_error is None:
            raise
        raise http_error from exc
    return SocialContextUsageEventResponse(event=event)


@app.post("/v1/social-context/diagnostics", response_model=SocialContextDiagnosticsResponse)
async def social_context_diagnostics(
    body: SocialContextDiagnosticsRequest,
) -> SocialContextDiagnosticsResponse:
    return get_social_context_diagnostics(body)


@app.post("/v1/world-state/claims/upsert", response_model=WorldStateClaimResponse)
async def world_state_claim_upsert(
    body: WorldStateClaimUpsertRequest,
) -> WorldStateClaimResponse:
    claim, transitions = upsert_world_state_claim(
        owner_id=body.owner_id,
        claim=body.claim,
    )
    return WorldStateClaimResponse(claim=claim, transitions=transitions)


@app.post("/v1/world-state/claims/verify", response_model=WorldStateClaimResponse)
async def world_state_claim_verify(
    body: WorldStateClaimVerifyRequest,
) -> WorldStateClaimResponse:
    try:
        claim, transitions = verify_world_state_claim(body)
    except RuntimeError as exc:
        http_error = _bounded_http_error(exc, _WORLD_STATE_ERROR_STATUS)
        if http_error is None:
            raise
        raise http_error from exc
    return WorldStateClaimResponse(claim=claim, transitions=transitions)


@app.post("/v1/world-state/diagnostics", response_model=WorldStateDiagnosticsResponse)
async def world_state_diagnostics(
    body: WorldStateDiagnosticsRequest,
) -> WorldStateDiagnosticsResponse:
    return get_world_state_diagnostics(
        owner_id=body.owner_id,
        include_sensitive_values=False,
    )


@app.post("/v1/world-state/resolve", response_model=WorldStateResolveResponse)
async def world_state_resolve(
    body: WorldStateResolveRequest,
) -> WorldStateResolveResponse:
    try:
        return resolve_world_state(
            request_id=body.request_id,
            owner_id=body.owner_id,
            conversation_id=body.conversation_id,
            surface=body.surface,
            runtime_session_id=body.runtime_session_id,
            active_persona_id=body.active_persona_id,
            requested_domains=body.requested_domains,
            **({key: getattr(body, key) for key in (
                "persona_selection_mode", "persona_selection_ref", "runtime_turn_id",
                "expected_thread_revision",
            )} if body.persona_selection_mode == "strict" else {}),
        )
    except (ValueError, TypeError) as exc:
        if body.persona_selection_mode != "strict":
            raise
        raise HTTPException(status_code=409, detail="world_state_authority_rejected") from exc


@app.post("/v1/capabilities/exposure-batch", response_model=CapabilityExposureBatchResponse)
async def capability_exposure_batch(
    body: CapabilityExposureBatchRequest,
) -> CapabilityExposureBatchResponse:
    try:
        return authorize_capability_exposure_batch(body)
    except (ValueError, TypeError, RuntimeError):
        raise HTTPException(status_code=409, detail="capability_exposure_batch_rejected") from None
    except Exception:
        raise HTTPException(
            status_code=503, detail="capability_exposure_batch_unavailable",
        ) from None


@app.post("/v1/capabilities/authorize", response_model=CapabilityAuthorizationResponse)
async def capability_authorize(
    body: CapabilityAuthorizationRequest,
) -> CapabilityAuthorizationResponse:
    try:
        return authorize_capability(body)
    except (ValueError, TypeError) as exc:
        if body.persona_selection_mode != "strict":
            raise
        raise HTTPException(status_code=409, detail="capability_action_authority_rejected") from exc
    except RuntimeError as exc:
        http_error = _bounded_http_error(exc, _CAPABILITY_ERROR_STATUS)
        if http_error is None:
            raise
        raise http_error from exc


@app.post("/v1/capabilities/match", response_model=CapabilityMatchResponse)
async def capability_match(
    body: CapabilityMatchRequest,
) -> CapabilityMatchResponse:
    try:
        return match_registered_capability(body)
    except (ValueError, TypeError) as exc:
        if body.persona_selection_mode != "strict":
            raise
        raise HTTPException(
            status_code=409, detail="capability_exposure_authority_rejected",
        ) from exc


@app.post("/v1/capabilities/discover", response_model=CapabilityDiscoveryResponse)
async def capability_discover(
    body: CapabilityDiscoveryRequest,
) -> CapabilityDiscoveryResponse:
    try:
        return discover_registered_capabilities(body)
    except (ValueError, TypeError) as exc:
        if body.persona_selection_mode != "strict":
            raise
        raise HTTPException(
            status_code=409, detail="capability_exposure_authority_rejected",
        ) from exc


@app.post("/v1/capabilities/authority", response_model=ActionAuthorityDecisionResponse)
async def capability_authority(
    body: ActionAuthorityDecisionRequest,
) -> ActionAuthorityDecisionResponse:
    try:
        return decide_action_authority(body)
    except (ValueError, TypeError) as exc:
        if body.persona_selection_mode != "strict":
            raise
        raise HTTPException(status_code=409, detail="capability_action_authority_rejected") from exc


@app.post("/v1/capabilities/flow", response_model=ActionFlowDecisionResponse)
async def capability_flow(
    body: ActionFlowDecisionRequest,
) -> ActionFlowDecisionResponse:
    try:
        return decide_action_flow(body)
    except (ValueError, TypeError) as exc:
        if body.persona_selection_mode != "strict":
            raise
        raise HTTPException(status_code=409, detail="capability_action_authority_rejected") from exc


@app.post("/v1/capabilities/action-summary", response_model=ActionSummaryResponse)
async def capability_action_summary(
    body: ActionSummaryRequest,
) -> ActionSummaryResponse:
    try:
        return compose_action_summary(body)
    except RuntimeError as exc:
        http_error = _bounded_http_error(exc, _CAPABILITY_ERROR_STATUS)
        if http_error is None:
            raise
        raise http_error from exc


@app.post("/v1/capabilities/confirm", response_model=CapabilityConfirmationResponse)
async def capability_confirm(
    body: CapabilityConfirmationRequest,
) -> CapabilityConfirmationResponse:
    try:
        return record_capability_confirmation(body)
    except RuntimeError as exc:
        http_error = _bounded_http_error(exc, _CAPABILITY_ERROR_STATUS)
        if http_error is None:
            raise
        raise http_error from exc


@app.post(
    "/v1/runtime/interaction-governance/evaluate",
    response_model=InteractionGovernanceEvaluateResponse,
)
async def runtime_interaction_governance_evaluate(
    body: InteractionGovernanceEvaluateRequest,
) -> InteractionGovernanceEvaluateResponse:
    try:
        return evaluate_interaction_governance(body)
    except ValueError as exc:
        detail = str(exc)
        if detail == "runtime_session_not_found":
            raise HTTPException(status_code=404, detail=detail) from exc
        if detail in {"runtime_session_mismatch"}:
            raise HTTPException(status_code=400, detail=detail) from exc
        raise HTTPException(status_code=400, detail=detail) from exc
    except RuntimeError as exc:
        detail = str(exc)
        if detail == "runtime_turn_not_found":
            raise HTTPException(status_code=404, detail=detail) from exc
        if detail == "runtime_turn_session_mismatch":
            raise HTTPException(status_code=400, detail=detail) from exc
        raise


@app.post(
    "/v1/runtime/persona-containment/evaluate",
    response_model=PersonaContainmentEvaluateResponse,
)
async def runtime_persona_containment_evaluate(
    body: PersonaContainmentEvaluateRequest,
) -> PersonaContainmentEvaluateResponse:
    try:
        return evaluate_persona_containment(body)
    except ValueError as exc:
        if body.persona_selection_mode == "strict":
            raise HTTPException(status_code=409, detail="persona_selection_rejected") from exc
        detail = str(exc)
        if detail == "runtime_session_not_found":
            raise HTTPException(status_code=404, detail=detail) from exc
        if detail in {"runtime_session_mismatch"}:
            raise HTTPException(status_code=400, detail=detail) from exc
        raise HTTPException(status_code=400, detail=detail) from exc


@app.post(
    "/v1/runtime/restraint/evaluate",
    response_model=RestraintEvaluateResponse,
)
async def runtime_restraint_evaluate(
    body: RestraintEvaluateRequest,
) -> RestraintEvaluateResponse:
    try:
        return evaluate_restraint(body)
    except ValueError as exc:
        detail = str(exc)
        if detail == "runtime_session_not_found":
            raise HTTPException(status_code=404, detail=detail) from exc
        if detail in {"runtime_session_mismatch"}:
            raise HTTPException(status_code=400, detail=detail) from exc
        raise HTTPException(status_code=400, detail=detail) from exc
    except RuntimeError as exc:
        detail = str(exc)
        if detail == "runtime_turn_not_found":
            raise HTTPException(status_code=404, detail=detail) from exc
        if detail == "runtime_turn_session_mismatch":
            raise HTTPException(status_code=400, detail=detail) from exc
        raise


@app.post(
    "/v1/runtime/situated-presence/evaluate",
    response_model=SituatedPresenceEvaluateResponse,
)
async def runtime_situated_presence_evaluate(
    body: SituatedPresenceEvaluateRequest,
) -> SituatedPresenceEvaluateResponse:
    try:
        return evaluate_situated_presence(body)
    except ValueError as exc:
        detail = str(exc)
        if detail == "runtime_session_not_found":
            raise HTTPException(status_code=404, detail=detail) from exc
        if detail == "runtime_session_mismatch":
            raise HTTPException(status_code=400, detail=detail) from exc
        raise
    except RuntimeError as exc:
        detail = str(exc)
        if detail == "runtime_turn_not_found":
            raise HTTPException(status_code=404, detail=detail) from exc
        if detail == "runtime_turn_session_mismatch":
            raise HTTPException(status_code=400, detail=detail) from exc
        if detail == "runtime_turn_not_current":
            raise HTTPException(status_code=409, detail=detail) from exc
        raise


@app.get("/v1/companion/profile/active", response_model=CompanionProfileActiveResponse)
async def companion_profile_active() -> CompanionProfileActiveResponse:
    profile = active_profile()
    return CompanionProfileActiveResponse(
        profile_id=profile.profile_id,
        profile_version=profile.version,
        name=profile.name,
        scope=profile.scope,
        source=profile.source,
        status=profile.status,
        role_label=profile.role_label,
        core_traits_json=profile.core_traits_json,
        behavioral_laws_json=profile.behavioral_laws_json,
        style_constraints_json=profile.style_constraints_json,
        surface_overrides_json=profile.surface_overrides_json,
    )


@app.post("/v1/companion/scene/resolve", response_model=SceneResolveResponse)
async def companion_scene_resolve(body: SceneResolveRequest) -> SceneResolveResponse:
    try:
        with companion_policy_state(body) as state:
            resolution = resolve_scene(
                requested_scene=body.requested_scene,
                runtime_scene=state.active_scene,
                runtime_interaction_mode=state.interaction_mode,
            )
            companion_contracts_repository().record_scene_resolution_event(
                request_id=body.request_id,
                owner_id=body.owner_id,
                conversation_id=body.conversation_id,
                surface=body.surface,
                requested_scene=body.requested_scene,
                runtime_scene=state.active_scene,
                resolved_scene_id=resolution.scene.scene_id,
                confidence=resolution.confidence,
                source=resolution.source,
                signals_json=resolution.signals_json,
                used_fallback=resolution.used_fallback,
                used_default_scene=resolution.used_default_scene,
            )
            return SceneResolveResponse(
                scene_id=resolution.scene.scene_id,
                scene_version=resolution.scene.version,
                scene_confidence=resolution.confidence,
                scene_source=resolution.source,
                warnings=resolution.warnings,
                signals_json=resolution.signals_json,
                used_fallback=resolution.used_fallback,
                used_default_scene=resolution.used_default_scene,
                policy=_scene_policy_detail(resolution.scene),
            )
    except Exception as exc:
        if body.runtime_session_id is None:
            raise
        raise _runtime_state_http_error(exc) from None


@app.post("/v1/companion/scene/override", response_model=SceneOverrideResponse)
async def companion_scene_override(body: SceneOverrideRequest) -> SceneOverrideResponse:
    try:
        with runtime_state_repository().scene_override(**body.model_dump()) as (
            previous, state, connection,
        ):
            resolution = resolve_scene(
                requested_scene=None, runtime_scene=state.active_scene,
                runtime_interaction_mode=state.interaction_mode,
            )
            previous_resolution = resolve_scene(
                requested_scene=None, runtime_scene=previous.active_scene,
                runtime_interaction_mode=previous.interaction_mode,
            )
            companion_contracts_repository().record_scene_transition(
                request_id=body.request_id, state=state,
                runtime_session_id=body.runtime_session_id, runtime_turn_id=body.runtime_turn_id,
                resolution=resolution, previous_scene=previous_resolution.scene,
                connection=connection,
            )
            return SceneOverrideResponse(
                scene_id=resolution.scene.scene_id, scene_version=resolution.scene.version,
                scene_confidence=resolution.confidence, scene_source=resolution.source,
                warnings=resolution.warnings, signals_json=resolution.signals_json,
                used_fallback=resolution.used_fallback,
                used_default_scene=resolution.used_default_scene,
                policy=_scene_policy_detail(resolution.scene), runtime_state=state,
            )
    except ValueError as exc:
        if str(exc) == "unknown_scene_override":
            raise HTTPException(status_code=400, detail="unknown_scene_override") from None
        raise _runtime_state_http_error(exc) from None
    except Exception as exc:
        raise _runtime_state_http_error(exc) from None


@app.get("/v1/companion/scene/{scene_id}", response_model=ScenePolicyDetail)
async def companion_scene_detail(scene_id: str) -> ScenePolicyDetail:
    scene = companion_contracts_repository().scene_policy(scene_id)
    if scene is None:
        raise HTTPException(status_code=404, detail="scene_not_found")
    return _scene_policy_detail(scene)


@app.post(
    "/v1/companion/interaction-contract/validate",
    response_model=InteractionContractValidateResponse,
)
async def companion_interaction_contract_validate(
    body: InteractionContractValidateRequest,
) -> InteractionContractValidateResponse:
    state = resolve_state(
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
    )
    if body.interaction_contract is not None:
        contract = body.interaction_contract
    else:
        contract, _ = resolve_interaction_contract(
            owner_id=body.owner_id,
            surface=body.surface,
            requested_scene=body.requested_scene,
            runtime_state=state,
        )
    validation = validate_interaction_text(text=body.text, contract=contract)
    companion_contracts_repository().record_interaction_boundary_event(
        request_id=body.request_id,
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
        contract_id=contract.contract_id,
        contract_version=contract.contract_version,
        check_type="interaction_contract_validation",
        severity=validation["severity"],
        input_summary=summarize_text(body.text),
        result=validation["result"],
        reason_json=validation["reason_json"],
    )
    return InteractionContractValidateResponse(diagnostic_only=True, **validation)


@app.post("/v1/companion/repair/simulate", response_model=RepairSimulateResponse)
async def companion_repair_simulate(body: RepairSimulateRequest) -> RepairSimulateResponse:
    state = resolve_state(
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
    )
    contract, _ = resolve_interaction_contract(
        owner_id=body.owner_id,
        surface=body.surface,
        requested_scene=body.requested_scene,
        runtime_state=state,
    )
    repair = simulate_repair_text(
        miss_description=body.miss_description,
        corrected_substance=body.corrected_substance,
    )
    validation = validate_interaction_text(text=repair["repair_text"], contract=contract)
    reason_json = dict(repair["reason_json"])
    reason_json["validation"] = validation["reason_json"]
    companion_contracts_repository().record_interaction_boundary_event(
        request_id=body.request_id,
        owner_id=body.owner_id,
        conversation_id=body.conversation_id,
        surface=body.surface,
        contract_id=contract.contract_id,
        contract_version=contract.contract_version,
        check_type="repair_simulation",
        severity=validation["severity"],
        input_summary=summarize_text(
            f"{body.miss_description} {body.corrected_substance}"
        ),
        result=validation["result"],
        reason_json=reason_json,
    )
    return RepairSimulateResponse(
        diagnostic_only=True,
        repair_text=repair["repair_text"],
        result=validation["result"],
        severity=validation["severity"],
        warnings=validation["warnings"],
        contract_id=contract.contract_id,
        contract_version=contract.contract_version,
        reason_json=reason_json,
    )


def _compile_companion_profile(
    body: CompanionPolicyCompileRequest,
) -> CompanionPolicyCompileResponse:
    try:
        with companion_policy_state(body) as state:
            response = CompanionPolicyCompileResponse(
                **compile_policy(state=state, requested_scene=body.requested_scene)
            )
            if body.runtime_session_id is not None:
                resolution = resolve_scene(
                    requested_scene=body.requested_scene, runtime_scene=state.active_scene,
                    runtime_interaction_mode=state.interaction_mode,
                )
                companion_contracts_repository().record_scene_transition(
                    request_id=body.request_id, state=state,
                    runtime_session_id=body.runtime_session_id,
                    runtime_turn_id=body.runtime_turn_id,
                    resolution=resolution,
                )
            return response
    except Exception as exc:
        if body.runtime_session_id is None:
            raise
        raise _runtime_state_http_error(exc) from None


@app.post("/v1/companion/profile/compile", response_model=CompanionPolicyCompileResponse)
async def companion_profile_compile(
    body: CompanionPolicyCompileRequest,
) -> CompanionPolicyCompileResponse:
    return _compile_companion_profile(body)


@app.post("/v1/companion/policy/compile", response_model=CompanionPolicyCompileResponse)
async def companion_policy_compile(
    body: CompanionPolicyCompileRequest,
) -> CompanionPolicyCompileResponse:
    return _compile_companion_profile(body)


@app.post("/v1/interrupt/evaluate", response_model=InterruptEvaluateResponse)
async def interrupt_evaluate(body: InterruptEvaluateRequest) -> InterruptEvaluateResponse:
    try:
        return evaluate_interrupt_policy(body)
    except ValueError as error:
        if str(error) in {"interrupt_evaluation_conflict", "interaction_boundary_event_conflict"}:
            raise HTTPException(status_code=409, detail="interrupt_evaluation_conflict") from None
        raise


@app.post("/v1/interrupt/execute", response_model=InterruptExecutionResponse)
async def interrupt_execute(body: InterruptExecutionRequest) -> InterruptExecutionResponse:
    try:
        return execute_interrupt(body)
    except LookupError:
        raise HTTPException(status_code=404, detail="interrupt_evaluation_not_found") from None
    except ValueError as error:
        if isinstance(error, InterruptHistoryInvalid) or str(error) in {
            "interrupt_execution_conflict", "interaction_boundary_event_conflict",
        }:
            raise HTTPException(status_code=409, detail="interrupt_execution_conflict") from None
        raise


@app.get("/v1/interrupt/debug/{request_id}", response_model=InterruptLifecycleDebugResponse)
async def interrupt_lifecycle_debug(
    request_id: str = Path(min_length=1, max_length=120),
    owner_id: str = Query(min_length=1, max_length=120),
    conversation_id: str = Query(min_length=1, max_length=120),
) -> InterruptLifecycleDebugResponse:
    try:
        return interrupt_debug(request_id=request_id, owner_id=owner_id,
                               conversation_id=conversation_id)
    except LookupError:
        raise HTTPException(status_code=404, detail="interrupt_request_not_found") from None
    except InterruptHistoryInvalid:
        raise HTTPException(status_code=409, detail="interrupt_history_unavailable") from None


def _scene_policy_detail(scene) -> ScenePolicyDetail:
    return ScenePolicyDetail(
        scene_id=scene.scene_id,
        scene_version=scene.version,
        aliases=scene.aliases,
        content=scene.content,
        active=scene.active,
        status=scene.status,
        constraints_json=scene.constraints_json,
        initiative_policy_json=scene.initiative_policy_json,
        interrupt_policy_json=scene.interrupt_policy_json,
        recall_policy_json=scene.recall_policy_json,
        format_policy_json=scene.format_policy_json,
    )


@app.post("/v1/capabilities/mcp-proposals")
async def mcp_write_proposal(request: Request):
    # Parse here so validation errors cannot echo arbitrary private arguments.
    from models import MCPWriteProposalRequest
    from services.capability_authorization import manage_mcp_write_proposal

    try:
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > 131072:
                raise ValueError("mcp_request_limit")
            raw.extend(chunk)
        body = MCPWriteProposalRequest.model_validate_json(raw)
        return manage_mcp_write_proposal(body)
    except (ValueError, TypeError, RuntimeError):
        raise HTTPException(status_code=409, detail="mcp_proposal_rejected") from None
    except Exception:
        raise HTTPException(status_code=503, detail="mcp_proposal_unavailable") from None
