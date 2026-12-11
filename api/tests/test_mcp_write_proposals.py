import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from main import app
from services import capability_authorization as service
from services.companion_contracts import SURFACE_BINDINGS, CompanionContractsRepository

URL = '/v1/capabilities/mcp-proposals'

# CO's documented raw surfaces and explicit privacy categories. Keep this
# independent of CR's registry so a missing binding cannot silently skip coverage.
SUPPORTED_SURFACES = (
    'dev', 'vscode', 'web', 'desktop', 'chat', 'mobile', 'telegram', 'compact',
    'voice', 'alexa', 'spoken', 'car', 'glasses', 'g2', 'wearable_hud', 'notification',
    'desktop_private', 'mobile_private', 'telegram_private', 'voice_private',
    'car_voice_possible_passenger', 'glasses_public_or_semi_public', 'notification_preview',
)


def turn(client, previous=None, **scope):
    if previous:
        response = client.post('/v1/runtime/turns/complete', json={
            'request_id': 'complete', 'runtime_session_id': previous['runtime_session_id'],
            'runtime_turn_id': previous['runtime_turn_id'], 'turn_status': 'completed',
        })
        assert response.status_code == 200, response.text
    scope = {'request_id': 'turn-' + str(datetime.now(UTC)), 'owner_id': 'owner',
             'conversation_id': 'conversation', 'surface': 'dev', **scope}
    response = client.post('/v1/runtime/turns/start', json=scope)
    assert response.status_code == 200, response.text
    data = response.json()
    identity = client.post('/v1/runtime/identity/resolve', json={
        **scope, 'runtime_session_id': data['runtime_session']['runtime_session_id'],
    })
    assert identity.status_code == 200, identity.text
    return {**scope, 'active_persona_id': identity.json()['runtime_identity']['active_persona_id'],
            'runtime_session_id': data['runtime_session']['runtime_session_id'],
            'runtime_turn_id': data['runtime_turn']['runtime_turn_id']}


def descriptor(tool='append_row'):
    return {'server_id': 'synthetic', 'tool_name': tool, 'catalog_revision': 'catalog-1',
            'target': 'synthetic target', 'input_schema': {
                'type': 'object', 'properties': {'payload': {'type': 'array', 'items': {
                    'type': 'object', 'properties': {'text': {'type': 'string'}},
                    'required': ['text'], 'additionalProperties': False}}},
                'required': ['payload'], 'additionalProperties': False},
            'arguments': {'payload': [{'text': '私密 résumé 🚀\n' * 500}]}}


def call(client, scope, operation, proposal=None, expected=200, **fields):
    body = {**scope, 'operation': operation, **fields}
    if proposal:
        body.update(proposal_id=proposal['proposal_id'], revision=proposal['revision'])
    response = client.post(URL, json=body)
    assert response.status_code == expected, (scope['surface'], operation, response.text)
    if expected == 200:
        assert response.json()['dispatch_allowed'] == (operation == 'dispatch')
    else:
        assert response.json() == {'detail': 'mcp_proposal_rejected'}
    return response.json()


@pytest.mark.parametrize('tool', ['spreadsheet.append_row', 'github.issue_comment',
                                  'unfamiliar.opaque_write'])
def test_restart_revision_confirmation_and_outcome(tool):
    client = TestClient(app)
    scope = turn(client)
    data = descriptor(tool)
    if tool == 'spreadsheet.append_row':
        data.update(target='synthetic-sheet / entries', input_schema={
            'type': 'object', 'properties': {
                'sheet_id': {'type': 'string'},
                'values': {'type': 'array', 'items': {
                    'type': 'array', 'items': {'type': 'string'}}}},
            'required': ['sheet_id', 'values'], 'additionalProperties': False},
            arguments={'sheet_id': 'synthetic-sheet', 'values': [['Inspection', '✓']]})
    elif tool == 'github.issue_comment':
        data.update(target='synthetic-repo issue 42', input_schema={
            'type': 'object', 'properties': {
                'repository': {'type': 'string'}, 'issue': {'type': 'integer'},
                'body': {'type': 'string'}},
            'required': ['repository', 'issue', 'body'], 'additionalProperties': False},
            arguments={'repository': 'synthetic-repo', 'issue': 42,
                       'body': '私密 résumé 🚀\n' * 500})
    proposal = call(client, scope, 'prepare', descriptor=data)
    assert proposal['status'] == 'issued'
    call(client, scope, 'confirm', proposal, expected=409)
    service._CAPABILITY_AUTH_REPOSITORY = None  # Reopen the same durable database.
    assert call(client, scope, 'read', proposal)['descriptor'] == data
    scope = turn(client, scope)
    call(client, scope, 'confirm', proposal)
    changed = deepcopy(data)
    if tool == 'spreadsheet.append_row':
        changed['arguments']['values'].append(['Corrected inspection', '✓'])
    elif tool == 'github.issue_comment':
        changed['arguments']['body'] += 'Corrected comment'
    else:
        changed['arguments']['payload'].append({'text': 'correction'})
    revised = call(client, scope, 'revise', proposal, descriptor=changed)
    assert revised['revision'] == 2 and revised['status'] == 'issued'
    recovered = client.post(URL, json={**scope, 'operation': 'read',
                                      'proposal_id': revised['proposal_id']})
    assert recovered.status_code == 200 and recovered.json() == revised
    call(client, scope, 'dispatch', proposal, descriptor=data, expected=409)
    call(client, scope, 'confirm', revised, expected=409)
    scope = turn(client, scope)
    call(client, scope, 'confirm', revised)
    dispatched = call(client, scope, 'dispatch', revised, descriptor=changed)
    assert dispatched['status'] == 'dispatch_unknown'
    service._CAPABILITY_AUTH_REPOSITORY = None
    assert call(client, scope, 'read', revised)['status'] == 'dispatch_unknown'
    call(client, scope, 'dispatch', revised, descriptor=changed, expected=409)
    call(client, scope, 'outcome', revised, execution_status='completed',
         verification_status='verified', expected=409)
    result = call(client, scope, 'outcome', revised, execution_status='completed',
                  verification_status='unsupported')
    assert result['status'] == 'completed' and result['verification_status'] == 'unsupported'
    call(client, scope, 'outcome', revised, execution_status='unknown',
         verification_status='unsupported', expected=409)


def test_missing_fields_cancellation_expiry_and_changed_catalog():
    client = TestClient(app)
    scope = turn(client)
    data = descriptor()
    data['arguments'] = {}
    proposal = call(client, scope, 'prepare', descriptor=data)
    assert proposal['validation_errors'] == ['missing_required_argument']
    assert proposal['status'] == 'clarification_required'
    scope = turn(client, scope)
    call(client, scope, 'confirm', proposal, expected=409)
    proposal = call(client, scope, 'revise', proposal, descriptor=descriptor())
    scope = turn(client, scope)
    call(client, scope, 'confirm', proposal)
    for key, value in [('tool_name', 'other'), ('server_id', 'other'),
                       ('target', 'other'), ('catalog_revision', 'other'),
                       ('input_schema', {'type': 'object'})]:
        changed = {**descriptor(), key: value}
        call(client, scope, 'dispatch', proposal, descriptor=changed, expected=409)
    call(client, scope, 'cancel', proposal)
    call(client, scope, 'dispatch', proposal, descriptor=descriptor(), expected=409)
    proposal = call(client, {**scope, 'request_id': 'other'}, 'prepare', descriptor=descriptor())
    repo = service.capability_authorization_repository()
    with repo._connect() as conn:
        conn.execute('UPDATE capability_confirmation_challenges SET expires_at = ?',
                     ((datetime.now(UTC) - timedelta(seconds=1)).isoformat(),))
    assert call(client, scope, 'read', proposal)['status'] == 'expired'
    call(client, scope, 'confirm', proposal, expected=409)


@pytest.mark.parametrize('change', [{'owner_id': 'other'}, {'conversation_id': 'other'},
                                  {'runtime_session_id': 'other'}, {'surface': 'telegram'},
                                  {'active_persona_id': 'other'}])
def test_scope_isolation(change):
    client = TestClient(app)
    scope = turn(client)
    proposal = call(client, scope, 'prepare', descriptor=descriptor())
    call(client, {**scope, **change}, 'read', proposal, expected=409)


def test_concurrent_consumption_and_unknown_recovery():
    client = TestClient(app)
    scope = turn(client)
    with ThreadPoolExecutor(max_workers=4) as pool:
        preparations = list(pool.map(
            lambda _: call(client, scope, 'prepare', descriptor=descriptor()), range(4)))
    assert all(proposal == preparations[0] for proposal in preparations)
    proposal = preparations[0]
    scope = turn(client, scope)
    call(client, scope, 'confirm', proposal)
    body = {**scope, 'operation': 'dispatch', 'proposal_id': proposal['proposal_id'],
            'revision': proposal['revision'], 'descriptor': descriptor()}
    with ThreadPoolExecutor(max_workers=6) as pool:
        responses = list(pool.map(lambda _: client.post(URL, json=body), range(6)))
    assert sorted(r.status_code for r in responses) == [200, 409, 409, 409, 409, 409]
    call(client, scope, 'outcome', proposal, execution_status='unknown',
         verification_status='unsupported')
    call(client, scope, 'dispatch', proposal, descriptor=descriptor(), expected=409)
    call(client, scope, 'revise', proposal, descriptor=descriptor(), expected=409)


def test_payload_privacy_validation_and_permission_claims():
    client = TestClient(app)
    scope = turn(client)
    for field in ['allowed', 'confirmed', 'supported_surfaces', 'operation_class']:
        call(client, scope, 'prepare', descriptor=descriptor(), expected=409, **{field: True})
    for schema in [{'type': 'object', '$ref': 'https://invalid.invalid/schema'},
                   {'type': 'object', 'patternProperties': {'(a+)+': {}}}]:
        call(client, scope, 'prepare', descriptor={**descriptor(), 'input_schema': schema},
             expected=409)
    call(client, scope, 'prepare', descriptor={**descriptor(),
         'arguments': {'payload': [{'text': 'x' * 70000}]}}, expected=409)
    proposal = call(client, scope, 'prepare', descriptor=descriptor())
    assert call(client, scope, 'prepare', descriptor=descriptor()) == proposal
    assert call(client, scope, 'read') == proposal
    repo = service.capability_authorization_repository()
    with repo._connect() as conn:
        events = '\n'.join(r[0] for r in conn.execute(
            'SELECT event_payload_json FROM conversation_runtime_events'))
    assert 'résumé' not in events and 'payload' not in events and 'append_row' not in events
    response = client.post('/v1/capabilities/confirm', json={
        **scope, 'confirmation_challenge_ref': proposal['proposal_id'],
        'capability_id': 'mcp.write', 'operation_class': 'external_write',
        'argument_digest': proposal['argument_digest'], 'confirmed': True})
    assert response.status_code == 409


def test_upgrade_from_existing_schema_and_payload_retention():
    client = TestClient(app)
    scope = turn(client)
    repo = service.capability_authorization_repository()
    with repo._connect() as conn:
        conn.execute('DROP INDEX mcp_proposal_retention')
        for name in ['proposal_json', 'proposal_revision', 'proposal_outcome']:
            conn.execute(f'ALTER TABLE capability_confirmation_challenges DROP COLUMN {name}')
    service._CAPABILITY_AUTH_REPOSITORY = None
    proposal = call(client, scope, 'prepare', descriptor=descriptor())
    repo = service.capability_authorization_repository()
    with repo._connect() as conn:
        conn.execute('UPDATE capability_confirmation_challenges SET created_at = ?',
                     ((datetime.now(UTC) - timedelta(days=2)).isoformat(),))
    call(client, {**scope, 'request_id': 'retention-sweep'}, 'prepare', descriptor=descriptor())
    call(client, scope, 'read', proposal, expected=409)
    replacement = call(client, scope, 'prepare', descriptor=descriptor('replacement'))
    assert replacement['proposal_id'] != proposal['proposal_id']
    assert replacement['revision'] == proposal['revision'] == 1
    scope = turn(client, scope)
    call(client, scope, 'confirm', proposal, expected=409)
    call(client, scope, 'confirm', replacement)


def test_registry_unavailable_strict_mode_and_wrong_surface_fail_closed():
    client = TestClient(app)
    scope = turn(client)
    service.configure_capability_registry_for_tests(available=False)
    try:
        call(client, scope, 'prepare', descriptor=descriptor(), expected=409)
    finally:
        service.configure_capability_registry_for_tests(available=True)
    call(client, {**scope, 'persona_selection_mode': 'strict'}, 'prepare',
         descriptor=descriptor(), expected=409)
    other = turn(client, surface='unknown', conversation_id='unknown-surface')
    call(client, other, 'prepare', descriptor=descriptor(), expected=409)


def test_concurrent_revisions_invalidate_confirmation_and_old_turn_cannot_read():
    client = TestClient(app)
    scope = turn(client)
    proposal = call(client, scope, 'prepare', descriptor=descriptor())
    old_scope = scope
    scope = turn(client, scope)
    call(client, old_scope, 'read', proposal, expected=409)
    call(client, scope, 'confirm', proposal)
    body = {**scope, 'operation': 'revise', 'proposal_id': proposal['proposal_id'],
            'revision': proposal['revision'], 'descriptor': descriptor('replacement')}
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda _: client.post(URL, json=body), range(4)))
    assert sorted(r.status_code for r in responses) == [200, 409, 409, 409]
    revised = next(r.json() for r in responses if r.status_code == 200)
    assert revised['revision'] == 2 and revised['status'] == 'issued'
    recovered = client.post(URL, json={**scope, 'operation': 'read',
                                      'proposal_id': revised['proposal_id']})
    assert recovered.status_code == 200 and recovered.json() == revised
    call(client, scope, 'dispatch', revised, descriptor=descriptor('replacement'), expected=409)


@pytest.mark.parametrize('status', ['completed', 'partial', 'failed', 'unknown'])
def test_outcomes_are_durable_and_idempotent(status):
    client = TestClient(app)
    scope = turn(client)
    proposal = call(client, scope, 'prepare', descriptor=descriptor())
    scope = turn(client, scope)
    call(client, scope, 'outcome', proposal, execution_status=status,
         verification_status='unsupported', expected=409)
    call(client, scope, 'confirm', proposal)
    call(client, scope, 'dispatch', proposal, descriptor=descriptor())
    fields = {'execution_status': status, 'verification_status': 'unsupported'}
    if status == 'completed':
        call(client, scope, 'outcome', proposal, execution_status=status,
             verification_status='verified', evidence_refs=['synthetic-observation-1'],
             expected=409)
    result = call(client, scope, 'outcome', proposal, **fields)
    assert result['status'] == status
    assert call(client, scope, 'outcome', proposal, **fields) == result
    service._CAPABILITY_AUTH_REPOSITORY = None
    assert call(client, scope, 'read', proposal) == result


def test_lookup_unique_revision_ambiguity_and_approval_binding():
    client = TestClient(app)
    scope = turn(client)
    assert call(client, scope, 'read') == {'status': 'not_found', 'dispatch_allowed': False}
    proposal = call(client, scope, 'prepare', descriptor=descriptor())
    assert call(client, scope, 'read') == proposal
    scope = turn(client, scope)
    accepted = call(client, scope, 'confirm', proposal)
    assert call(client, scope, 'read') == accepted
    scope = turn(client, scope)
    assert call(client, scope, 'read') == accepted
    call(client, scope, 'dispatch', proposal, descriptor=descriptor(), expected=409)
    revised = call(client, scope, 'revise', proposal, descriptor=descriptor('corrected'))
    assert call(client, scope, 'read') == revised
    call(client, scope, 'confirm', proposal, expected=409)
    other = call(client, {**scope, 'request_id': 'second'}, 'prepare', descriptor=descriptor())
    assert call(client, scope, 'read') == {'status': 'ambiguous', 'dispatch_allowed': False}
    call(client, scope, 'cancel', other)
    assert call(client, scope, 'read') == revised
    scope = turn(client, scope)
    call(client, scope, 'confirm', revised)
    call(client, scope, 'dispatch', revised, descriptor=descriptor('corrected'))
    assert call(client, scope, 'read') == {'status': 'not_found', 'dispatch_allowed': False}
    assert call(client, scope, 'read', revised)['status'] == 'dispatch_unknown'
    call(client, scope, 'dispatch', revised, descriptor=descriptor('corrected'), expected=409)


@pytest.mark.parametrize('change', [
    {'owner_id': 'other'}, {'conversation_id': 'other'}, {'runtime_session_id': 'other'},
    {'runtime_turn_id': 'missing'}, {'surface': 'unknown'}, {'active_persona_id': 'other'},
    {'persona_selection_mode': 'strict'},
])
def test_lookup_policy_errors_do_not_reveal_existence(change):
    client = TestClient(app)
    scope = turn(client)
    call(client, {**scope, **change}, 'read', expected=409)
    call(client, scope, 'prepare', descriptor=descriptor())
    call(client, {**scope, **change}, 'read', expected=409)
    call(client, {**scope, 'runtime_turn_id': None}, 'read', expected=409)
    call(client, scope, 'read', revision=1, expected=409)
    turn(client, scope)
    call(client, scope, 'read', expected=409)


@pytest.mark.parametrize('scope_change', [
    {'owner_id': 'other'}, {'conversation_id': 'other'}, {'surface': 'telegram'},
])
def test_lookup_authorized_other_scope_has_no_match(scope_change):
    client = TestClient(app)
    scope = turn(client)
    call(client, scope, 'prepare', descriptor=descriptor())
    other = turn(client, scope, **scope_change)
    assert other['runtime_session_id'] != scope['runtime_session_id']
    assert call(client, other, 'read') == {'status': 'not_found', 'dispatch_allowed': False}


@pytest.mark.parametrize('state', ['expired', 'cancelled', 'dispatch_unknown',
                                  'completed', 'partial', 'failed', 'unknown'])
def test_lookup_excludes_ineligible_proposals(state):
    client = TestClient(app)
    scope = turn(client)
    proposal = call(client, scope, 'prepare', descriptor=descriptor())
    if state == 'expired':
        with service.capability_authorization_repository()._connect() as conn:
            conn.execute('UPDATE capability_confirmation_challenges SET expires_at = ?',
                         ((datetime.now(UTC) - timedelta(seconds=1)).isoformat(),))
    elif state == 'cancelled':
        call(client, scope, 'cancel', proposal)
    else:
        scope = turn(client, scope)
        call(client, scope, 'confirm', proposal)
        call(client, scope, 'dispatch', proposal, descriptor=descriptor())
        if state != 'dispatch_unknown':
            call(client, scope, 'outcome', proposal, execution_status=state,
                 verification_status='unsupported')
    assert call(client, scope, 'read') == {'status': 'not_found', 'dispatch_allowed': False}
    assert call(client, scope, 'read', proposal)['status'] == state


def test_lookup_competing_revision_cancel_confirm():
    client = TestClient(app)
    scope = turn(client)
    proposal = call(client, scope, 'prepare', descriptor=descriptor())
    scope = turn(client, scope)
    requests = [
        {**scope, 'operation': 'read'},
        {**scope, 'operation': 'revise', 'descriptor': descriptor('corrected'),
         'proposal_id': proposal['proposal_id'], 'revision': 1},
        {**scope, 'operation': 'cancel', 'proposal_id': proposal['proposal_id'], 'revision': 1},
        {**scope, 'operation': 'confirm', 'proposal_id': proposal['proposal_id'], 'revision': 1},
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda body: client.post(URL, json=body), requests))
    assert responses[0].status_code == 200
    assert all(r.status_code in {200, 409} for r in responses)
    assert all(not r.json().get('dispatch_allowed') for r in responses)
    current = call(client, scope, 'read', proposal_id=proposal['proposal_id'])
    assert current['status'] == 'cancelled' or current['revision'] == 2
    call(client, scope, 'dispatch', proposal, descriptor=descriptor(), expected=409)


@contextmanager
def http_process():
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, '-m', 'uvicorn', 'main:app', '--host', '127.0.0.1',
         '--port', str(port)], cwd=Path(__file__).resolve().parents[1],
        env=os.environ.copy(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        with httpx.Client(base_url=f'http://127.0.0.1:{port}', timeout=20) as client:
            for _ in range(200):
                assert process.poll() is None, 'Disposable HTTP process exited'
                try:
                    if client.get('/healthz').status_code == 200:
                        break
                except httpx.ConnectError:
                    pass
                time.sleep(0.05)
            else:
                pytest.fail('Disposable HTTP process did not become ready')
            yield client
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def test_http_all_supported_surfaces_require_exact_confirmation():
    with http_process() as client:
        for surface in sorted(set(SUPPORTED_SURFACES) | (SURFACE_BINDINGS.keys() - {'unknown'})):
            for tool in ('github.issue_comment', 'spreadsheet.append_row', 'unfamiliar.nested'):
                scope = turn(client, surface=surface, owner_id=f'owner-{surface}',
                             conversation_id=f'{surface}-{tool}')
                assert call(client, scope, 'read')['status'] == 'not_found', surface
                data = descriptor(tool)
                original = call(client, scope, 'prepare', descriptor=data)
                call(client, scope, 'dispatch', original, descriptor=data, expected=409)
                call(client, scope, 'confirm', original, expected=409)
                revised_data = deepcopy(data)
                revised_data['arguments']['payload'] = [{'text': 'corrected'}]
                revised = call(client, scope, 'revise', original, descriptor=revised_data)
                assert revised['revision'] == 2
                scope = turn(client, scope, surface=surface, owner_id=f'owner-{surface}',
                             conversation_id=f'{surface}-{tool}')
                call(client, scope, 'confirm', original, expected=409)
                call(client, scope, 'confirm', revised)
                call(client, scope, 'dispatch', revised, descriptor=revised_data)
                call(client, scope, 'dispatch', revised, descriptor=revised_data, expected=409)
                call(client, scope, 'outcome', revised, execution_status='unknown',
                     verification_status='unsupported')
                call(client, scope, 'dispatch', revised, descriptor=revised_data, expected=409)
                cancelled = call(client, {**scope, 'request_id': 'cancel-new'}, 'prepare',
                                 descriptor=data)
                call(client, scope, 'cancel', cancelled)
                call(client, scope, 'dispatch', cancelled, descriptor=data, expected=409)


@pytest.mark.parametrize('surface', ['unknown', 'unknown_surface', 'unregistered'])
def test_unrecognized_surface_cannot_prepare_or_dispatch(surface):
    client = TestClient(app)
    scope = turn(client, surface=surface)
    call(client, scope, 'read', expected=409)
    call(client, scope, 'prepare', descriptor=descriptor(), expected=409)


def test_existing_storage_gets_missing_surfaces_without_replacing_custom_bindings():
    repository = service.companion_contracts_repository()
    with repository._connect() as conn:
        conn.execute("DELETE FROM surface_bindings WHERE surface_id NOT IN "
                     "('dev', 'vscode', 'web', 'unknown', 'telegram')")
        conn.execute("UPDATE surface_bindings SET default_persona_id = 'operations_assistant', "
                     "response_length = 'concise' WHERE surface_id = 'telegram'")
    reopened = CompanionContractsRepository(db_path=repository.db_path)
    for surface in SUPPORTED_SURFACES:
        assert reopened.surface_binding(surface) is not None
    assert reopened.surface_binding('telegram').default_persona_id == 'operations_assistant'
    assert reopened.surface_binding('telegram').response_length == 'concise'
    client = TestClient(app)
    scope = turn(client, surface='telegram')
    assert scope['active_persona_id'] == 'operations_assistant'
    assert call(client, scope, 'read')['status'] == 'not_found'
    assert call(client, scope, 'prepare', descriptor=descriptor())['status'] == 'issued'


def test_http_process_restart_lookup_and_concurrent_dispatch():
    # The autouse fixture supplies disposable database paths inherited by each
    # fresh process. Recovery requests contain no retained proposal ID/revision.
    with http_process() as client:
        scope = turn(client)
        incomplete = {**descriptor(), 'arguments': {}}
        proposal = call(client, scope, 'prepare', descriptor=incomplete)
        assert proposal['status'] == 'clarification_required'
    with http_process() as client:
        recovered = call(client, scope, 'read')
        assert recovered == proposal
        revised = call(client, scope, 'revise', recovered, descriptor=descriptor())
        assert revised['revision'] == 2
    with http_process() as client:
        recovered = call(client, scope, 'read')
        assert recovered == revised
        scope = turn(client, scope)
        call(client, scope, 'confirm', recovered)
        body = {**scope, 'operation': 'dispatch', 'proposal_id': recovered['proposal_id'],
                'revision': recovered['revision'], 'descriptor': recovered['descriptor']}
        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(lambda _: client.post(URL, json=body), range(4)))
        assert sorted(r.status_code for r in responses) == [200, 409, 409, 409]
    with http_process() as client:
        assert call(client, scope, 'read') == {'status': 'not_found', 'dispatch_allowed': False}
        assert call(client, scope, 'read', recovered)['status'] == 'dispatch_unknown'
        call(client, scope, 'dispatch', recovered, descriptor=descriptor(), expected=409)
        call(client, scope, 'outcome', recovered, execution_status='unknown',
             verification_status='unsupported')
        call(client, scope, 'dispatch', recovered, descriptor=descriptor(), expected=409)
