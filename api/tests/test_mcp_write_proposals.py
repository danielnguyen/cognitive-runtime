from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from main import app
from services import capability_authorization as service

URL = '/v1/capabilities/mcp-proposals'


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
    return {**scope, 'active_persona_id': 'technical_architect',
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
    assert response.status_code == expected, response.text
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
