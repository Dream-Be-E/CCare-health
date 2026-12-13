"""Custom codes must preserve account isolation, revocation and durable ownership."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.proto.TextInput_pb2 import TextInput
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from backend.mobile_sync_server import PairingCodeError, PairingCredentialStore, create_server

SECRET = 'custom-pairing-test-secret-2026'
OWNER_A, OWNER_B = 'a' * 20, 'b' * 20
CODE_A, CODE_B = 'CCare-Phone-2026-A1', 'CCare-Phone-2026-B2'


@pytest.fixture
def credentials(tmp_path):
    return PairingCredentialStore(SECRET, tmp_path / 'pairing.json')


def test_custom_code_replaces_credentials_and_survives_restart(credentials):
    original_a, original_b = credentials.issue(OWNER_A), credentials.issue(OWNER_B)
    credentials.set_custom_code(OWNER_A, CODE_A)
    assert credentials.verify(CODE_A) == OWNER_A
    assert credentials.verify(original_a) is None
    assert credentials.verify(credentials.issue(OWNER_A)) is None
    assert credentials.verify(original_b) == OWNER_B
    credentials.set_custom_code(OWNER_A, CODE_B)
    assert credentials.verify(CODE_A) is None
    restarted = PairingCredentialStore(SECRET, credentials._generation_path)
    assert restarted.has_custom_code(OWNER_A)
    assert restarted.verify(CODE_B) == OWNER_A
    automatic = restarted.rotate(OWNER_A)
    assert not restarted.has_custom_code(OWNER_A)
    assert restarted.verify(automatic) == OWNER_A
    assert restarted.verify(CODE_A) is None and restarted.verify(CODE_B) is None
    assert restarted.verify(original_a) is None
    assert restarted.verify(original_b) == OWNER_B
    # An old phone must never start writing to another account that reuses its code.
    with pytest.raises(PairingCodeError, match='不可用'):
        restarted.set_custom_code(OWNER_B, CODE_A)


@pytest.mark.parametrize('code', ['short123', 'a' * 64 + '1', 'a' * 20, '1' * 20,
                                  'CCare Phone 2026 A1', '华为CCarePhone2026A1',
                                  'CCare.Phone.2026.A1'])
def test_invalid_codes_do_not_change_existing_credentials(credentials, code):
    original = credentials.issue(OWNER_A)
    with pytest.raises(PairingCodeError, match='16–64'):
        credentials.set_custom_code(OWNER_A, code)
    assert credentials.verify(original) == OWNER_A
    assert not credentials.has_custom_code(OWNER_A)


def test_concurrent_accounts_cannot_claim_the_same_code(credentials):
    def claim(owner):
        try:
            credentials.set_custom_code(owner, CODE_A)
            return owner
        except PairingCodeError:
            return None
    with ThreadPoolExecutor(max_workers=2) as executor:
        winners = [value for value in executor.map(claim, [OWNER_A, OWNER_B]) if value]
    assert len(winners) == 1
    assert credentials.verify(CODE_A) == winners[0]


def test_disk_contains_only_hashes_and_failed_writes_preserve_active_code(credentials, monkeypatch):
    credentials.set_custom_code(OWNER_A, CODE_A)
    persisted = credentials._generation_path.read_text()
    assert CODE_A not in persisted
    state = json.loads(persisted)
    assert len(state['customCodeHashes'][OWNER_A]) == 64
    assert len(state['reservedCustomCodeHashes']) == 1
    def fail(*_args):
        raise OSError('simulated disk failure')
    monkeypatch.setattr(credentials, '_persist', fail)
    with pytest.raises(OSError):
        credentials.set_custom_code(OWNER_A, CODE_B)
    assert credentials.verify(CODE_A) == OWNER_A
    assert credentials.verify(CODE_B) is None
    with pytest.raises(OSError):
        credentials.rotate(OWNER_A)
    assert credentials.verify(CODE_A) == OWNER_A
    assert credentials._generation_path.read_text() == persisted


def test_legacy_revocations_are_retained_and_corrupt_state_fails_closed(tmp_path):
    path = tmp_path / 'pairing.json'
    path.write_text(json.dumps({'schemaVersion': 1, 'generations': {OWNER_A: 7}}))
    credentials = PairingCredentialStore(SECRET, path)
    original_b = credentials.issue(OWNER_B)
    assert credentials.issue(OWNER_A).split('.')[2] == '7'
    credentials.set_custom_code(OWNER_B, CODE_B)
    assert credentials.verify(original_b) is None
    assert credentials.issue(OWNER_A).split('.')[2] == '7'
    path.write_text('{corrupted')
    with pytest.raises(ValueError, match='credential state'):
        PairingCredentialStore(SECRET, path)


@pytest.mark.parametrize('state', [
    {'schemaVersion': []}, {'schemaVersion': True},
    {'schemaVersion': 2, 'generations': {OWNER_A: False}},
    {'schemaVersion': 2, 'customCodeHashes': {OWNER_A: 123}},
    {'schemaVersion': 2, 'reservedCustomCodeHashes': {'a' * 64: 12345678901234567890}},
])
def test_malformed_state_cannot_reset_or_reassign_credentials(tmp_path, state):
    path = tmp_path / 'pairing.json'
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match='credential state'):
        PairingCredentialStore(SECRET, path)


@pytest.fixture
def receiver(tmp_path):
    server = create_server('127.0.0.1', 0, SECRET,
                           audit_path=tmp_path / 'audit.json', generation_path=tmp_path / 'pairing.json')
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, thread
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def post(server, code, steps=8123):
    payload = {'schemaVersion': 1, 'updatedAt': 1_750_000_000_000,
               'metrics': {'steps': steps}, 'workouts': []}
    request = Request(f'http://127.0.0.1:{server.server_address[1]}/v1/mobile-snapshot',
                      data=json.dumps(payload).encode(),
                      headers={'Authorization': 'Bearer ' + code, 'Content-Type': 'application/json'})
    with urlopen(request, timeout=3) as response:
        return response.status


def test_http_and_existing_websocket_obey_custom_code_revocation(receiver):
    server, _thread = receiver
    old_token = server.issue_pairing_code(OWNER_A)
    server.set_custom_pairing_code(OWNER_A, CODE_A)
    assert post(server, CODE_A) == 204
    assert server.latest_paired_snapshot(OWNER_A)['metrics']['steps'] == 8123
    assert server.latest_paired_snapshot(OWNER_B) == {}
    with pytest.raises(HTTPError) as rejected:
        post(server, old_token)
    assert rejected.value.code == 401
    with connect(f'ws://127.0.0.1:{server.server_address[1]}/v1/realtime',
                 additional_headers={'Authorization': 'Bearer ' + CODE_A}) as phone:
        assert json.loads(phone.recv())['type'] == 'ready'
        server.set_custom_pairing_code(OWNER_A, CODE_B)
        phone.send(json.dumps({'type': 'device_hello', 'device': {'model': 'test phone'}}))
        with pytest.raises(ConnectionClosed) as closed:
            phone.recv(timeout=3)
        assert closed.value.rcvd.code == 4003
    assert post(server, CODE_B, steps=4567) == 204
    assert server.latest_paired_snapshot(OWNER_A)['metrics']['steps'] == 4567
    server.delete_user_data(OWNER_A)
    assert server.verify_pairing_code(CODE_B) is None
    with pytest.raises(PairingCodeError):
        server.set_custom_pairing_code(OWNER_B, CODE_B)


def test_failed_pairing_attempts_are_limited_across_http_and_websocket(receiver, monkeypatch):
    server, _thread = receiver
    for _ in range(10):
        with pytest.raises(HTTPError) as rejected:
            post(server, 'incorrect-pairing-code')
        assert rejected.value.code == 401
    with pytest.raises(HTTPError) as limited:
        post(server, 'incorrect-pairing-code')
    assert limited.value.code == 429
    with pytest.raises(InvalidStatus) as limited_ws:
        connect(f'ws://127.0.0.1:{server.server_address[1]}/v1/realtime',
                additional_headers={'Authorization': 'Bearer incorrect-pairing-code'})
    assert limited_ws.value.response.status_code == 429
    monkeypatch.setattr('backend.mobile_sync_server.PAIRING_FAILURE_WINDOW_SECONDS', 0)
    assert post(server, server.issue_pairing_code(OWNER_A)) == 204


def signed_in(owner=OWNER_A):
    app = AppTest.from_file('app.py')
    app.session_state['authenticated'] = True
    app.session_state['auth_email'] = 'custom-code-test@example.com'
    app.session_state['auth_user_key'] = owner
    app.session_state['active_module'] = '设置'
    return app


def button(app, label):
    return next(value for value in app.button if value.label == label)


@pytest.fixture
def web_pairing_server(receiver, monkeypatch):
    server, thread = receiver
    monkeypatch.setenv('CCARE_SYNC_ENABLED', '1')
    st.cache_resource.clear()
    try:
        with patch('backend.mobile_sync_server.load_or_create_pairing_code', return_value=SECRET), patch(
            'backend.mobile_sync_server.ensure_background_server', return_value=(server, thread)
        ):
            yield server
    finally:
        st.cache_resource.clear()


@pytest.mark.parametrize('code,valid', [(CODE_A, True), ('short123', False)])
def test_web_form_preserves_submitted_code_after_page_and_history_navigation(web_pairing_server, code, valid):
    server = web_pairing_server
    app = signed_in().run(timeout=30)
    app.text_input(key='sync_custom_pairing_input').set_value(code)
    button(app, '保存自定义绑定码').click().run(timeout=30)
    assert not list(app.exception)
    assert server.verify_pairing_code(code) == (OWNER_A if valid else None)
    assert server.has_custom_pairing_code(OWNER_A) is valid

    for module in ('仪表盘', '询问记录', '手表数据分析'):
        button(app, module).click().run(timeout=30)
        assert not list(app.exception)
        assert app.session_state['active_module'] == module
        assert not any(value.key == 'sync_custom_pairing_input' for value in app.text_input)
        # Streamlit removes widget state when a page no longer renders its input.
        assert 'sync_custom_pairing_input' not in app.session_state

    button(app, '设置').click().run(timeout=30)
    assert not list(app.exception)
    assert app.text_input(key='sync_custom_pairing_input').value == code
    if valid:
        assert any('旧绑定码已失效' in value.value for value in app.success)
    else:
        assert any('16–64' in value.value for value in app.error)

    button(app, '个人实时信息').click().run(timeout=30)
    assert not any(value.key == 'sync_custom_pairing_input' for value in app.text_input)
    app.button(key='health_metric_steps').click().run(timeout=30)
    assert not list(app.exception)
    assert app.session_state['health_view'] == 'history'
    assert app.session_state['health_focus'] == '步数'
    assert not any(value.key == 'sync_custom_pairing_input' for value in app.text_input)
    button(app, '← 返回人体总览').click().run(timeout=30)
    assert not list(app.exception)
    assert not any(value.key == 'sync_custom_pairing_input' for value in app.text_input)
    button(app, '设置').click().run(timeout=30)
    assert not list(app.exception)
    assert app.text_input(key='sync_custom_pairing_input').value == code
    assert server.verify_pairing_code(code) == (OWNER_A if valid else None)


def test_web_form_does_not_restore_another_accounts_code(web_pairing_server):
    server = web_pairing_server
    app = signed_in().run(timeout=30)
    app.text_input(key='sync_custom_pairing_input').set_value(CODE_A)
    button(app, '保存自定义绑定码').click().run(timeout=30)
    button(app, '仪表盘').click().run(timeout=30)

    # Reuse the browser session while its authenticated owner changes.
    app.session_state['auth_user_key'] = OWNER_B
    app.session_state['auth_email'] = 'other-code-test@example.com'
    button(app, '设置').click().run(timeout=30)
    assert not list(app.exception)
    assert app.text_input(key='sync_custom_pairing_input').value == ''
    assert 'sync_pairing_notice' not in app.session_state
    assert server.verify_pairing_code(CODE_A) == OWNER_A
    assert not server.has_custom_pairing_code(OWNER_B)

    app.text_input(key='sync_custom_pairing_input').set_value(CODE_B)
    button(app, '保存自定义绑定码').click().run(timeout=30)
    assert server.verify_pairing_code(CODE_B) == OWNER_B
    app.session_state['auth_user_key'] = OWNER_A
    app.session_state['auth_email'] = 'custom-code-test@example.com'
    app.run(timeout=30)
    assert not list(app.exception)
    assert app.text_input(key='sync_custom_pairing_input').value == ''
    assert 'sync_pairing_notice' not in app.session_state
    assert server.verify_pairing_code(CODE_A) == OWNER_A


def test_stale_pairing_form_cannot_save_for_a_changed_account(web_pairing_server):
    server = web_pairing_server
    app = signed_in().run(timeout=30)
    app.text_input(key='sync_custom_pairing_input').set_value(CODE_A)
    # The old form's callback runs before the next render can clear its input.
    app.session_state['auth_user_key'] = OWNER_B
    app.session_state['auth_email'] = 'other-code-test@example.com'
    button(app, '保存自定义绑定码').click().run(timeout=30)
    assert not list(app.exception)
    assert not server.has_custom_pairing_code(OWNER_A)
    assert not server.has_custom_pairing_code(OWNER_B)
    assert server.verify_pairing_code(CODE_A) is None
    assert app.text_input(key='sync_custom_pairing_input').value == ''


def test_web_form_saves_hides_updates_and_clears_account_state(receiver, monkeypatch):
    server, thread = receiver
    monkeypatch.setenv('CCARE_SYNC_ENABLED', '1')
    st.cache_resource.clear()
    try:
        with patch('backend.mobile_sync_server.load_or_create_pairing_code', return_value=SECRET), patch(
            'backend.mobile_sync_server.ensure_background_server', return_value=(server, thread)
        ):
            app = signed_in().run(timeout=30)
            assert not list(app.exception)
            labels = {value.label for value in app.button}
            assert '重新生成设备绑定码' not in labels and '恢复自动生成绑定码' not in labels
            assert 'sync-pairing-code' not in '\n'.join(value.value for value in app.markdown)
            assert app.text_input(key='sync_custom_pairing_input').proto.type == TextInput.PASSWORD
            original = server.issue_pairing_code(OWNER_A)
            app.text_input(key='sync_custom_pairing_input').set_value('short123')
            button(app, '保存自定义绑定码').click().run(timeout=30)
            assert any('16–64' in value.value for value in app.error)
            assert app.text_input(key='sync_custom_pairing_input').value == 'short123'
            assert server.verify_pairing_code(original) == OWNER_A
            app.text_input(key='sync_custom_pairing_input').set_value(CODE_A)
            button(app, '保存自定义绑定码').click().run(timeout=30)
            assert not list(app.exception)
            assert server.verify_pairing_code(CODE_A) == OWNER_A
            assert server.verify_pairing_code(original) is None
            assert app.text_input(key='sync_custom_pairing_input').value == CODE_A
            assert any('当前使用自定义绑定码' in value.value for value in app.success)
            assert CODE_A not in '\n'.join(value.value for value in app.markdown)
            app.run(timeout=30)
            assert any('旧绑定码已失效' in value.value for value in app.success)
            assert app.text_input(key='sync_custom_pairing_input').value == CODE_A

            other = signed_in(OWNER_B).run(timeout=30)
            other.text_input(key='sync_custom_pairing_input').set_value(CODE_A)
            button(other, '保存自定义绑定码').click().run(timeout=30)
            assert not list(other.exception)
            assert any('不可用' in value.value for value in other.error)
            assert other.text_input(key='sync_custom_pairing_input').value == CODE_A
            assert not server.has_custom_pairing_code(OWNER_B)
            app.text_input(key='sync_custom_pairing_input').set_value(CODE_B)
            button(app, '保存自定义绑定码').click().run(timeout=30)
            assert not list(app.exception)
            assert server.has_custom_pairing_code(OWNER_A)
            assert server.verify_pairing_code(CODE_A) is None
            assert server.verify_pairing_code(CODE_B) == OWNER_A
            assert app.text_input(key='sync_custom_pairing_input').value == CODE_B
            assert '恢复自动生成绑定码' not in {value.label for value in app.button}
            button(app, '退出登录').click().run(timeout=30)
            assert not list(app.exception)
            assert 'sync_custom_pairing_input' not in app.session_state
            assert 'sync_custom_pairing_value' not in app.session_state
            assert 'sync_custom_pairing_owner' not in app.session_state
            assert 'sync_pairing_notice' not in app.session_state
    finally:
        st.cache_resource.clear()
