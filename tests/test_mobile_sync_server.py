from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

from backend.mobile_sync_server import (
    create_server,
    lan_address_score,
    sanitize_consent_audit,
    sanitize_device_info,
    sanitize_snapshot,
)


MASTER_SECRET = "test-pairing-code-123456"
OWNER_A = "a" * 20
OWNER_B = "b" * 20


def snapshot_payload() -> dict:
    return {
        "schemaVersion": 1,
        "updatedAt": 1_750_000_000_000,
        "source": "CCare Watch",
        "metrics": {
            "steps": 8123,
            "distanceMeters": 5342.5,
            "climbedMeters": 18.0,
            "altitudeMeters": 72.0,
            "calories": 420,
            "moderateHighIntensityMinutes": 36,
            "activeHours": 9,
            "dailyActivityMinutes": 58,
            "workoutRecords": 1,
        },
        "workouts": [],
    }


def consent_audit_payload() -> dict:
    return {
        "schemaVersion": 1,
        "installationId": "12345678-1234-4234-9234-123456789abc",
        "event": "health_authorization_granted",
        "occurredAt": 1_750_000_000_000,
        "policyVersion": "2026-07-17",
    }


class MobileSyncServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.audit_path = Path(self.temp_dir.name) / "mobile_consent_audit.json"
        self.generation_path = Path(self.temp_dir.name) / "pairing_generations.json"
        self.server = create_server(
            "127.0.0.1",
            0,
            MASTER_SECRET,
            audit_path=self.audit_path,
            generation_path=self.generation_path,
        )
        self.token_a = self.server.issue_pairing_code(OWNER_A)
        self.token_b = self.server.issue_pairing_code(OWNER_B)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp_dir.cleanup()

    def post(
        self,
        token: str,
        payload: dict | None = None,
        path: str = "/v1/mobile-snapshot",
    ) -> int:
        request = Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload or snapshot_payload()).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=utf-8",
            },
        )
        with urlopen(request, timeout=2) as response:
            return response.status

    def health_status(self) -> dict:
        with urlopen(f"{self.base_url}/health", timeout=2) as response:
            return json.loads(response.read().decode("utf-8"))

    def test_authorized_snapshot_is_available_to_paired_agent_only(self) -> None:
        self.assertEqual(self.post(self.token_a), 204)
        stored = self.server.latest_paired_snapshot(OWNER_A)
        self.assertEqual(stored["metrics"]["steps"], 8123)
        self.assertEqual(stored["source"], "CCare Watch")
        history = self.server.paired_snapshot_history(OWNER_A)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["metrics"]["steps"], 8123)
        status = self.health_status()
        self.assertEqual(status, {"status": "ok"})
        self.assertEqual(self.server.latest_paired_snapshot(OWNER_B), {})
        self.assertEqual(list(Path(self.temp_dir.name).iterdir()), [])

    def test_history_keeps_latest_snapshot_for_each_day(self) -> None:
        first = snapshot_payload()
        self.assertEqual(self.post(self.token_a, first), 204)

        same_day = snapshot_payload()
        same_day["updatedAt"] += 60_000
        same_day["metrics"]["steps"] = 9001
        self.assertEqual(self.post(self.token_a, same_day), 204)

        next_day = snapshot_payload()
        next_day["updatedAt"] += 86_400_000
        next_day["metrics"]["steps"] = 4321
        self.assertEqual(self.post(self.token_a, next_day), 204)

        history = self.server.paired_snapshot_history(OWNER_A)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["metrics"]["steps"], 9001)
        self.assertEqual(history[1]["metrics"]["steps"], 4321)

    def test_websocket_stream_accepts_only_paired_realtime_snapshot(self) -> None:
        websocket_url = self.base_url.replace("http://", "ws://") + "/v1/realtime"
        with connect(
            websocket_url,
            additional_headers={"Authorization": f"Bearer {self.token_a}"},
            open_timeout=2,
        ) as websocket:
            ready = json.loads(websocket.recv(timeout=2))
            self.assertEqual(ready["type"], "ready")
            self.assertEqual(self.server.realtime_connection_count, 1)
            websocket.send(
                json.dumps(
                    {
                        "type": "device_hello",
                        "device": {
                            "manufacturer": "HUAWEI",
                            "model": "ELS-AN00",
                            "osVersion": "Android 12 (API 31)",
                            "appVersion": "1.0.0",
                            "deviceType": "phone_or_tablet",
                            "serialNumber": "must-not-be-retained",
                        },
                    }
                )
            )
            device_acknowledgement = json.loads(websocket.recv(timeout=2))
            self.assertEqual(device_acknowledgement["type"], "device_ack")
            self.assertNotIn("connectedDevices", self.health_status())
            connected_devices = self.server.receiver_status(
                OWNER_A,
                include_devices=True
            )["connectedDevices"]
            self.assertEqual(len(connected_devices), 1)
            self.assertEqual(connected_devices[0]["manufacturer"], "HUAWEI")
            self.assertEqual(connected_devices[0]["model"], "ELS-AN00")
            self.assertNotIn("serialNumber", connected_devices[0])
            self.assertFalse(connected_devices[0]["hasSnapshot"])
            websocket.send(
                json.dumps(
                    {
                        "type": "snapshot",
                        "payload": snapshot_payload(),
                    }
                )
            )
            acknowledgement = json.loads(websocket.recv(timeout=2))
            self.assertEqual(acknowledgement["type"], "snapshot_ack")
            self.assertEqual(
                acknowledgement["updatedAt"],
                snapshot_payload()["updatedAt"],
            )
            self.assertTrue(
                self.server.receiver_status(
                    OWNER_A,
                    include_devices=True
                )["connectedDevices"][0]["hasSnapshot"]
            )

        self.assertEqual(self.server.latest_paired_snapshot(OWNER_A)["metrics"]["steps"], 8123)
        self.assertEqual(self.server.realtime_connection_count, 0)
        self.assertNotIn("connectedDevices", self.health_status())
        self.assertEqual(
            self.server.receiver_status(
                OWNER_A,
                include_devices=True,
            )["connectedDevices"],
            [],
        )

    def test_websocket_stream_rejects_wrong_pairing_code(self) -> None:
        websocket_url = self.base_url.replace("http://", "ws://") + "/v1/realtime"
        with self.assertRaises(InvalidStatus) as caught:
            connect(
                websocket_url,
                additional_headers={"Authorization": "Bearer incorrect-pairing-code"},
                open_timeout=2,
            )
        self.assertEqual(caught.exception.response.status_code, 401)
        self.assertEqual(self.server.realtime_connection_count, 0)
        self.assertEqual(self.server.latest_paired_snapshot(OWNER_A), {})

    def test_wrong_pairing_code_is_rejected(self) -> None:
        with self.assertRaises(HTTPError) as caught:
            self.post("incorrect-pairing-code")
        self.assertEqual(caught.exception.code, 401)
        self.assertEqual(self.server.latest_paired_snapshot(OWNER_A), {})
        self.assertEqual(self.server.paired_snapshot_history(OWNER_A), [])

    def test_snapshot_schema_rejects_unknown_or_boolean_metrics(self) -> None:
        unknown = snapshot_payload()
        unknown["metrics"]["heartRate"] = 80
        self.assertIsNone(sanitize_snapshot(unknown))

        boolean_value = snapshot_payload()
        boolean_value["metrics"]["steps"] = True
        self.assertIsNone(sanitize_snapshot(boolean_value))

    def test_device_info_keeps_display_metadata_only(self) -> None:
        cleaned = sanitize_device_info(
            {
                "manufacturer": " HUAWEI ",
                "model": "Pura 80\x00",
                "osVersion": "Android 16",
                "appVersion": "1.0.0",
                "deviceType": "phone",
                "imei": "must-not-be-retained",
            }
        )
        self.assertIsNotNone(cleaned)
        self.assertEqual(cleaned["manufacturer"], "HUAWEI")
        self.assertEqual(cleaned["model"], "Pura 80")
        self.assertNotIn("imei", cleaned)
        self.assertIsNone(sanitize_device_info({"imei": "identifier-only"}))

    def test_authorized_consent_audit_is_stored_without_health_data(self) -> None:
        self.assertEqual(
            self.post(self.token_a, consent_audit_payload(), "/v1/consent-audit"),
            204,
        )
        stored = json.loads(self.audit_path.read_text(encoding="utf-8"))
        self.assertEqual(len(stored["events"]), 1)
        self.assertEqual(stored["events"][0]["event"], "health_authorization_granted")
        self.assertEqual(stored["events"][0]["userKey"], OWNER_A)
        self.assertNotIn("metrics", stored["events"][0])

    def test_accounts_are_isolated_and_pairing_rotation_revokes_old_token(self) -> None:
        snapshot_a = snapshot_payload()
        snapshot_b = snapshot_payload()
        snapshot_b["metrics"]["steps"] = 2222
        self.assertEqual(self.post(self.token_a, snapshot_a), 204)
        self.assertEqual(self.post(self.token_b, snapshot_b), 204)

        self.assertEqual(
            self.server.latest_paired_snapshot(OWNER_A)["metrics"]["steps"],
            8123,
        )
        self.assertEqual(
            self.server.latest_paired_snapshot(OWNER_B)["metrics"]["steps"],
            2222,
        )

        self.server.delete_user_data(OWNER_A)
        self.assertEqual(self.server.latest_paired_snapshot(OWNER_A), {})
        self.assertEqual(
            self.server.latest_paired_snapshot(OWNER_B)["metrics"]["steps"],
            2222,
        )
        with self.assertRaises(HTTPError) as caught:
            self.post(self.token_a)
        self.assertEqual(caught.exception.code, 401)
        replacement = self.server.issue_pairing_code(OWNER_A)
        self.assertNotEqual(replacement, self.token_a)
        self.assertEqual(self.post(replacement), 204)

    def test_pairing_token_tampering_is_rejected(self) -> None:
        tampered = self.token_a[:-1] + ("A" if self.token_a[-1] != "A" else "B")
        self.assertIsNone(self.server.verify_pairing_code(tampered))

    def test_consent_audit_rejects_unknown_event_and_invalid_identifier(self) -> None:
        unknown = consent_audit_payload()
        unknown["event"] = "health_data_uploaded"
        self.assertIsNone(sanitize_consent_audit(unknown))

        invalid_identifier = consent_audit_payload()
        invalid_identifier["installationId"] = "account-open-id"
        self.assertIsNone(sanitize_consent_audit(invalid_identifier))

    def test_lan_address_ranking_rejects_proxy_and_prefers_wifi(self) -> None:
        self.assertEqual(lan_address_score("Mihomo", "198.18.0.1"), -1)
        self.assertEqual(lan_address_score("Loopback", "127.0.0.1"), -1)
        self.assertGreater(
            lan_address_score("WLAN", "192.168.1.105"),
            lan_address_score("本地连接* 2", "192.168.137.1"),
        )


if __name__ == "__main__":
    unittest.main()
