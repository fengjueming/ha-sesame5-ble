"""Tests for multi-lock / multi-keypad isolation, concurrency, security, and English-only code."""

import asyncio
import glob
import os
import re
import struct
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import tests  # Preload HA stubs
from custom_components.sesame5_ble import _get_coordinators_from_call
from custom_components.sesame5_ble.config_flow import Sesame5ConfigFlow
from custom_components.sesame5_ble.const import (
    CONF_ADDRESS,
    CONF_LINKED_LOCK,
    CONF_SECRET_KEY,
    ItemCode,
    ProductModel,
    ResultCode,
    SIGNAL_SESAME_HISTORY_UPDATE,
)
from custom_components.sesame5_ble.coordinator import Sesame5Coordinator
from custom_components.sesame5_ble.device import STATE_READY, Sesame5Device
from custom_components.sesame5_ble.helpers import HistoryTagType, HistoryType, Sesame5HistoryRecord


def _make_password_history(record_id: int, timestamp: int, tag_name: str = "") -> Sesame5HistoryRecord:
    raw = bytearray(35)
    raw[0] = 0
    raw[1:5] = struct.pack("<I", record_id)
    raw[5] = HistoryType.BLE_UNLOCK.value
    raw[6:10] = struct.pack("<I", timestamp)
    raw[17] = 0
    raw[18] = HistoryTagType.PASSWORD.value
    raw[19:35] = b"\x01" * 16
    record = Sesame5HistoryRecord(bytes(raw))
    record.tag_name = tag_name
    return record


class TestMultiDeviceSecurityAndLocalization(unittest.IsolatedAsyncioTestCase):
    """Verify multi-lock + multi-keypad safety, concurrency locks, validation, and English code."""

    def test_zero_non_ascii_in_python_source(self):
        """Ensure all hardcoded strings/logs/errors in Python code are English only (UI uses translations/*.json)."""
        base = os.path.join(os.path.dirname(os.path.dirname(__file__)), "custom_components", "sesame5_ble")
        violations = []
        for path in sorted(glob.glob(os.path.join(base, "*.py"))):
            with open(path, encoding="utf-8") as f:
                for idx, line in enumerate(f, 1):
                    if re.search(r"[^\x00-\x7f]", line):
                        violations.append(f"{os.path.basename(path)}:{idx}: {line.strip()}")
        self.assertEqual(violations, [])

    def test_service_target_resolution_multiple_locks_and_keypads(self):
        """Verify _get_coordinators_from_call isolates locks vs keypads and handles multiple keypads."""
        from homeassistant.exceptions import HomeAssistantError

        hass = MagicMock()

        def _make_entry(entry_id: str, addr: str, is_keypad: bool):
            entry = MagicMock()
            entry.entry_id = entry_id
            entry.domain = "sesame5_ble"
            coord = MagicMock()
            coord.address = addr
            coord.device = MagicMock()
            coord.device.is_keypad = is_keypad
            entry.runtime_data = coord
            return entry

        lock_entry = _make_entry("e_lock1", "11:11:11:11:11:11", False)
        kp1_entry = _make_entry("e_kp1", "AA:AA:AA:AA:AA:01", True)
        kp2_entry = _make_entry("e_kp2", "AA:AA:AA:AA:AA:02", True)

        entries_map = {
            "e_lock1": lock_entry,
            "e_kp1": kp1_entry,
            "e_kp2": kp2_entry,
        }
        hass.config_entries.async_get_entry.side_effect = lambda eid: entries_map.get(eid)

        # 1. Only 1 lock and 0 keypads: untargeted call must NOT select the lock!
        hass.config_entries.async_entries.return_value = [lock_entry]
        call_empty = MagicMock(data={})
        self.assertEqual(_get_coordinators_from_call(hass, call_empty), [])

        # 2. Explicitly targeting a lock by address or device_id raises translated HomeAssistantError
        call_lock_addr = MagicMock(data={"address": "11:11:11:11:11:11"})
        with self.assertRaises(HomeAssistantError) as ctx_not_kp:
            _get_coordinators_from_call(hass, call_lock_addr)
        self.assertEqual(ctx_not_kp.exception.translation_domain, "sesame5_ble")
        self.assertEqual(ctx_not_kp.exception.translation_key, "target_not_keypad")

        # 3. Multiple keypads exist + no target -> raises translated HomeAssistantError (no arbitrary guess)
        hass.config_entries.async_entries.return_value = [lock_entry, kp1_entry, kp2_entry]
        with self.assertRaises(HomeAssistantError) as ctx_multi:
            _get_coordinators_from_call(hass, call_empty)
        self.assertEqual(ctx_multi.exception.translation_domain, "sesame5_ble")
        self.assertEqual(ctx_multi.exception.translation_key, "multiple_keypads_unspecified")

        # 4. Target device_id passed as list[str] selects and deduplicates targeted keypads only
        dev_kp1 = MagicMock(config_entries={"e_kp1"})
        dev_kp2 = MagicMock(config_entries={"e_kp2"})
        dev_reg = MagicMock()
        dev_reg.async_get.side_effect = lambda did: {"d_kp1": dev_kp1, "d_kp2": dev_kp2}.get(did)
        with patch("custom_components.sesame5_ble.dr.async_get", return_value=dev_reg):
            call_multi = MagicMock(data={"device_id": ["d_kp1", "d_kp2", "d_kp1"]})
            coords = _get_coordinators_from_call(hass, call_multi)
            self.assertEqual([c.address for c in coords], ["AA:AA:AA:AA:AA:01", "AA:AA:AA:AA:AA:02"])

    async def test_duplicate_history_broadcast_suppressed_and_stale_unlock_ignored(self):
        """Duplicate _on_device_update calls must NOT delete multiple OTPs; stale unlock ignored."""
        hass = MagicMock()
        hass.async_create_task = asyncio.create_task

        now_ts = int(time.time())
        dev_lock = Sesame5Device("11:11:11:11:11:11", b"\x00" * 16, hass, model_id=ProductModel.SESAME_5.value)
        dev_lock._client = MagicMock(is_connected=True)
        dev_lock._state = STATE_READY
        entry_lock = MagicMock(data={"address": "11:11:11:11:11:11"}, options={})

        coord_lock = Sesame5Coordinator(hass, entry_lock, dev_lock)

        dispatched = []
        with patch(
            "custom_components.sesame5_ble.coordinator.async_dispatcher_send",
            side_effect=lambda h, sig, payload: dispatched.append((sig, payload)),
        ):
            # 1. Process history record #50 and trigger multiple status/disconnect notifications
            dev_lock._history = _make_password_history(50, now_ts)
            coord_lock._on_device_update()
            coord_lock._on_device_update()
            coord_lock._on_device_update()
            self.assertEqual(len(dispatched), 1)
            self.assertEqual(dispatched[0][0], SIGNAL_SESAME_HISTORY_UPDATE)

            # 2. Same record on disconnect (_state != READY) must not re-dispatch
            dev_lock._state = "disconnected"
            coord_lock._on_device_update()
            self.assertEqual(len(dispatched), 1)

            # 3. Newer history record #51 DOES dispatch again
            dev_lock._state = STATE_READY
            dev_lock._history = _make_password_history(51, now_ts + 5)
            coord_lock._on_device_update()
            self.assertEqual(len(dispatched), 2)

        # 4. Stale history record (1 hour before OTP creation) must NOT delete newly created OTP
        dev_kp = Sesame5Device("AA:AA:AA:AA:AA:01", b"\x00" * 16, hass, model_id=ProductModel.SESAME_TOUCH_2.value)
        dev_kp._client = MagicMock(is_connected=True)
        dev_kp._state = STATE_READY
        dev_kp.add_passcode = AsyncMock()
        dev_kp.delete_passcode = AsyncMock()
        entry_kp = MagicMock(data={"address": "AA:AA:AA:AA:AA:01"}, options={CONF_LINKED_LOCK: "11:11:11:11:11:11"})
        coord_kp = Sesame5Coordinator(hass, entry_kp, dev_kp)

        await coord_kp.async_add_passcode("1234", name="FreshOTP", one_time=True)
        stale_hist = _make_password_history(40, now_ts - 3600)
        coord_kp._on_history_broadcast({"address": "11:11:11:11:11:11", "history": stale_hist})
        await asyncio.sleep(0.01)
        dev_kp.delete_passcode.assert_not_awaited()
        self.assertIn("1234", coord_kp._temp_passcodes)

        # Fresh live unlock at now_ts triggers deletion cleanly
        live_hist = _make_password_history(52, now_ts + 1)
        coord_kp._on_history_broadcast({"address": "11:11:11:11:11:11", "history": live_hist})
        await asyncio.sleep(0.01)
        dev_kp.delete_passcode.assert_awaited_once_with("1234")
        self.assertNotIn("1234", coord_kp._temp_passcodes)

    async def test_concurrent_send_command_serialized_via_tx_lock(self):
        """Concurrent send_command calls with same ItemCode serialize so futures never overwrite."""
        hass = MagicMock()
        dev = Sesame5Device("AA:BB:CC:DD:EE:55", b"\x00" * 16, hass, model_id=ProductModel.SESAME_5.value)
        dev._client = MagicMock(is_connected=True)
        dev._state = STATE_READY
        dev._cipher = MagicMock()
        dev._cipher.encrypt.side_effect = lambda d: b"\xAA" + d

        active_tx = 0
        max_tx = 0

        async def _mock_transmit(data, is_encrypted=True):
            nonlocal active_tx, max_tx
            active_tx += 1
            max_tx = max(max_tx, active_tx)
            await asyncio.sleep(0.02)
            # Deliver matching response while still inside wait window
            item = data[1]  # encrypted mock prepends 0xAA
            asyncio.get_running_loop().call_soon(
                lambda: asyncio.create_task(dev._handle_response(item, ResultCode.SUCCESS.value, b""))
            )
            active_tx -= 1

        with patch.object(dev, "_transmit", new=_mock_transmit):
            r1, r2 = await asyncio.gather(
                dev.send_command(ItemCode.LOCK, b"\x01\x41"),
                dev.send_command(ItemCode.LOCK, b"\x01\x42"),
            )

        self.assertEqual(r1[0], ResultCode.SUCCESS)
        self.assertEqual(r2[0], ResultCode.SUCCESS)
        self.assertEqual(max_tx, 1)

    async def test_disconnect_mid_connect_closes_stale_client(self):
        """If disconnect() is called while establish_connection() is in flight, close stale client."""
        hass = MagicMock()
        dev = Sesame5Device("AA:BB:CC:DD:EE:66", b"\x00" * 16, hass, model_id=ProductModel.SESAME_5.value)
        stale_client = MagicMock(is_connected=True)
        stale_client.disconnect = AsyncMock()
        conn_entered = asyncio.Event()
        conn_release = asyncio.Event()

        async def _slow_establish(*args, **kwargs):
            conn_entered.set()
            await conn_release.wait()
            return stale_client

        with patch("custom_components.sesame5_ble.device.async_ble_device_from_address", return_value=None):
            with patch("custom_components.sesame5_ble.device.establish_connection", new=_slow_establish):
                connect_task = asyncio.create_task(dev._connect_gatt())
                await conn_entered.wait()
                await dev.disconnect()
                conn_release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await connect_task

        stale_client.disconnect.assert_awaited_once()
        self.assertIsNone(dev._client)

    async def test_config_flow_mac_validation_and_error_distinction(self):
        """Verify invalid MAC rejection, hyphen normalization, and connection vs auth error distinction."""
        hass = MagicMock()
        flow = Sesame5ConfigFlow()
        flow.hass = hass

        # 1. Invalid MAC format rejected cleanly
        res_bad = await flow.async_step_manual({CONF_ADDRESS: "not-a-mac"})
        self.assertEqual(res_bad["type"], "form")
        self.assertEqual(res_bad["errors"][CONF_ADDRESS], "invalid_address")

        # 2. Hyphenated MAC normalized cleanly to colon uppercase
        with patch.object(flow, "async_step_auth", new_callable=AsyncMock) as mock_auth:
            await flow.async_step_manual({CONF_ADDRESS: "aa-bb-cc-dd-ee-77", "model": "Sesame 5"})
            self.assertEqual(flow._selected_address, "AA:BB:CC:DD:EE:77")
            mock_auth.assert_awaited_once()

        # 3. Auth step maps BLE transport errors to cannot_connect and key errors to invalid_auth
        flow_auth = Sesame5ConfigFlow()
        flow_auth.hass = hass
        flow_auth._selected_address = "AA:BB:CC:DD:EE:77"
        flow_auth._selected_model = "Sesame 5"
        flow_auth._selected_model_id = ProductModel.SESAME_5.value

        with patch("custom_components.sesame5_ble.config_flow.Sesame5Device") as mock_dev_cls:
            dev_inst = mock_dev_cls.return_value
            dev_inst.is_keypad = False
            dev_inst.disconnect = AsyncMock()
            dev_inst.authenticate = AsyncMock(side_effect=RuntimeError("BleakError: device not found"))
            res_conn = await flow_auth.async_step_auth({CONF_SECRET_KEY: "00" * 16})
            self.assertEqual(res_conn["errors"]["base"], "cannot_connect")

            dev_inst.authenticate = AsyncMock(side_effect=ValueError("LOGIN rejected"))
            res_auth = await flow_auth.async_step_auth({CONF_SECRET_KEY: "00" * 16})
            self.assertEqual(res_auth["errors"]["base"], "invalid_auth")

    async def test_translated_read_only_and_passcode_exceptions(self):
        """User-facing HomeAssistantError exceptions carry translation_domain and translation_key."""
        from homeassistant.exceptions import HomeAssistantError

        hass = MagicMock()
        dev = Sesame5Device("11:22:33:44:55:66", b"\x00" * 16, hass, model_id=ProductModel.SESAME_5.value)
        entry = MagicMock(data={"address": "11:22:33:44:55:66", "read_only": True}, options={})
        coord = Sesame5Coordinator(hass, entry, dev)

        for method, expected_key in (
            (coord.lock, "read_only_lock"),
            (coord.unlock, "read_only_unlock"),
            (coord.toggle, "read_only_operation"),
        ):
            with self.assertRaises(HomeAssistantError) as ctx:
                await method()
            self.assertEqual(ctx.exception.translation_domain, "sesame5_ble")
            self.assertEqual(ctx.exception.translation_key, expected_key)


if __name__ == "__main__":
    unittest.main()
