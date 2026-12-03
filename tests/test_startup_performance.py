"""Tests for non-blocking startup, BLE connection serialization, and credential fast-exit."""

import asyncio
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import tests  # Preload HA stubs
from custom_components.sesame5_ble.binary_sensor import Sesame5DoorBinarySensor
from custom_components.sesame5_ble.const import (
    CONF_CONNECTION_MODE,
    CONF_MODEL_ID,
    CONF_SECRET_KEY,
    CONNECTION_MODE_POWER_SAVING,
    CONNECTION_MODE_REALTIME,
    DOMAIN,
    ItemCode,
    ProductModel,
    ResultCode,
)
from custom_components.sesame5_ble.coordinator import Sesame5Coordinator
from custom_components.sesame5_ble.device import STATE_READY, Sesame5Device


class TestStartupPerformanceAndReliability(unittest.IsolatedAsyncioTestCase):
    """Verify startup speed optimizations preserve full stability and reliability."""

    async def test_empty_credential_grace_early_exit(self):
        """Verify empty credential list returns after short grace period, while non-empty waits for *_LAST."""
        hass = MagicMock()
        dev = Sesame5Device("AA:BB:CC:DD:EE:01", b"\x00" * 16, hass, model_id=ProductModel.SESAME_TOUCH_2.value)
        dev._client = MagicMock(is_connected=True)
        dev._state = STATE_READY

        # 1. Empty card list: returns quickly at grace timeout, NOT full 4.0s timeout
        with patch("custom_components.sesame5_ble.device.EMPTY_CREDENTIAL_GRACE_TIMEOUT", 0.05):
            with patch.object(dev, "send_command", new_callable=AsyncMock) as mock_cmd:
                mock_cmd.return_value = (ResultCode.SUCCESS, b"")
                t0 = time.monotonic()
                cards = await dev.request_cards(timeout=4.0)
                elapsed = time.monotonic() - t0
                self.assertEqual(cards, [])
                self.assertLess(elapsed, 0.3)

        # 2. Non-empty fingerprint list: *_FIRST arrives quickly, waits cleanly for *_LAST
        async def _stream_fingerprints(*args, **kwargs):
            async def _push():
                await asyncio.sleep(0.01)
                await dev._handle_publish(ItemCode.FINGERPRINT_FIRST.value, b"")
                await asyncio.sleep(0.08)
                await dev._handle_publish(
                    ItemCode.FINGERPRINT_NOTIFY.value,
                    bytes([1, 2, 0x11, 0x22, 4]) + b"Main",
                )
                await asyncio.sleep(0.02)
                await dev._handle_publish(ItemCode.FINGERPRINT_LAST.value, b"")

            dev._create_task(_push())
            return (ResultCode.SUCCESS, b"")

        with patch("custom_components.sesame5_ble.device.EMPTY_CREDENTIAL_GRACE_TIMEOUT", 0.05):
            with patch.object(dev, "send_command", side_effect=_stream_fingerprints):
                fps = await dev.request_fingerprints(timeout=2.0)
                self.assertEqual(len(fps), 1)
                self.assertEqual(fps[0]["name"], "Main")

    async def test_authenticate_does_not_block_on_keypad_credentials(self):
        """Keypad authenticate() returns after LOGIN without blocking on credential list downloads."""
        hass = MagicMock()
        dev = Sesame5Device("AA:BB:CC:DD:EE:02", b"\x00" * 16, hass, model_id=ProductModel.SESAME_TOUCH_2.value)
        dev._client = MagicMock(is_connected=True)
        dev._session_token = b"\x01\x02\x03\x04"

        async def _accept_login(*args, **kwargs):
            dev._logged_in.set()

        cred_started = asyncio.Event()
        cred_can_finish = asyncio.Event()

        async def _slow_fetch(*args, **kwargs):
            cred_started.set()
            await cred_can_finish.wait()
            return []

        with patch.object(dev, "_transmit", side_effect=_accept_login):
            with patch.object(dev, "_fetch_credential_list_unlocked", side_effect=_slow_fetch):
                t0 = time.monotonic()
                await dev.authenticate()
                elapsed = time.monotonic() - t0
                # authenticate() must return right after LOGIN without awaiting slow credentials
                self.assertLess(elapsed, 0.1)
                self.assertTrue(dev.is_ready)

                await asyncio.wait_for(cred_started.wait(), timeout=0.2)
                self.assertTrue(dev.is_syncing)

                # Concurrent credential call must serialize via _credential_lock cleanly
                concurrent_task = asyncio.create_task(dev.request_passcodes())
                await asyncio.sleep(0.02)
                self.assertFalse(concurrent_task.done())

                cred_can_finish.set()
                await asyncio.wait_for(concurrent_task, timeout=0.5)
                self.assertFalse(dev.is_syncing)

    async def test_concurrent_ble_connect_serialized_via_shared_lock(self):
        """Simultaneous connect() calls across devices serialize GATT handshake to prevent BLE contention."""
        hass = MagicMock()
        hass.data = {}

        dev_lock = Sesame5Device("AA:BB:CC:DD:EE:11", b"\x00" * 16, hass, model_id=ProductModel.SESAME_5.value)
        dev_kp = Sesame5Device("AA:BB:CC:DD:EE:12", b"\x00" * 16, hass, model_id=ProductModel.SESAME_TOUCH_2.value)

        active_connects = 0
        max_concurrent = 0

        async def _mock_gatt(dev_obj):
            nonlocal active_connects, max_concurrent
            active_connects += 1
            max_concurrent = max(max_concurrent, active_connects)
            await asyncio.sleep(0.05)
            dev_obj._client = MagicMock(is_connected=True)
            dev_obj._session_token = b"\x01\x02\x03\x04"
            active_connects -= 1

        async def _lock_gatt():
            await _mock_gatt(dev_lock)

        async def _kp_gatt():
            await _mock_gatt(dev_kp)

        with patch.object(dev_lock, "_connect_gatt", new=_lock_gatt):
            with patch.object(dev_kp, "_connect_gatt", new=_kp_gatt):
                await asyncio.gather(dev_lock.connect(), dev_kp.connect())

        self.assertEqual(max_concurrent, 1)
        self.assertIn(DOMAIN, hass.data)
        self.assertIn("ble_connect_lock", hass.data[DOMAIN])

    async def test_power_saving_disconnect_deferred_while_syncing(self):
        """Power-saving idle disconnect must defer when background sync is active."""
        hass = MagicMock()
        hass.loop = asyncio.get_running_loop()
        hass.async_create_task = asyncio.create_task
        entry = MagicMock()
        entry.data = {CONF_CONNECTION_MODE: CONNECTION_MODE_POWER_SAVING}
        entry.options = {}

        dev = Sesame5Device("AA:BB:CC:DD:EE:13", b"\x00" * 16, hass, model_id=ProductModel.SESAME_TOUCH_2.value)
        dev._client = MagicMock(is_connected=True)
        dev._credentials_in_progress = True
        dev.disconnect = AsyncMock()

        coord = Sesame5Coordinator(hass, entry, dev)

        scheduled_callbacks = []

        def _fake_call_later(h, delay, cb):
            scheduled_callbacks.append((delay, cb))
            return MagicMock()

        with patch("custom_components.sesame5_ble.coordinator.async_call_later", side_effect=_fake_call_later):
            coord._schedule_power_saving_disconnect(delay=10)
            self.assertEqual(len(scheduled_callbacks), 1)

            # Fire first timer while is_syncing=True -> must NOT disconnect, must reschedule (delay=5)
            _, first_cb = scheduled_callbacks[0]
            first_cb(None)
            dev.disconnect.assert_not_called()
            self.assertEqual(len(scheduled_callbacks), 2)
            self.assertEqual(scheduled_callbacks[1][0], 5)

            # Now finish sync -> second timer triggers disconnect cleanly
            dev._credentials_in_progress = False
            _, second_cb = scheduled_callbacks[1]
            second_cb(None)
            await asyncio.sleep(0.01)
            dev.disconnect.assert_awaited_once()

    async def test_non_blocking_startup_when_core_starting(self):
        """During HA CoreState.not_running/starting, async_setup_entry completes immediately without awaiting BLE."""
        import custom_components.sesame5_ble as init_mod
        from homeassistant.core import CoreState

        for startup_state in (CoreState.not_running, CoreState.starting):
            mock_hass = MagicMock()
            mock_hass.state = startup_state
            mock_hass.data = {}
            mock_hass.async_create_task = asyncio.create_task
            mock_hass.services.has_service.return_value = False
            mock_hass.config_entries.async_forward_entry_setups = AsyncMock()
            mock_hass.config_entries.async_entries.return_value = []

            created_bg_tasks = []

            def _fake_bg_task(hass_arg, coro, name):
                t = asyncio.create_task(coro)
                created_bg_tasks.append(t)
                return t

            class FakeConfigEntry:
                def __init__(self):
                    self.entry_id = f"entry_{startup_state.value}"
                    self.data = {
                        "address": "AA:BB:CC:DD:EE:21",
                        CONF_SECRET_KEY: "00" * 16,
                        CONF_MODEL_ID: ProductModel.SESAME_5.value,
                        CONF_CONNECTION_MODE: CONNECTION_MODE_REALTIME,
                    }
                    self.options = {}
                    self.runtime_data = None
                    self.async_on_unload = MagicMock()
                    self.add_update_listener = MagicMock()

                def async_create_background_task(self, hass_arg, coro, name):
                    return _fake_bg_task(hass_arg, coro, name)

            fake_entry = FakeConfigEntry()

            sync_started = asyncio.Event()
            sync_release = asyncio.Event()

            async def _slow_connect(self_dev):
                sync_started.set()
                await sync_release.wait()
                self_dev._client = MagicMock(is_connected=True)
                self_dev._state = STATE_READY

            with patch.object(Sesame5Device, "authenticate", new=_slow_connect):
                with patch("custom_components.sesame5_ble.async_register_admin_service"):
                    t0 = time.monotonic()
                    ok = await init_mod.async_setup_entry(mock_hass, fake_entry)
                    elapsed = time.monotonic() - t0

                self.assertTrue(ok)
                # Setup MUST finish near-instantly (< 0.1s) without blocking on slow BLE handshake
                self.assertLess(elapsed, 0.1)
                mock_hass.config_entries.async_forward_entry_setups.assert_awaited_once()
                self.assertEqual(len(created_bg_tasks), 1)

                # Wait until background task actually enters BLE authenticate(), then release it
                await asyncio.wait_for(sync_started.wait(), timeout=0.2)
                sync_release.set()
                await asyncio.wait_for(created_bg_tasks[0], timeout=0.5)
                # Give _async_reconnect_loop a tick to finish setting data/status if delegated
                for _ in range(5):
                    if getattr(fake_entry.runtime_data, "_reconnect_task", None) is None:
                        break
                    await asyncio.sleep(0.01)
                await fake_entry.runtime_data.shutdown()

    async def test_startup_refresh_retry_backoff_and_door_restore(self):
        """Power-saving startup refresh retries on transient failure; door sensor restores with data=None."""
        hass = MagicMock()
        entry = MagicMock()
        entry.data = {
            "address": "AA:BB:CC:DD:EE:22",
            CONF_CONNECTION_MODE: CONNECTION_MODE_POWER_SAVING,
            CONF_MODEL_ID: ProductModel.SESAME_5.value,
        }
        entry.options = {}

        dev = Sesame5Device("AA:BB:CC:DD:EE:22", b"\x00" * 16, hass, model_id=ProductModel.SESAME_5.value)
        coord = Sesame5Coordinator(hass, entry, dev)

        # 1. Door sensor restores last 'on' state even when coordinator.data starts as None
        door_sensor = Sesame5DoorBinarySensor(coord, entry)
        last_on = MagicMock()
        last_on.state = "on"
        with patch.object(door_sensor, "async_get_last_state", new_callable=AsyncMock, return_value=last_on):
            await door_sensor.async_added_to_hass()
        self.assertTrue(dev.door_open)
        self.assertTrue(door_sensor.is_on)

        # 2. Power-saving startup refresh fails once then succeeds on retry
        dev.authenticate = AsyncMock(side_effect=[TimeoutError("BLE proxy booting"), None])
        with patch("custom_components.sesame5_ble.coordinator.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            await coord.async_startup_refresh()
        self.assertEqual(dev.authenticate.await_count, 2)
        self.assertTrue(coord.last_update_success)
        mock_sleep.assert_awaited_once_with(5)

    async def test_core_running_uses_first_refresh_and_unload_cleans_domain_data(self):
        """When CoreState.running, async_setup_entry awaits first refresh and unload cleans DOMAIN lock."""
        import custom_components.sesame5_ble as init_mod
        from homeassistant.core import CoreState
        from homeassistant.exceptions import ConfigEntryNotReady

        mock_hass = MagicMock()
        mock_hass.state = CoreState.running
        mock_hass.data = {}
        mock_hass.services.has_service.return_value = False
        mock_hass.config_entries.async_forward_entry_setups = AsyncMock()
        mock_hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
        mock_hass.config_entries.async_entries.return_value = []
        mock_hass.config_entries.async_loaded_entries.return_value = []

        class FakeEntry:
            def __init__(self, entry_id, addr):
                self.entry_id = entry_id
                self.data = {
                    "address": addr,
                    CONF_SECRET_KEY: "00" * 16,
                    CONF_MODEL_ID: ProductModel.SESAME_5.value,
                    CONF_CONNECTION_MODE: CONNECTION_MODE_POWER_SAVING,
                }
                self.options = {}
                self.runtime_data = None
                self.async_on_unload = MagicMock()
                self.add_update_listener = MagicMock()
                self.async_create_background_task = MagicMock()

        entry1 = FakeEntry("e1", "AA:BB:CC:DD:EE:31")
        entry2 = FakeEntry("e2", "AA:BB:CC:DD:EE:32")

        # 1. CoreState.running propagates ConfigEntryNotReady when first refresh raises it
        with patch.object(
            Sesame5Coordinator,
            "async_config_entry_first_refresh",
            new_callable=AsyncMock,
            side_effect=ConfigEntryNotReady("transient BLE error"),
        ) as mock_first_refresh:
            with patch("custom_components.sesame5_ble.async_register_admin_service"):
                with self.assertRaises(ConfigEntryNotReady):
                    await init_mod.async_setup_entry(mock_hass, entry1)
        mock_first_refresh.assert_awaited_once()
        entry1.async_create_background_task.assert_not_called()

        # 2. Successful setup with shared lock populated, then unload cleans up DOMAIN when last entry unloads
        with patch.object(Sesame5Coordinator, "async_config_entry_first_refresh", new_callable=AsyncMock):
            with patch("custom_components.sesame5_ble.async_register_admin_service"):
                self.assertTrue(await init_mod.async_setup_entry(mock_hass, entry1))
                self.assertTrue(await init_mod.async_setup_entry(mock_hass, entry2))

        from custom_components.sesame5_ble.device import _get_shared_connect_lock

        _get_shared_connect_lock(mock_hass)
        self.assertIn(DOMAIN, mock_hass.data)

        # Unload entry1 while entry2 still exists -> DOMAIN kept
        mock_hass.config_entries.async_loaded_entries.return_value = [entry2]
        self.assertTrue(await init_mod.async_unload_entry(mock_hass, entry1))
        self.assertIn(DOMAIN, mock_hass.data)

        # Unload entry2 (no remaining loaded entries) -> check unload removes DOMAIN
        mock_hass.config_entries.async_loaded_entries.return_value = []
        self.assertTrue(await init_mod.async_unload_entry(mock_hass, entry2))
        self.assertNotIn(DOMAIN, mock_hass.data)


if __name__ == "__main__":
    unittest.main()
