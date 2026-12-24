"""Tests for generated_at attribute and last-post order on sensor.optim_status (#1181)."""

import asyncio
import json
import logging
import os
import pathlib
import re
import tempfile
import unittest
from datetime import UTC, datetime

import pandas as pd

from emhass import command_line, retrieve_hass
from tests.test_ha_reply_bounds import (
    _full_publish_frame,
    _full_publish_input,
    _RecordingHomeAssistant,
    _rh,
)

logger = logging.getLogger("test_optim_status_generated_at")
ISO_UTC_MS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")


def _write_csv(data_path: pathlib.Path, frame: pd.DataFrame, mtime: float) -> pathlib.Path:
    csv_path = data_path / command_line.default_csv_filename
    frame.to_csv(csv_path, index_label="timestamp")
    os.utime(csv_path, (mtime, mtime))
    return csv_path


class TestOptimStatusGeneratedAt(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_multi_inverter_publish import _params

        _params()

    def test_publish_rank_places_optim_status_after_forecasts(self):
        rank = command_line._publish_rank
        self.assertGreater(
            rank({"name": "optim_status", "type_var": "optim_status"}),
            rank({"name": "P_PV", "type_var": "power"}),
        )
        self.assertEqual(rank({"name": "cost_fun_profit", "type_var": "cost_fun"}), 6)
        self.assertEqual(rank({"name": "unit_load_cost", "type_var": "unit_load_cost"}), 6)
        self.assertEqual(rank({"name": "unit_prod_price", "type_var": "unit_prod_price"}), 6)
        self.assertEqual(rank({"name": "P_PV", "type_var": "power"}), 7)
        self.assertEqual(rank({"name": "optim_status", "type_var": "optim_status"}), 8)

    async def test_publish_data_sets_generated_at_from_csv_mtime_and_posts_status_last(self):
        mtime = datetime(2026, 10, 30, 12, 34, 56, 789000, tzinfo=UTC).timestamp()
        expected = "2026-10-30T12:34:56.789Z"
        captured: dict[str, dict] = {}

        with tempfile.TemporaryDirectory() as tmp:
            data_path = pathlib.Path(tmp)
            conf = {"data_path": data_path, "root_path": data_path}
            _write_csv(data_path, _full_publish_frame(), mtime)
            async with _RecordingHomeAssistant() as ha:
                rh = _rh(ha.url)
                rh.emhass_conf = conf
                orig_post_data = rh.post_data

                async def spy_post_data(*args, **kwargs):
                    resp, payload = await orig_post_data(*args, **kwargs)
                    entity_id = args[2] if len(args) > 2 else kwargs["entity_id"]
                    captured[entity_id] = payload
                    return resp, payload

                rh.post_data = spy_post_data
                input_data_dict = {**_full_publish_input(rh), "emhass_conf": conf}
                try:
                    await command_line.publish_data(input_data_dict, logger)
                finally:
                    await rh.close()
                posted = ha.posted()

        self.assertEqual(posted[-1], "sensor.optim_status")
        attrs = captured["sensor.optim_status"]["attributes"]
        self.assertEqual(attrs["generated_at"], expected)
        self.assertRegex(attrs["generated_at"], ISO_UTC_MS_RE)

    async def test_saved_entity_persists_generated_at_for_continual_publish_and_prefix(self):
        mtime = datetime(2026, 10, 30, 13, 0, 1, 234000, tzinfo=UTC).timestamp()
        expected = "2026-10-30T13:00:01.234Z"

        with tempfile.TemporaryDirectory() as tmp:
            data_path = pathlib.Path(tmp)
            conf = {"data_path": data_path, "root_path": data_path}
            _write_csv(data_path, _full_publish_frame(), mtime)
            async with _RecordingHomeAssistant() as ha:
                saver = _rh(ha.url)
                saver.emhass_conf = conf
                input_data_dict = {**_full_publish_input(saver), "emhass_conf": conf}
                try:
                    await command_line.publish_data(
                        input_data_dict, logger, entity_save=True, dont_post=True
                    )
                finally:
                    await saver.close()

                metadata = json.loads(
                    (data_path / "entities" / "metadata.json").read_text(
                        encoding=retrieve_hass._metadata_encoding()
                    )
                )
                self.assertEqual(
                    metadata["sensor.optim_status"]["attributes"]["generated_at"], expected
                )

                # Re-publish via publish_prefix (which calls publish_json)
                captured: dict[str, dict] = {}
                repub_rh = _rh(ha.url)
                repub_rh.emhass_conf = conf
                orig_post_data = repub_rh.post_data

                async def spy_post_data(*args, **kwargs):
                    resp, payload = await orig_post_data(*args, **kwargs)
                    entity_id = args[2] if len(args) > 2 else kwargs["entity_id"]
                    captured[entity_id] = payload
                    return resp, payload

                repub_rh.post_data = spy_post_data
                repub_input = {**_full_publish_input(repub_rh), "emhass_conf": conf}
                repub_input["params"]["passed_data"]["publish_prefix"] = "all"
                try:
                    await command_line.publish_data(repub_input, logger)
                finally:
                    await repub_rh.close()
                posted = ha.posted()

        self.assertEqual(posted[-1], "sensor.optim_status")
        self.assertEqual(captured["sensor.optim_status"]["attributes"]["generated_at"], expected)

    async def test_in_memory_frame_sets_generated_at_and_posts_last(self):
        captured: dict[str, dict] = {}
        async with _RecordingHomeAssistant() as ha:
            rh = _rh(ha.url)
            orig_post_data = rh.post_data

            async def spy_post_data(*args, **kwargs):
                resp, payload = await orig_post_data(*args, **kwargs)
                entity_id = args[2] if len(args) > 2 else kwargs["entity_id"]
                captured[entity_id] = payload
                return resp, payload

            rh.post_data = spy_post_data
            frame = _full_publish_frame()
            try:
                await command_line.publish_data(
                    _full_publish_input(rh), logger, opt_res_latest=frame
                )
                first = captured["sensor.optim_status"]["attributes"]["generated_at"]
                await asyncio.sleep(0.01)
                await command_line.publish_data(
                    _full_publish_input(rh), logger, opt_res_latest=frame
                )
            finally:
                await rh.close()
            posted = ha.posted()

        self.assertEqual(posted[-1], "sensor.optim_status")
        self.assertRegex(first, ISO_UTC_MS_RE)
        self.assertEqual(captured["sensor.optim_status"]["attributes"]["generated_at"], first)

    async def test_in_publish_order_places_optim_status_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            entities = pathlib.Path(tmp)
            metadata = {
                "sensor.optim_status": {"name": "optim_status", "type_var": "optim_status"},
                "sensor.p_pv_forecast": {"name": "P_PV", "type_var": "power"},
                "sensor.total_cost_fun_value": {
                    "name": "cost_fun_profit",
                    "type_var": "cost_fun",
                },
                "sensor.p_batt_forecast": {"name": "P_batt", "type_var": "batt"},
            }
            (entities / command_line.default_metadata_json).write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            files = [
                "sensor.optim_status.json",
                "sensor.p_pv_forecast.json",
                "sensor.total_cost_fun_value.json",
                "sensor.p_batt_forecast.json",
            ]
            ordered = await command_line._in_publish_order(files, entities)
        self.assertEqual(
            ordered,
            [
                "sensor.p_batt_forecast.json",
                "sensor.total_cost_fun_value.json",
                "sensor.p_pv_forecast.json",
                "sensor.optim_status.json",
            ],
        )


if __name__ == "__main__":
    unittest.main()
