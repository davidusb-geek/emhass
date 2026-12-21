"""Unit and WebUI route tests for Home Battery Sizing & Techno-Economic ROI (`emhass.techno_economic`)."""

from __future__ import annotations

import asyncio
import logging
import pathlib

import pytest

from emhass import state_files, techno_economic, utils, web_server
from emhass.utils import RuntimeParamError


def _make_emhass_conf(tmp_path: pathlib.Path) -> dict[str, pathlib.Path]:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    return {
        "data_path": tmp_path,
        "root_path": repo_root / "src" / "emhass",
        "docs_path": repo_root / "docs",
        "config_path": tmp_path / "config.json",
        "defaults_path": repo_root / "src" / "emhass" / "data" / "config_defaults.json",
        "associations_path": repo_root / "src" / "emhass" / "data" / "associations.csv",
    }


def test_validate_webui_study_config_rejects_security_and_invalid_inputs():
    for forbidden_key in ("influxdb_host", "output_subdir", "hass_url", "long_lived_token"):
        with pytest.raises(RuntimeParamError, match="cannot be overridden"):
            techno_economic.validate_and_build_webui_study_config({forbidden_key: "evil"})

    with pytest.raises(RuntimeParamError, match="backend must be one of"):
        techno_economic.validate_and_build_webui_study_config({"backend": "sqlite"})

    with pytest.raises(RuntimeParamError, match="historic_days must be"):
        techno_economic.validate_and_build_webui_study_config({"historic_days": 3})

    with pytest.raises(RuntimeParamError, match="finite number"):
        techno_economic.validate_and_build_webui_study_config({"pv_sell_price": True})

    with pytest.raises(RuntimeParamError, match="1 to 6 candidate"):
        techno_economic.validate_and_build_webui_study_config({"batteries": []})

    with pytest.raises(RuntimeParamError, match="soc_max must exceed soc_min"):
        techno_economic.validate_and_build_webui_study_config(
            {
                "batteries": [
                    {
                        "name": "Bad SoC",
                        "nominal_capacity_wh": 5000,
                        "capex": 1500,
                        "soc_min": 0.80,
                        "soc_max": 0.80,
                    }
                ]
            }
        )


def test_compute_battery_techno_economic_three_candidates_and_xss_escaping(
    tmp_path: pathlib.Path,
):
    async def _run() -> None:
        emhass_conf = _make_emhass_conf(tmp_path)
        logger = logging.getLogger("test_techno_economic")
        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
        params = await utils.build_params(emhass_conf, secrets, config, logger)

        payload = {
            "study_title": '<script>alert("xss")</script>',
            "backend": "offline_demo",
            "historic_days": 14,
            "currency_symbol": "$",
            "compare_grid_arbitrage": False,
            "batteries": [
                {
                    "name": "<b>Pack 5</b>",
                    "nominal_capacity_wh": 5000,
                    "capex": 1500,
                    "charge_power_max_w": 2500,
                    "ac_rte": 0.80,
                },
                {
                    "name": "Pack 10",
                    "nominal_capacity_wh": 10000,
                    "capex": 2600,
                    "charge_power_max_w": 3000,
                    "ac_rte": 0.80,
                },
                {
                    "name": "Pack 15",
                    "nominal_capacity_wh": 15000,
                    "capex": 3600,
                    "charge_power_max_w": 3500,
                    "ac_rte": 0.82,
                },
            ],
        }

        result = await techno_economic.compute_battery_techno_economic(
            emhass_conf, params, payload, logger, get_data_from_file=True
        )
        assert result["data_source"] == "offline_demo"
        assert len(result["scenarios"]) == 4  # baseline + 3 packs
        assert len(result["marginal_roi"]) == 2  # 5->10 and 10->15
        assert set(result["tables"].keys()) == {
            "table1_energy_kpis",
            "table2_financial_roi",
            "table3_monthly_breakdown",
            "table4_sensitivity",
        }

        inj = techno_economic.get_injection_dict_battery_roi(result)
        assert "<script>alert(" not in inj["subsubtitle0"]
        assert "&lt;script&gt;" in inj["subsubtitle0"]
        assert "&lt;b&gt;Pack 5&lt;/b&gt;" in inj["subsubtitle0"]
        assert 'class="roi-glossary-row"' in inj["subsubtitle0"]
        assert 'class="info-tip info-tip-down"' in inj["table1"]
        assert "Self-Sufficiency (Autarky)" in inj["table1"]
        assert "Net Present Value" in inj["table2"]
        assert "Internal Rate of Return" in inj["table2"]
        assert "Levelized Cost of Storage" in inj["table2"]
        for expected_key in (
            "figure_0",
            "figure_roi_monthly",
            "figure_roi_dispatch",
            "figure_roi_energy",
            "figure_roi_autarky",
            "figure_roi_soc_heatmap",
            "figure_roi_duration",
            "figure_roi_sensitivity",
            "table1",
            "table2",
            "table3",
            "table4",
        ):
            assert expected_key in inj

        # Chart titles should be unnumbered so tabbed and All-View layouts never look out of order
        for fig in result["figures"].values():
            title_txt = str(fig.layout.title.text or "")
            assert not title_txt.startswith(("1.", "2.", "3.", "4.", "5.", "6.", "7.", "8."))

    asyncio.run(_run())


def test_dynamic_sizing_takeaway_adapts_to_npv_and_arbitrage():
    fin = techno_economic.FinancialAssumptions(
        currency="€",
        discount_rate=0.03,
        horizon_lifetime_years=15,
    )
    sc_pv = techno_economic.BatteryScenario(
        key="cand_pv",
        candidate_key="cand",
        candidate_name="Custom 7 kWh",
        label="Custom 7 kWh (PV-Only)",
        mode="pv_only",
        color="#0ea5e9",
        use_battery=True,
        capex_eur=1200.0,
        nominal_capacity_wh=7000.0,
        charge_power_max_w=3000.0,
        discharge_power_max_w=3000.0,
        soc_min=0.10,
        soc_max=1.00,
        ac_rte=0.85,
        nocharge_from_grid=True,
        inverter_is_hybrid=False,
    )
    sc_arb = techno_economic.BatteryScenario(
        key="cand_arb",
        candidate_key="cand",
        candidate_name="Custom 7 kWh",
        label="Custom 7 kWh (PV + Grid Arbitrage)",
        mode="arbitrage",
        color="#38bdf8",
        use_battery=True,
        capex_eur=1200.0,
        nominal_capacity_wh=7000.0,
        charge_power_max_w=3000.0,
        discharge_power_max_w=3000.0,
        soc_min=0.10,
        soc_max=1.00,
        ac_rte=0.85,
        nocharge_from_grid=False,
        inverter_is_hybrid=False,
    )

    # Case A: Positive NPV + strongly profitable TOU grid arbitrage
    takeaway_pos = techno_economic.build_sizing_takeaway_html(
        scenarios=[sc_pv, sc_arb],
        metrics={
            "cand_pv": {"efc_nominal": 210.0},
            "cand_arb": {"efc_nominal": 290.0},
        },
        roi={
            "cand_pv": {
                "npv_15_eur": 640.0,
                "nominal_payback_yr": 6.8,
                "irr_15_pct": 8.4,
                "year1_savings_eur": 190.0,
            },
            "cand_arb": {
                "npv_15_eur": 1120.0,
                "nominal_payback_yr": 5.1,
                "irr_15_pct": 12.1,
                "year1_savings_eur": 245.0,
            },
        },
        marginal_rows=[],
        fin=fin,
    )
    assert "Best 15-year NPV candidate is <strong>Custom 7 kWh</strong>" in takeaway_pos
    assert "+640 €" in takeaway_pos
    assert "set_nocharge_from_grid: false" in takeaway_pos

    # Case B: Negative NPV + high-cycling low-gain TOU arbitrage
    takeaway_neg = techno_economic.build_sizing_takeaway_html(
        scenarios=[sc_pv, sc_arb],
        metrics={
            "cand_pv": {"efc_nominal": 180.0},
            "cand_arb": {"efc_nominal": 295.0},
        },
        roi={
            "cand_pv": {
                "npv_15_eur": -250.0,
                "nominal_payback_yr": 13.5,
                "irr_15_pct": 0.9,
                "year1_savings_eur": 92.0,
            },
            "cand_arb": {
                "npv_15_eur": -245.0,
                "nominal_payback_yr": 13.4,
                "irr_15_pct": 1.0,
                "year1_savings_eur": 95.0,
            },
        },
        marginal_rows=[],
        fin=fin,
    )
    assert "no candidate reaches positive 15-year NPV" in takeaway_neg
    assert "target CAPEX ≤ <strong>950 €</strong>" in takeaway_neg
    assert "set_nocharge_from_grid: true" in takeaway_neg


def test_cached_csv_history_arbitrage_and_validators(tmp_path: pathlib.Path):
    merged = techno_economic.deep_merge_study_config(
        techno_economic.DEFAULT_STUDY_CONFIG,
        {"financial": {"discount_rate": 0.04}, "currency_symbol": "£"},
    )
    assert merged["financial"]["discount_rate"] == pytest.approx(0.04)
    assert merged["currency_symbol"] == "£"

    cfg = techno_economic.validate_and_build_webui_study_config(
        {
            "study_title": "Custom Study",
            "currency_symbol": "£",
            "backend": "auto",
            "historic_days": 16,
            "use_cached_history": True,
            "pv_sell_price": 0.03,
            "load_peak_hours_cost": 0.25,
            "load_offpeak_hours_cost": 0.12,
            "compare_grid_arbitrage": True,
            "include_deferrable_loads": False,
            "inverter_is_hybrid": True,
            "lookahead_days": 2,
            "elec_inflation_rate": 0.03,
            "discount_rate": 0.04,
            "annual_degradation_rate": 0.01,
            "horizon_warranty_years": 10,
            "horizon_lifetime_years": 15,
            "shared_circuit_power_w": 0,
        }
    )
    assert cfg["sensitivity"]["shared_circuit_power_w"] is None

    async def _run() -> None:
        emhass_conf = _make_emhass_conf(tmp_path)
        logger = logging.getLogger("test_cached_csv")
        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
        params = await utils.build_params(emhass_conf, secrets, config, logger)
        import copy

        rh_conf, _, _ = utils.get_yaml_parse(copy.deepcopy(params), logger)

        cache_dir = tmp_path / "battery_techno_economic"
        cache_dir.mkdir(parents=True, exist_ok=True)
        df_synth = techno_economic.generate_synthetic_year_data(rh_conf, days=16)
        df_synth.to_csv(cache_dir / "webui_history_16d.csv")

        out = await techno_economic.compute_battery_techno_economic(
            emhass_conf,
            params,
            {
                "backend": "auto",
                "historic_days": 16,
                "use_cached_history": True,
                "compare_grid_arbitrage": True,
                "batteries": [
                    {"name": "Pack A", "nominal_capacity_wh": 5000, "capex": 1400},
                    {"name": "Pack B", "nominal_capacity_wh": 10000, "capex": 2500},
                ],
            },
            logger,
            get_data_from_file=False,
        )
        assert out["data_source"] == "cached_history"
        assert len(out["scenarios"]) == 5  # baseline + 2 * (pv_only + arbitrage)

    asyncio.run(_run())


def test_web_server_battery_techno_economic_action_route(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    async def _run() -> None:
        emhass_conf = _make_emhass_conf(tmp_path)
        logger = logging.getLogger("test_web_techno_economic")
        state_files.settle_layout(emhass_conf)
        state_files.ensure_signing_key(emhass_conf, logger)

        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
        params = await utils.build_params(emhass_conf, secrets, config, logger)
        await state_files.write_params(emhass_conf, emhass_conf["config_path"], params)

        monkeypatch.setitem(web_server.emhass_conf, "data_path", tmp_path)
        monkeypatch.setitem(web_server.emhass_conf, "private_path", tmp_path)
        monkeypatch.setitem(web_server.emhass_conf, "config_path", emhass_conf["config_path"])
        monkeypatch.setitem(web_server.emhass_conf, "defaults_path", emhass_conf["defaults_path"])
        monkeypatch.setitem(
            web_server.emhass_conf, "associations_path", emhass_conf["associations_path"]
        )

        client = web_server.app.test_client()

        bad_resp = await client.post(
            "/action/battery-techno-economic",
            json={"historic_days": -10},
        )
        assert bad_resp.status_code == 400
        bad_body = await bad_resp.get_data(as_text=True)
        assert "Battery sizing & ROI refused" in bad_body

        ok_resp = await client.post(
            "/action/battery-techno-economic",
            json={
                "backend": "offline_demo",
                "historic_days": 10,
                "compare_grid_arbitrage": False,
                "batteries": [
                    {
                        "name": "Test 5kWh",
                        "nominal_capacity_wh": 5000,
                        "capex": 1600,
                        "charge_power_max_w": 2500,
                        "ac_rte": 0.75,
                    }
                ],
            },
        )
        assert ok_resp.status_code == 200
        ok_body = await ok_resp.get_data(as_text=True)
        assert "Action battery-techno-economic executed" in ok_body

        tpl_resp = await client.get("/template")
        assert tpl_resp.status_code == 200
        tpl_html = await tpl_resp.get_data(as_text=True)
        assert "Home Battery Sizing &amp; Techno-Economic ROI Analysis" in tpl_html
        assert 'data-plot-key="figure_roi_sensitivity"' in tpl_html

    asyncio.run(_run())
