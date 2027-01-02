import bz2
import copy
import logging
import os
import pickle
import threading
import time
from itertools import combinations
from math import ceil, isfinite

import cvxpy as cp
import numpy as np
import pandas as pd

from emhass import energy_tax, utils
from emhass.coordinator.site import site_inverter, site_kind, site_problem

# Most segments accepted for battery_stress_segments / inverter_stress_segments
# (see Optimization._get_stress_segments for why this bound is generous).
STRESS_SEGMENTS_MAX = 100

# Bound exact SOC-floor subset search for large battery fleets. 128 covers all
# multi-floor subsets for seven batteries; larger fleets also get a bounded
# single-retained-floor pass before the all-relaxed fallback.
MAX_SOC_RECOVERY_SUBSET_TRIALS = 128

# Keys the thermal model actually reads from a load's thermal_config (issue #943).
# Any other key is silently ignored, so a typo such as the singular
# `min_temperature` (the model reads the list key `min_temperatures`) yields a
# load that never schedules, with no feedback; we warn on unrecognized keys.
THERMAL_CONFIG_KNOWN_KEYS = frozenset(
    {
        "heating_rate",
        "cooling_constant",
        "start_temperature",
        "min_temperatures",
        "max_temperatures",
        "desired_temperatures",
        "overshoot_temperature",
        "penalty_factor",
        "sense",
        "thermal_inertia",
        "prior_heat",
    }
)
# Common singular typo -> (correct list key, what that key controls). The role
# tailors the guidance so the hint for `desired_temperature` talks about the soft
# target rather than the hard min/max comfort band.
THERMAL_CONFIG_KEY_HINTS = {
    "min_temperature": ("min_temperatures", "the hard comfort band"),
    "max_temperature": ("max_temperatures", "the hard comfort band"),
    "target_temperature": ("min_temperatures/max_temperatures", "the hard comfort band"),
    "desired_temperature": (
        "desired_temperatures",
        "the soft target used with overshoot_temperature",
    ),
}

# Tie-break weight for PV curtailment timing (issue #342): must be far below
# real tariff coefficients (~1e-4 $/W per step) yet large enough for the LP to
# act on (above HiGHS dual feasibility tolerance once multiplied by realistic
# curtailment powers in W).
CURTAILMENT_TIEBREAK_EPS = 1e-7

# Price of spilled PV on a hybrid inverter that does not curtail (#1150). Spill only
# competes with a negative price (export at a loss, import that pays) or with an inverter
# stress cost, never with a positive price: spilling instead of exporting at +p loses p,
# and instead of serving a load loses the import price. So in each time step the base is
# the size of the more negative of that step's import and export price, doubled
# (SPILL_PRICE_FACTOR) so spilling stays the last resort, and floored at SPILL_PRICE_FLOOR
# so a step with only positive prices still prices it (as a tie-break). The price is per
# step on purpose: one negative step must not raise the price of spilling in the other
# steps, or the battery would be paid to make room for PV in steps that have nothing to do
# with it. The top-segment marginal rate of the spilling inverters' stress cost is added
# on top. Anything dearer would pay the battery to make room for PV it would otherwise
# spill, and override the user's battery weights on every clipping day.
SPILL_PRICE_FACTOR = 2.0
SPILL_PRICE_FLOOR = 1e-3
SPILL_LOG_MAX_STEPS = 10

# Multi-battery symmetry-breaking tie-break (issue #610): with N>1 batteries of
# identical (or near-identical) cost/efficiency, the LP has many equally-optimal
# ways to split charge/discharge across batteries. A tiny index-scaled usage
# tilt breaks the tie at the LP/MILP optimum: it penalizes total throughput
# (charge + discharge combined) scaled by battery index, so on an exact tie
# the lowest-index battery is preferred for both charging and discharging.
# It never overrides a real cost/efficiency difference.
#
# Sizing: the smallest realistic difference this must stay dominated by is a
# 0.1% round-trip-efficiency delta between two otherwise-identical batteries
# (see test_epsilon_dominance in test_multi_battery_optimization.py) at the
# cheapest realistic tariff; 1e-9 is ~5 orders of magnitude below that.
#
# This only guarantees a unique mathematical optimum, not that the solver
# reports it: HiGHS is a MILP solver and stops once it is within
# lp_solver_mip_rel_gap of that optimum (default 0.01), several orders larger
# than this tilt's own contribution to the objective. Within that gap the
# solver is free to return any plan it likes, so strict run-to-run
# determinism needs a tight (or zero) lp_solver_mip_rel_gap - the same knob
# that governs general schedule repeatability, not something specific to
# multi-battery.
BATTERY_TIEBREAK_EPS = 1e-9

# Per-inverter curtailment split tie-break (#1150): two curtailing inverters with equal
# efficiencies share the same optimum for any split of the curtailed energy, and each
# P_PV_curtailment_{i} is a setpoint an executor sends. An index-scaled tilt on top of the
# timing weights makes the lowest-index inverter curtail first on an exact tie. Sized and
# bounded like BATTERY_TIEBREAK_EPS (see above). Like that one, it makes the
# mathematical optimum unique, but the solver reports it only within its tolerances,
# so a strictly deterministic split needs a tight lp_solver_mip_rel_gap and is not
# guaranteed on long horizons (a larger value would be visible but makes HiGHS time out).
INVERTER_TIEBREAK_EPS = 1e-9

# Battery-first priority (issue #834/#1002): when set_battery_first_priority is
# on, importing from the grid while the battery is still above its minimum SoC is
# penalized at this multiple of the prevailing import tariff. Making it a soft
# penalty rather than a hard constraint means the optimizer still prefers to drain
# the battery before importing (the penalty dwarfs any realistic tariff gradient,
# so drain-first wins at any currency/price scale) but can always fall back to
# importing when that is the only feasible option (e.g. recharging to a terminal
# SoC target with no PV), instead of returning infeasible. The gate confines the
# penalty to slots where the battery still holds charge, and the per-step import
# floor (#1253) exempts import no schedule can avoid, such as a load above what PV
# and the battery can deliver, so an aggressive factor is safe.
BATTERY_FIRST_IMPORT_PENALTY_FACTOR = 100.0

# Soft terminal-SoC target, the same treatment #1002 gave set_battery_first_priority.
# A hard equality on the horizon's net energy change turns the solve infeasible
# whenever the requested soc_final simply cannot be reached. That collides with
# set_nodischarge_to_grid on AC-coupled systems: when PV already covers the load a
# large SoC shed has no local deficit to discharge into, and export is (correctly)
# closed off, so no schedule exists (#936 vs #795). Enforcing the target through
# non-negative slacks priced far above any realistic tariff keeps it met exactly
# whenever that is possible, while a contradictory target relaxes to the closest
# reachable SoC instead of returning infeasible.
SOC_FINAL_DEVIATION_PENALTY_FACTOR = 100.0
# Big-M factor on grid import under costfun "self-consumption" (see
# _build_objective_function). The terminal-SoC penalty is scaled by the same factor.
SELF_CONSUMPTION_BIGM = 1e3
# Soft per-step SoC floor (soc_floor, #1348). A hard floor makes the solve infeasible
# when a run starts under it, so each step's miss below the floor goes into a
# non-negative shortfall priced at this multiple of the largest import or export price
# by size (per Wh, the same 0.001 and self-consumption scaling as the soc_final
# penalty; by size, so a horizon of zero or negative prices still prices it). It
# is charged per Wh and per step, with no time_step factor, so one step of shortfall
# costs more than any energy trade the plan could win with it at any step length:
# 10x over the 100x of SOC_FINAL_DEVIATION_PENALTY_FACTOR and
# BATTERY_FIRST_IMPORT_PENALTY_FACTOR, so the floor wins against soc_final whenever it
# can be held. A factor of 100 still lost to soc_final in testing. Battery-first is
# the exception: dropping to soc_min + 1% opens a whole step of import at no penalty,
# which no per-Wh price fully outweighs, so a floor within about
# 0.1 x discharge power x time step (Wh) of that level can still lose to it. A larger
# factor only narrows that band, and it scales the objective up whenever the floor
# cannot be met.
SOC_FLOOR_SHORTFALL_PENALTY_FACTOR = 1000.0
# Default big-M (deg C) for the per-source max_supply_temperature gate on
# shared thermal tanks. When allow_k = 0 the gate must leave the tank
# temperature unconstrained, so M must be at least (highest feasible tank
# temperature - lowest source cap). 100 covers domestic hot-water tanks; the
# gate widens it per tank when a configured max_temperatures says the tank can
# run hotter (e.g. industrial or glycol systems).
SHARED_TANK_CAP_BIG_M_TEMP = 100.0

# Near-term window (in optimization steps) for start-below-floor recovery. A
# shared thermal tank that starts below a minimum it must meet within this many
# steps (e.g. a heating zone dipping below its comfort floor on a cold morning)
# cannot jump back into band in a single step, so a hard floor would make the
# problem infeasible. Such a tank gets its floors priced instead of hard for the
# run (see SHARED_TANK_START_RECOVERY_PENALTY). A floor that only rises later
# than this can be reached by planning ahead and does not trigger it.
SHARED_TANK_START_RECOVERY_STEPS = 6

# Objective weight (per degree C per step) on the shortfall below a configured
# floor once a tank starts below a near-term one. It dominates energy prices, so
# the tank recovers as fast as its sources allow and then holds the floor, while
# a tank that physically cannot catch up yet does not make the run infeasible.
SHARED_TANK_START_RECOVERY_PENALTY = 1000.0

# How far (deg C) a thermal_battery bound may give way when free gains or losses
# alone carry the store past it (see _free_gain_breach). The excess is priced
# at SHARED_TANK_START_RECOVERY_PENALTY, so this only has to be large enough
# never to bind.
THERMAL_FREE_GAIN_RELIEF = 100.0

# Highest COP a heat pump is given: utils.calculate_cop_heatpump and
# utils.cop_from_tank_temperature both clip to it. Bounds a DP-refinable COP,
# whose value is only known after the refinement.
HEAT_PUMP_COP_MAX = 8.0


# Resolution of a fractional operating requirement (issue #1105), in timesteps. HiGHS
# accepts a binary within 1e-6 of an integer, so a remainder step of ``r`` steps with
# ``r`` near 1e-6 can be reported as an "almost full" or "almost off" step instead of the
# remainder step: the energy stays exact but the full/remainder split is not
# determinable (measured with the 3 kW test load: failures at r <= 1e-6, none at 2e-6 and
# above, for 100 W to 22 kW), and a remainder of about 1e-8 steps or less can make the
# strict solve numerically infeasible. A requirement within 1e-5 steps (10x that
# tolerance) of a whole number of steps is therefore taken as that whole number, up or
# down, and a positive requirement below 1e-5 steps is raised to 1e-5 steps (never
# dropped, never promoted to a full step), in the required steps and the energy target
# alike. The error is at most ``1e-5 * nominal * dt`` Wh and ``1e-5 * dt`` of run time per
# load and request (0.015 Wh, 18 ms for 3 kW at 30 min). Only loads with a remainder step
# use it. See docs/advanced_math_model.md.
FRACTIONAL_STEP_RESOLUTION = 1e-5
# Gurobi/CPLEX integer feasibility tolerance while a remainder step is active (their default
# 1e-5 equals the resolution above; HiGHS' 1e-6 does not need it).
REMAINDER_INTEGRALITY_TOL = 1e-7


def _snap_to_whole_steps(steps: float):
    """Return the whole number of steps ``steps`` is within the resolution of, else None.

    Snaps in either direction, only to >= 1 (a positive requirement never becomes "no
    requirement"). Only called for a load that carries a remainder step.
    """
    nearest = round(steps)
    tol = max(FRACTIONAL_STEP_RESOLUTION, 16 * np.finfo(float).eps * abs(steps))
    return int(nearest) if nearest >= 1 and abs(steps - nearest) <= tol else None


def _cop_upper_bound(cops) -> float:
    """Highest COP a source can have this run. A DP-refinable heat pump's COP is a
    cp.Parameter that the refinement re-values, so it is bounded by the COP clip
    rather than by today's value."""
    return HEAT_PUMP_COP_MAX if isinstance(cops, cp.Parameter) else float(np.max(cops))


def _is_sequence(value) -> bool:
    """True for a list, tuple or numpy array with at least one dimension."""
    if isinstance(value, np.ndarray):
        return value.ndim > 0
    return isinstance(value, list | tuple)


def _coordinated_plan(opt, *args, **kwargs):
    """Plan with the coordinator `optimization_backend` names.

    The coordinator is emhass.coordinator, imported only when a coordinator
    backend is configured, so a default configuration never loads it.

    Args:
        opt: The calling Optimization (its configuration, logger and time step).
        *args, **kwargs: perform_optimization's own arguments, passed through.

    Returns:
        tuple[pandas.DataFrame | None, str | None]: The plan, with the columns
        perform_optimization returns plus the coordinator's own (fed_*), and
        None; or None and why not, when the coordinator cannot plan this
        configuration, so the caller runs the default cvxpy solver.
    """
    # Set by the coordinator: what its remote solvers run, for the default
    # solver to plan around if it does not plan (reset first: EMHASS may hand
    # the same object back next run)
    opt.fed_running, opt.fed_remote_status, opt.fed_site_remotes = {}, {}, []
    reason = _coordinated_config_problem(opt.optim_conf) or _coordinated_plant_problem(
        opt.plant_conf
    )
    if reason:
        opt.logger.warning(f"optimization_backend: {reason}; using the default solver")
        # the remotes it last committed still run their plans: the default
        # solver plans around them
        try:
            from emhass.coordinator.backend import note_running

            data_opt = kwargs.get("data_opt", args[0] if args else None)
            if data_opt is not None:
                note_running(opt, data_opt)
        except Exception as exc:  # noqa: BLE001 - the fallback runs regardless
            opt.logger.warning(f"optimization_backend: the remotes' plans are not known ({exc})")
        return None, reason
    from emhass.coordinator.backend import optimize

    # Whatever happens in the coordinator, a plan is published: any failure
    # is logged and the default solver plans instead, live run or dry run.
    opt.fed_fallback_reason = None
    kwargs = _soc_endpoints_as_the_default_solver(opt, kwargs)
    try:
        res = optimize(opt, *args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - the fallback is the point
        reason = f"the coordinator raised {type(exc).__name__}: {exc}"
        opt.logger.error(f"optimization_backend: {reason}; using the default solver")
        return None, reason
    if res is None:
        # The coordinator logged why, and says so here.
        reason = getattr(opt, "fed_fallback_reason", None)
        return None, str(reason) if reason else "the coordinator cannot plan this configuration"
    return res, None


def _remotes_running_w(opt):
    """What the coordinator's remote solvers run (W per slot), for the default
    solver to plan around; None without any."""
    if not getattr(opt, "fed_running", None):
        return None
    from emhass.coordinator.backend import fallback_load_w

    return fallback_load_w(opt)


def _remote_columns(opt) -> dict:
    """The coordinator's remotes' statuses and powers for a fallback's results."""
    if not (getattr(opt, "fed_running", None) or getattr(opt, "fed_site_remotes", None)):
        return {}
    from emhass.coordinator.backend import fallback_columns

    return fallback_columns(opt)


def _soc_endpoints_as_the_default_solver(opt, kwargs: dict) -> dict:
    """soc_init and soc_final filled in as the default solver fills them: a
    missing one from the other, and the target only when both are missing.
    The coordinator would fill each from the target, so a run given only
    soc_init would plan a different day. One battery only: the coordinator
    declines more."""
    if not opt.optim_conf.get("set_use_battery"):
        return kwargs
    init, final = kwargs.get("soc_init"), kwargs.get("soc_final")
    # one battery's endpoints as a one-element list, as the default solver
    # takes them; a longer list is left for the coordinator to decline
    if isinstance(init, list | tuple) and len(init) == 1:
        init = init[0]
    if isinstance(final, list | tuple) and len(final) == 1:
        final = final[0]
    if isinstance(init, list | tuple) or isinstance(final, list | tuple):
        return kwargs
    target = opt.plant_conf.get("battery_target_state_of_charge")
    if isinstance(target, list | tuple):
        target = target[0] if target else None
    if init is None:
        init = final if final is not None else target
    if final is None:
        final = init
    return {**kwargs, "soc_init": init, "soc_final": final}


def _net_of_remotes(
    p_load: pd.Series | np.ndarray, committed_w: np.ndarray
) -> tuple[pd.Series | np.ndarray, np.ndarray]:
    """The house's load with what the remote solvers run (W, + = drawn) added,
    kept >= 0 W (a physical power, as the default solver takes it); and what
    they supply beyond that load (W per slot, >= 0). `p_load`'s type (a
    Series or an array) is kept."""
    load = np.asarray(p_load, dtype=float)
    net = load + np.asarray(committed_w, dtype=float)
    surplus = np.maximum(-net, 0.0)
    out = np.maximum(net, 0.0)
    if isinstance(p_load, pd.Series):
        return pd.Series(out, index=p_load.index, name=p_load.name), surplus
    return out, surplus


def _plus(values: pd.Series | np.ndarray, extra_w: np.ndarray) -> pd.Series | np.ndarray:
    """`values` + `extra_w`, keeping a Series' index and name."""
    out = np.asarray(values, dtype=float) + np.asarray(extra_w, dtype=float)
    if isinstance(values, pd.Series):
        return pd.Series(out, index=values.index, name=values.name)
    return out


def _warn_unheld_limits(opt) -> None:
    """On a fallback, say what of `site` the default solver does not hold:
    its nodes and limits, beyond the main meter and a hybrid inverter EMHASS's
    own keys describe (site.site_grid, site.site_inverter). For deferrable
    loads alone, deferrable_load_groups it does hold."""
    site = opt.optim_conf.get("site")
    if not site or site_problem(site):
        return
    kinds = [site_kind(e) for e in site]
    held = site_inverter(site, bool(opt.optim_conf.get("set_use_battery")))
    if "limit" in kinds or kinds.count("node") > (1 if held else 0):
        opt.logger.warning(
            "optimization_backend: the default solver does not hold site's nodes and limits "
            "(beyond the main meter and a hybrid inverter EMHASS's own model can hold); "
            "for deferrable loads alone, deferrable_load_groups is"
        )


def _with_backend(res, requested: str, fallback_reason: str | None, extra=None):
    """Mark which backend made the plan in `res`: the one requested, or cvxpy
    and why. Only with a coordinator backend requested, so a default
    configuration's results keep exactly their columns. `extra`: columns the
    coordinator left for a fallback (its remotes' statuses and powers).
    A backend EMHASS does not know is written as "unknown": a saved value is copied
    into every row, so it is not copied as it is."""
    if requested not in _BACKENDS:
        requested = "unknown"
    res["backend_requested"] = requested
    res["backend_used"] = "cvxpy" if fallback_reason else requested
    res["backend_fallback_reason"] = fallback_reason or ""
    for name, value in (extra or {}).items():
        res[name] = value
    return res


_BACKENDS = utils.OPTIMIZATION_BACKENDS


def _coordinated_plant_problem(plant_conf: dict) -> str | None:
    """Why the coordinator cannot plan this plant, or None if it can.

    It models one inverter. With more (number_of_inverters, #1150) the default
    solver plans, which holds each inverter and the PV and battery on it.
    """
    try:
        inverters = utils.validate_num_inverters(plant_conf)
    except utils.InverterConfigError as exc:
        return str(exc)
    if inverters > 1:
        return f"number_of_inverters is {inverters}; the coordinator models one inverter"
    if plant_conf.get("inverter_is_hybrid"):
        curves = [
            k
            for k in ("inverter_power_curve_dc_ac", "inverter_power_curve_ac_dc")
            if plant_conf.get(k)
        ]
        if curves:
            # The coordinator models a hybrid inverter by its scalar efficiencies.
            return f"{' and '.join(curves)}; the coordinator models efficiencies, not curves"
    return None


def _coordinated_config_problem(optim_conf: dict) -> str | None:
    """Why `optimization_backend` and `site` cannot be used as given, or None
    if they can.

    Both may come from a request as well as from the configuration, so they
    are checked for shape and type before anything reads them: a known
    backend, and `site` (site.site_problem).

    Args:
        optim_conf: The optimisation configuration.

    Returns:
        str | None: The problem, for the log; None when it can be used.
    """
    backend = optim_conf.get("optimization_backend")
    if backend == "admm":
        return "admm is planned for a later release, not available yet"
    if backend not in _BACKENDS:
        # Not quoted: the reason goes into every row of the plan
        return f"unknown backend (known: {', '.join(_BACKENDS)})"
    groups = optim_conf.get("deferrable_load_groups")
    if isinstance(groups, list) and len(groups) > utils.MAX_LOAD_GROUPS:
        # A configuration saved before the bound (or a heat_topology's groups): its
        # time and memory grow faster than the groups, so the default solver plans
        return f"more than {utils.MAX_LOAD_GROUPS} deferrable_load_groups"
    if optim_conf.get("site") is not None:
        return site_problem(optim_conf["site"])
    return None


class Optimization:
    r"""
    Optimize the deferrable load and battery energy dispatch problem using \
    the linear programming optimization technique. All equipement equations, \
    including the battery equations are hence transformed in a linear form.

    This class methods are:

    - perform_optimization

    - perform_perfect_forecast_optim

    - perform_dayahead_forecast_optim

    - perform_naive_mpc_optim

    """

    def __init__(
        self,
        retrieve_hass_conf: dict,
        optim_conf: dict,
        plant_conf: dict,
        var_load_cost: str,
        var_prod_price: str,
        costfun: str,
        emhass_conf: dict,
        logger: logging.Logger,
        opt_time_delta: int | None = 24,
        num_timesteps: int | None = None,
    ) -> None:
        r"""
        Define constructor for Optimization class.

        :param retrieve_hass_conf: Configuration parameters used to retrieve data \
            from hass
        :type retrieve_hass_conf: dict
        :param optim_conf: Configuration parameters used for the optimization task
        :type optim_conf: dict
        :param plant_conf: Configuration parameters used to model the electrical \
            system: PV production, battery, etc.
        :type plant_conf: dict
        :param var_load_cost: The column name for the unit load cost.
        :type var_load_cost: str
        :param var_prod_price: The column name for the unit power production price.
        :type var_prod_price: str
        :param costfun: The type of cost function to use for optimization problem
        :type costfun: str
        :param emhass_conf: Dictionary containing the needed emhass paths
        :type emhass_conf: dict
        :param logger: The passed logger object
        :type logger: logging object
        :param opt_time_delta: The number of hours to optimize. If days_list has \
            more than one day then the optimization will be peformed by chunks of \
            opt_time_delta periods, defaults to 24
        :type opt_time_delta: float, optional

        """
        self.retrieve_hass_conf = retrieve_hass_conf
        # Canonicalise the structural multi-component capacity-charge params
        # (#540 Part B) IN PLACE: capacity_cost_per_kw == 3.0 and == [3.0]
        # (a config-UI singleton list), and == [] (disabled), all collapse to the
        # legacy scalar K=1 form before _capacity_multi is derived below. Done in
        # place (not on a copy) so this instance keeps sharing the caller's
        # optim_conf dict - command_line and the test harness both mutate it
        # after construction and expect the instance to see it. Idempotent, and a
        # structural no-op for an already-canonical config. treat_runtimeparams /
        # _compute_cache_key run the same helper upstream.
        self.optim_conf = utils.canonicalize_capacity_charge_config(optim_conf, logger)
        self.plant_conf = plant_conf
        # Number of batteries (#610). Read defensively: plant_conf may come
        # from a hand-built dict (tests, or a config predating this feature)
        # that never sets the key, in which case a single battery is the only
        # sensible default. Structural: a change to this count alters the
        # number of decision variables/constraints, so (like
        # number_of_deferrable_loads) it must invalidate any cached problem
        # rather than update a cp.Parameter in place.
        self.n_batt = int(self.plant_conf.get("number_of_batteries", 1))
        # Number of inverters (#1150). Above one, the model has one bus per inverter,
        # built from the resolved per-inverter specs and never from the plant-wide
        # inverter_is_hybrid key; compute_curtailment is only read per inverter (a
        # scalar broadcasts, as in utils). Like n_batt it is structural.
        self.n_inv = utils.validate_num_inverters(self.plant_conf)
        self.pv_inverters: list[int] = []
        self.inverter_specs: list[dict] = []
        self.freq = self.retrieve_hass_conf["optimization_time_step"]
        self.time_zone = self.retrieve_hass_conf["time_zone"]
        # total_seconds: .seconds is 0 for a step of a whole day (1440 minutes)
        self.time_step = self.freq.total_seconds() / 3600  # in hours
        self.var_pv = self.retrieve_hass_conf["sensor_power_photovoltaics"]
        self.var_load = self.retrieve_hass_conf["sensor_power_load_no_var_loads"]
        self.var_load_new = self.var_load + "_positive"
        self.costfun = costfun
        self.emhass_conf = emhass_conf
        self.logger = logger
        self.var_load_cost = var_load_cost
        self.var_prod_price = var_prod_price
        self._solve_lock = threading.RLock()
        self.optim_status = None

        # Prioritize config value over default arg
        if "delta_forecast_daily" in self.optim_conf:
            # If configured in days (int/float), convert to timedelta
            val = self.optim_conf["delta_forecast_daily"]
            if isinstance(val, int) or isinstance(val, float):
                self.time_delta = pd.to_timedelta(val, "days")
            else:
                # Assume it is already a timedelta or compatible
                self.time_delta = pd.to_timedelta(val)
        else:
            # Fallback to the argument (default 24h)
            self.time_delta = pd.to_timedelta(opt_time_delta, "hours")

        # Configuration for Solver: the threads the solver is given, within the bound (0 is
        # the solver's own default)
        self.num_threads = utils.bounded_solver_option(
            "num_threads", optim_conf.get("num_threads", 0), 0, logger
        )

        # Force HiGHS solver or use configured one, defaulting to Highs if not specified
        if "lp_solver" in optim_conf.keys():
            self.lp_solver = optim_conf["lp_solver"]
        else:
            self.lp_solver = "Highs"  # Default to Highs for speed

        # Mask sensitive data before logging
        conf_to_log = retrieve_hass_conf.copy()
        keys_to_mask = utils.get_keys_to_mask()
        for key in keys_to_mask:
            if key in conf_to_log:
                conf_to_log[key] = "***"
        self.logger.debug(f"Initialized Optimization with retrieve_hass_conf: {conf_to_log}")
        self.logger.debug(f"Optimization configuration: {optim_conf}")
        self.logger.debug(f"Plant configuration: {plant_conf}")
        self.logger.debug(f"Number of threads: {self.num_threads}")

        # CVXPY Initialization
        # Calculate the fixed number of time steps (N)
        # num_timesteps may be passed explicitly to account for DST-adjusted horizons.
        if num_timesteps is not None:
            self.num_timesteps = num_timesteps
        else:
            self.num_timesteps = int(self.time_delta / self.freq)
        self.logger.debug(f"CVXPY: Initialization with {self.num_timesteps} time steps.")

        # Structural soft cost for changing a modulating electric
        # load's setpoint. Eligibility is captured before the relaxed rescue
        # can temporarily change load flags, and the weight is structural (it
        # is covered by the generic optim_conf cache hash).
        self._def_power_change_weights = self._normalize_def_power_change_weights()

        # Resolve the per-inverter topology (after the logger exists, before the
        # Parameters and variables that read it).
        if self.n_inv > 1:
            self.pv_inverters = utils.pv_carrying_inverters(self.plant_conf)
            self.inverter_specs = self._resolve_inverter_specs()
            self._warn_lossless_battery_inverters()
            self.param_spill_price = cp.Parameter(
                self.num_timesteps, nonneg=True, name="spill_price"
            )
            self._clip_logged: set[tuple[int, int]] = set()

        # Define Parameters (Data holders)
        # These will be updated in perform_optimization without rebuilding the problem
        self.param_pv_forecast = cp.Parameter(self.num_timesteps, name="pv_forecast")
        self.param_load_forecast = cp.Parameter(self.num_timesteps, name="load_forecast")
        self.param_load_cost = cp.Parameter(self.num_timesteps, name="load_cost")
        # Non-negative clip of the import tariff, used only by the battery-first
        # priority penalty (issue #1002). Pricing that penalty off the raw signed
        # tariff would turn it into an unbounded reward in a negative-price slot
        # (routine on day-ahead markets), making the penalty variable run to
        # infinity. A dedicated Parameter (rather than max() baked in at build
        # time) keeps the clip correct across warm-started re-solves.
        self.param_load_cost_pos = cp.Parameter(
            self.num_timesteps, nonneg=True, name="load_cost_pos"
        )
        # Non-negative PV surplus, max(0, PV - load), used as the export ceiling for
        # set_nodischarge_to_grid on AC-coupled systems. Bounding export by raw PV
        # (pre-fix behaviour) lets the battery reach the grid indirectly: it covers
        # the whole load so PV is freed for export (regression of #795, reintroduced
        # by #981). Bounding by the surplus blocks battery-to-grid while still
        # allowing battery-to-load. Dedicated Parameter (not max() baked in at build
        # time) to stay correct across warm-started re-solves.
        self.param_export_ceiling = cp.Parameter(
            self.num_timesteps, nonneg=True, name="export_ceiling"
        )
        # Grid import no schedule can avoid, per step, for the battery-first penalty
        # (#1253): the load above the most PV and battery discharge can deliver. Set
        # per solve by _battery_first_import_floor; zero leaves the penalty as before.
        self.param_battery_first_import_floor = cp.Parameter(
            self.num_timesteps, nonneg=True, name="battery_first_import_floor"
        )
        self.param_battery_first_import_floor.value = np.zeros(self.num_timesteps)
        # AC output cap the one-inverter hybrid problem is built with; set by
        # _add_hybrid_inverter_constraints and read by the import floor.
        self._hybrid_ac_output_cap = None
        # Currency per Wh charged for missing the terminal SoC target. Set per solve
        # from the horizon's highest import tariff so the target stays dominant at any
        # price scale; a Parameter (not a baked-in constant) keeps that correct across
        # warm-started re-solves. See SOC_FINAL_DEVIATION_PENALTY_FACTOR.
        self.param_soc_final_penalty = cp.Parameter(nonneg=True, name="soc_final_penalty")
        self.param_soc_final_reward = cp.Parameter(nonneg=False, name="soc_final_reward")
        self.param_active_loss_price = cp.Parameter(
            self.num_timesteps, nonneg=True, name="active_loss_price"
        )
        self.param_prod_price = cp.Parameter(self.num_timesteps, name="prod_price")
        # One PV Parameter per inverter that carries PV (empty at one inverter). The
        # horizon-shaped ones are re-created on resize by the same helper.
        self._init_pv_inverter_params()

        # Per-deferrable-load cost override parameters. When the user supplies a
        # `cost_forecast_per_deferrable_load[k]` array, that load is priced at its
        # own per-timestep rate (e.g., gas price for a gas-boiler load) instead of
        # the shared electricity tariff. The objective adds an adjustment term
        # `(per_load_cost - load_cost) * p_deferrable[k]` per load. Default values
        # equal `load_cost` for every timestep, making the adjustment a no-op
        # unless the user explicitly overrides.
        num_def_loads = self.optim_conf.get("number_of_deferrable_loads", 0)
        self.param_cost_per_load = [
            cp.Parameter(self.num_timesteps, name=f"cost_per_load_{k}")
            for k in range(num_def_loads)
        ]

        # Per-battery Scalar Parameters (#610). A list of length self.n_batt,
        # one cp.Parameter per battery, indexed k in range(self.n_batt) - this
        # is the uniform indexing scheme the whole battery model below follows.
        # At n_batt == 1 this is a 1-element list, so the N=1 solve is
        # mathematically identical to before (single scalar per Parameter);
        # only the Python container shape differs internally.
        self.param_soc_init = [
            cp.Parameter(nonneg=True, name=f"soc_init_{k}") for k in range(self.n_batt)
        ]
        self.param_soc_final = [
            cp.Parameter(nonneg=True, name=f"soc_final_{k}") for k in range(self.n_batt)
        ]

        # Battery power limits — parameterised so SoC-derated values arriving
        # via runtimeparams update without invalidating the OptimizationCache.
        # One Parameter per battery (update_battery_power_limits loops over k).
        self.param_battery_charge_power_max = [
            cp.Parameter(nonneg=True, name=f"battery_charge_power_max_{k}")
            for k in range(self.n_batt)
        ]
        self.param_battery_discharge_power_max = [
            cp.Parameter(nonneg=True, name=f"battery_discharge_power_max_{k}")
            for k in range(self.n_batt)
        ]
        # Read only the two power-limit keys here (not the full
        # _battery_conf_as_lists(), which also reads weight_battery_charge/
        # discharge - those are irrelevant to Parameter seeding and, unlike
        # the power limits, are not guaranteed present on a hand-built
        # set_use_battery=False config).
        _charge_max_list = self._batt_list(self.plant_conf, "battery_charge_power_max", default=0)
        _discharge_max_list = self._batt_list(
            self.plant_conf, "battery_discharge_power_max", default=0
        )
        for k in range(self.n_batt):
            self.param_battery_charge_power_max[k].value = float(_charge_max_list[k])
            self.param_battery_discharge_power_max[k].value = float(_discharge_max_list[k])

        # SOC recovery parameters
        self._init_soc_recovery_params()

        # Optional intermediate SOC target parameters (issue #553)
        self._init_soc_target_params()

        # Optional soft per-step SoC floor parameters (issue #1348)
        self._init_soc_floor_params()

        # Per-battery availability windows and discharge energy budget
        # (EV / V2G battery that is not always connected)
        self._init_battery_availability_params()

        # Generic multi-component capacity/demand charges (issue #540 Part B).
        # A LIST ``capacity_cost_per_kw`` (len >= 2, after canonicalisation)
        # selects K independent capacity/demand components priced in ONE
        # optimisation (one solver call, one physical dispatch); a bare scalar
        # (the default) runs the released K=1 machinery below, whose mathematical
        # semantics are preserved. Structural: ``capacity_cost_per_kw`` is part
        # of optim_conf, so list-vs-scalar and K are already covered by
        # OptimizationCacheKey's generic optim_conf_structural_hash.
        self._capacity_multi = isinstance(self.optim_conf.get("capacity_cost_per_kw"), list | tuple)

        if not self._capacity_multi:
            # Peak grid import already incurred this billing period (issue #623,
            # Phase 2). K1-only: the K>N path uses param_current_period_peak_k[k]
            # (one scalar per component) and never references this Parameter.
            self._init_current_period_peak_param()

            # Per-timestep demand-window mask for the capacity charge (issue #623, Phase 3)
            self._init_capacity_window_param()

            # Tariff measurement-interval aggregation for the capacity charge (#540).
            # Structural (part of optim_conf, so it is automatically covered by
            # OptimizationCacheKey's generic optim_conf_structural_hash - see
            # command_line.py._compute_cache_key): read once here, not re-read per
            # call, and a change to it goes through a brand-new Optimization object.
            self.capacity_charge_interval_timesteps = self._get_capacity_charge_interval_timesteps()
            # Active only when the capacity charge is on AND N > 1 is requested;
            # gates whether the A @ p_grid_pos + c interval-matrix machinery
            # (below) is ever created, updated or read - see
            # _initialize_decision_variables for the N == 1 / off legacy path.
            self._capacity_interval_aggregation_active = (
                self._get_capacity_cost_per_kw() > 0 and self.capacity_charge_interval_timesteps > 1
            )
            if self._capacity_interval_aggregation_active:
                self._init_capacity_interval_params()
        else:
            # K independent components: one set of window / incumbent / interval
            # Parameters per component, none shared. See _init_capacity_multi_params.
            self._init_capacity_multi_params()

        # Initialize deferrable load parameters (window masks and energy constraints)
        self._init_deferrable_load_params()

        self._shortened_hours = None
        self._shortened_effective_start = None
        self._elapsed_import = 0.0

        # Initialize Variables & Bound Constraints
        self.vars, self.constraints = self._initialize_decision_variables()

        # Note: The self.prob object will be constructed in a subsequent step
        self.prob = None
        self._energy_tax_built = False
        # Per-step deferrable_load_groups budgets (#1366): one Parameter per group
        # whose runtime max_power is a list of 2 or more entries, keyed by group
        # index and refreshed on every run (_update_deferrable_group_params).
        self.param_group_max_power: dict[int, cp.Parameter] = {}
        # thermal_battery loads whose built problem prices a bound instead of
        # holding it hard (see _thermal_battery_bound_relief). A load enters the
        # set the first time free gains force its bound and stays in it, so a
        # load that never needs it keeps exactly the problem it had before.
        self._thermal_relief_loads: set[int] = set()

        # Stress configs built alongside self.prob, kept for the relaxed-retry
        # path: a solve failure on a cached problem rebuilds constraints and
        # objective, and must reuse the same stress configs (same CVXPY
        # variables) the cached problem was built with (issue #1048). Refreshed
        # unconditionally whenever the build block runs.
        self._batt_stress_conf = None
        self._inv_stress_conf = None
        # (key, repr(value)) pairs already warned about by _get_stress_segments.
        self._stress_segments_warned: set[tuple[str, str]] = set()
        # On-state overhead of each deferrable load (#1254): the values this call
        # applies (_resolve_deferrable_overheads), the key the cached problem was
        # built with (overhead and minimum power per load), and the (load, reason
        # code) pairs already warned about.
        self._deferrable_overhead: list[float] = []
        self._deferrable_overhead_key: tuple = ()
        self._deferrable_overhead_built: tuple | None = None
        self._overhead_warned: set[tuple[int, str]] = set()

    def _init_pv_inverter_params(self) -> None:
        """(Re)create the per-inverter PV Parameters at the current horizon length (#1150).

        A list with one vector Parameter per inverter that carries PV and None for the
        others; empty at one inverter, where the single aggregate Parameter is used.
        """
        self.param_pv_inv = [
            cp.Parameter(self.num_timesteps, name=f"pv_forecast_{i}") if spec["has_pv"] else None
            for i, spec in enumerate(self.inverter_specs)
        ]

    def _resolve_inverter_specs(self) -> list[dict]:
        """Resolve what every inverter is and carries, once, above one inverter (#1150).

        The result is one dict per inverter and is the only place the per-inverter
        constraints read the inverter configuration from. Keys: ``batteries`` (the
        ACTIVE batteries on it; none while set_use_battery is off), ``has_pv``,
        ``shape`` (hybrid, pv_only, battery_only or inert), ``binary`` ("own" for a
        direction binary of its own, "battery" to reuse the direction binary of its
        single battery, None for no binary), ``cap_out`` / ``cap_in`` (W),
        ``eff_dc_ac`` / ``eff_ac_dc``, ``stress_cost``, ``curtail`` and the two curve
        entries (the AC-to-DC one is dropped on an inverter with no active battery).
        Reads ``self.pv_inverters``, which ``__init__`` sets just before calling this.
        """
        plant_conf = self.plant_conf
        n_inv = self.n_inv
        # Config values go through the same utils helpers the config path uses, so both
        # accept and refuse the same things. The cap lists come first: they check their
        # length before building anything, so a wrong number_of_inverters fails here
        # before anything is allocated for it.
        caps = {
            key: utils._cap_param_update(plant_conf, key, n_inv)
            for key in ("inverter_ac_output_max", "inverter_ac_input_max")
        }

        def _inv_list(key, default):
            value = plant_conf.get(key, default)
            if isinstance(value, list | tuple):
                if len(value) != n_inv:
                    raise ValueError(
                        f"{key} has {len(value)} entr{'y' if len(value) == 1 else 'ies'} "
                        f"but number_of_inverters={n_inv}"
                    )
                return [
                    utils._coerce_inverter_element(v, default, key, i) for i, v in enumerate(value)
                ]
            return [utils._coerce_inverter_element(value, default, key)] * n_inv

        use_battery = bool(self.optim_conf.get("set_use_battery", False))
        battery_inverters = []
        if use_battery:
            battery_inverters = utils._inverter_index_values(
                plant_conf, "battery_inverter_index", n_inv
            )
        eff_dc_ac = _inv_list("inverter_efficiency_dc_ac", 1.0)
        eff_ac_dc = _inv_list("inverter_efficiency_ac_dc", 1.0)
        stress_cost = _inv_list("inverter_stress_cost", 0)
        curtail_flags = _inv_list("compute_curtailment", False)
        specs = []
        for i in range(n_inv):
            batteries = [k for k, inv in enumerate(battery_inverters) if inv == i]
            has_pv = i in self.pv_inverters
            if has_pv:
                shape = "hybrid" if batteries else "pv_only"
            else:
                shape = "battery_only" if batteries else "inert"
            if shape == "hybrid" or (shape == "battery_only" and len(batteries) > 1):
                binary = "own"
            elif shape == "battery_only":
                binary = "battery"
            else:
                binary = None
            if shape == "inert":
                self.logger.warning(
                    f"Inverter {i} has no PV plant and no active battery (set_use_battery "
                    "may be off), so it is planned at 0 W."
                )
            specs.append(
                {
                    "batteries": batteries,
                    "has_pv": has_pv,
                    "shape": shape,
                    "binary": binary,
                    "cap_out": caps["inverter_ac_output_max"][i],
                    "cap_in": caps["inverter_ac_input_max"][i],
                    "eff_dc_ac": float(eff_dc_ac[i]),
                    "eff_ac_dc": float(eff_ac_dc[i]),
                    "stress_cost": float(stress_cost[i]),
                    "curtail": bool(curtail_flags[i]) and has_pv,
                    "curve_dc_ac": self._inverter_power_curve(
                        "inverter_power_curve_dc_ac", "dc_ac", index=i
                    ),
                    "curve_ac_dc": (
                        self._inverter_power_curve("inverter_power_curve_ac_dc", "ac_dc", index=i)
                        if batteries
                        else None
                    ),
                }
            )
        return specs

    @staticmethod
    def _is_lossless(scalar_eff, curve) -> bool:
        """True when a conversion direction loses nothing: scalar 1.0 or an all-1.0 curve."""
        if curve is None:
            return scalar_eff == 1.0
        return all(a == d for a, d in zip(*curve, strict=True))

    def _warn_lossless_battery_inverters(self) -> None:
        """Warn when two batteries could trade energy through lossless inverters (#1150).

        One inverter lossless DC to AC and a different one lossless AC to DC, both with an
        active battery: energy then moves between the two units for free, so the split
        between them is arbitrary. An inverter that cannot move AC in that direction (cap
        0) is no way for energy to travel and does not count. One warning per Optimization.
        """
        specs = self.inverter_specs
        with_battery = [i for i, spec in enumerate(specs) if spec["batteries"]]

        def lossless_with_cap(cap, eff, curve):
            return {
                i
                for i in with_battery
                if specs[i][cap] > 0 and self._is_lossless(specs[i][eff], specs[i][curve])
            }

        out_free = lossless_with_cap("cap_out", "eff_dc_ac", "curve_dc_ac")
        in_free = lossless_with_cap("cap_in", "eff_ac_dc", "curve_ac_dc")
        # A pair i != j exists unless both sets are the same single inverter.
        if out_free and in_free and not (len(out_free) == 1 and out_free == in_free):
            names = sorted(out_free | in_free)
            self.logger.warning(
                f"Inverters {names} have batteries and no conversion loss: energy can move "
                "between the two units for free, so how it is split between them is "
                "arbitrary. Use a realistic inverter efficiency or non-zero battery weights."
            )

    @staticmethod
    def _pv_only_clip_limit(spec: dict) -> float:
        """The most DC power a PV-only inverter can convert, in W (#1150).

        ``cap_out / eff_dc_ac`` for a scalar efficiency. With a DC-to-AC curve the largest
        DC power whose AC on the curve is at most min(cap_out, the last AC point).
        """
        curve = spec["curve_dc_ac"]
        if curve is None:
            eff = spec["eff_dc_ac"]
            return spec["cap_out"] / eff if eff > 0 else 0.0
        ac, dc = curve
        # The AC points start at the origin and rise strictly, so this is a plain
        # interpolation; a target at the far end gives the last DC point.
        return float(np.interp(min(spec["cap_out"], ac[-1]), ac, dc))

    def _clip_pv_only_inverters(self, pv_inv: list) -> list:
        """Clip the PV of each non-curtailing PV-only inverter to what it can convert (#1150).

        Such an inverter has no curtailment variable and no battery to absorb the rest, so
        PV above its limit could not be placed and the problem would be infeasible. The
        clipped series is what the model, the export ceiling and the results all use.
        The info line is logged once per inverter and limit; later calls (MPC runs every
        few minutes) log it at debug.
        """
        out = list(pv_inv)
        for i, spec in enumerate(self.inverter_specs):
            series = pv_inv[i]
            if series is None or spec["shape"] != "pv_only" or spec["curtail"]:
                continue
            limit = self._pv_only_clip_limit(spec)
            over = series > limit
            if over.any():
                key = (i, round(limit))
                log = self.logger.debug if key in self._clip_logged else self.logger.info
                self._clip_logged.add(key)
                log(
                    f"Inverter {i} cannot convert all of its PV forecast: clipped in "
                    f"{int(over.sum())} steps to {limit:.0f} W (peak {float(series.max()):.0f} W)"
                )
                out[i] = np.minimum(series, limit)
        return out

    def _spill_stress_rate(self) -> float:
        """Largest marginal stress cost of a spilling hybrid inverter, per kWh (#1150).

        Spilling lowers the power an inverter converts, so it can save stress cost. The
        stress cost is a piece-wise quadratic whose steepest segment has slope
        ``unit_cost * (2 - 1 / segments)`` per kWh (the step length cancels). The largest such
        rate over the spilling inverters is safe for every one of them, because spilling a
        watt removes at most one watt of converted power.
        """
        segments = max(int(self.plant_conf.get("inverter_stress_segments", 10)), 1)
        rate = 0.0
        for spec in self.inverter_specs:
            if spec["shape"] == "hybrid" and not spec["curtail"] and spec["stress_cost"] > 0:
                rate = max(rate, float(spec["stress_cost"]) * (2.0 - 1.0 / segments))
        return rate

    def _log_spill(self, spill: dict, index) -> None:
        """Log when and how much PV a non-curtailing hybrid inverter spilled (#1150)."""
        for i, values in spill.items():
            steps = np.flatnonzero(values > 1.0)
            if not len(steps):
                continue
            shown = ", ".join(f"{index[t]}: {values[t]:.0f} W" for t in steps[:SPILL_LOG_MAX_STEPS])
            more = len(steps) - SPILL_LOG_MAX_STEPS
            tail = f", and {more} more" if more > 0 else ""
            self.logger.info(
                f"Inverter {i} spilled PV in {len(steps)} steps that its battery and the "
                f"inverter could not or would not take: {shown}{tail}"
            )

    def _assemble_inverter_pv(self, p_pv, p_pv_plants, pv_plant_inverters):
        """Build the PV series of each inverter and the aggregate they add up to (#1150).

        Returns ``(pv_inv, p_pv)``: ``pv_inv`` has one float array per inverter that
        carries PV (None for the others) and ``p_pv`` is their sum. One PV inverter
        takes the whole forecast. With two or more, the per-plant split is needed:
        ``p_pv_plants`` columns summed per inverter by ``pv_plant_inverters``.
        """
        pv_inverters = self.pv_inverters
        pv_inv: list = [None] * self.n_inv
        aggregate = np.asarray(p_pv, dtype=float)
        if not pv_inverters:
            if np.any(aggregate > 0):
                raise utils.InverterConfigError(
                    f"number_of_inverters={self.n_inv}: the PV forecast has nowhere to go, "
                    "because no inverter has a PV plant in pv_plant_inverter_index."
                )
        elif len(pv_inverters) == 1:
            pv_inv[pv_inverters[0]] = aggregate
        elif p_pv_plants is None and not np.any(aggregate != 0):
            # PV is off (or the forecast is all zeros): nothing to split.
            for i in pv_inverters:
                pv_inv[i] = np.zeros(len(aggregate))
        else:
            refresh = (
                "To fix it: Solcast, run the weather-forecast-cache action; solar.forecast, "
                "delete weather_forecast_data.pkl in the data folder; csv/list, pass one "
                "series per PV inverter."
            )
            if p_pv_plants is None:
                raise utils.InverterConfigError(
                    f"number_of_inverters={self.n_inv} with PV on inverters {pv_inverters} "
                    f"needs one PV series per plant (per PV inverter for csv and list), and this "
                    f"forecast has none. {refresh}"
                )
            mapping = pv_plant_inverters
            if (
                mapping is None
                or not all(
                    isinstance(i, int | np.integer) and not isinstance(i, bool) for i in mapping
                )
                or len(mapping) != p_pv_plants.shape[1]
                or set(mapping) != set(pv_inverters)
                or len(p_pv_plants) != len(aggregate)
            ):
                raise utils.InverterConfigError(
                    f"number_of_inverters={self.n_inv} with PV on inverters {pv_inverters}: the "
                    f"per-plant PV series ({p_pv_plants.shape[1]} columns, {len(p_pv_plants)} "
                    f"rows, inverter map {mapping if mapping is None else list(mapping)}) do "
                    f"not match the inverters or the {len(aggregate)}-step horizon. {refresh}"
                )
            for col, i in enumerate(mapping):
                column = p_pv_plants.iloc[:, col].to_numpy(dtype=float)
                pv_inv[i] = column if pv_inv[i] is None else pv_inv[i] + column
        for i in pv_inverters:
            if not np.all(np.isfinite(pv_inv[i])):
                raise utils.InverterConfigError(
                    f"The PV forecast for inverter {i} has non-finite values"
                )
        total = np.zeros(len(p_pv))
        for series in pv_inv:
            if series is not None:
                total = total + series
        return pv_inv, total

    def _init_soc_recovery_params(self) -> None:
        """Initialize CVXPY parameters used for out-of-band SOC recovery.

        One set per battery (#610): each battery can independently start out
        of its own [min, max] band and recover once. Lists of length
        self.n_batt, indexed k like every other per-battery Parameter.
        """
        self.param_soc_low_gap = [
            cp.Parameter(nonneg=True, name=f"soc_low_gap_{k}") for k in range(self.n_batt)
        ]
        self.param_soc_high_gap = [
            cp.Parameter(nonneg=True, name=f"soc_high_gap_{k}") for k in range(self.n_batt)
        ]
        self.param_soc_low_required = [
            cp.Parameter(nonneg=True, name=f"soc_low_required_{k}") for k in range(self.n_batt)
        ]
        self.param_soc_high_required = [
            cp.Parameter(nonneg=True, name=f"soc_high_required_{k}") for k in range(self.n_batt)
        ]
        for k in range(self.n_batt):
            self.param_soc_low_gap[k].value = 0.0
            self.param_soc_high_gap[k].value = 0.0
            self.param_soc_low_required[k].value = 0.0
            self.param_soc_high_required[k].value = 0.0

    def _init_soc_target_params(self) -> None:
        """Initialize CVXPY parameters for the optional intermediate SOC target (#553).

        ``param_soc_target_floor`` is a single per-horizon vector giving the
        minimum stored energy (Wh) required at each timestep: the target energy
        at the requested timestep and 0.0 everywhere else. Using one precomputed
        floor vector (rather than a mask * value product of two parameters) keeps
        the problem DPP / warm-start safe — the numeric multiply happens at
        set-time, so no recanonicalisation is forced on each solve. The default
        (all zeros) makes the constraint a no-op, so behaviour is unchanged
        unless a target is explicitly requested. It is a vector param so it must
        be (re)created whenever the horizon length changes. Called from __init__
        and when resizing the optimization problem.

        One vector per battery (#610), list of length self.n_batt. A bare
        soc_target is applied to every battery against ITS OWN capacity; a
        per-battery list sets (or skips, with None) each battery's floor.
        """
        self.param_soc_target_floor = [
            cp.Parameter(self.num_timesteps, nonneg=True, name=f"soc_target_floor_{k}")
            for k in range(self.n_batt)
        ]
        for k in range(self.n_batt):
            self.param_soc_target_floor[k].value = np.zeros(self.num_timesteps)

    def _init_soc_floor_params(self) -> None:
        """Initialize CVXPY parameters for the optional soft per-step SoC floor (#1348).

        ``param_soc_floor`` holds one vector per battery with the stored energy (Wh)
        the battery should keep through each step, 0.0 where there is no floor.
        ``param_soc_floor_penalty`` is the price (currency per Wh and step) of each Wh
        the plan stays under it, see SOC_FLOOR_SHORTFALL_PENALTY_FACTOR. Both are
        Parameters, so a new floor or price on a cached problem is a value update.

        The floor only enters the problem for a battery that has one in the current
        run: a non-negative shortfall Variable, one constraint and one objective term
        are built for it, and ``_soc_floor_built`` records which batteries the cached
        problem was built with, so the next run rebuilds the problem when that
        changes. Without any floor the problem is the one built without this feature.
        Vector Parameters, so this is (re)called from __init__ and on a resize.
        """
        self.param_soc_floor = [
            cp.Parameter(self.num_timesteps, nonneg=True, name=f"soc_floor_{k}")
            for k in range(self.n_batt)
        ]
        for k in range(self.n_batt):
            self.param_soc_floor[k].value = np.zeros(self.num_timesteps)
        self.param_soc_floor_penalty = cp.Parameter(nonneg=True, name="soc_floor_penalty")
        self.param_soc_floor_penalty.value = 0.0
        self._soc_floor_built = (False,) * self.n_batt

    def _init_battery_availability_params(self) -> None:
        """Initialize CVXPY parameters for per-battery availability windows.

        A battery that is not always connected (an EV on a bidirectional
        charger, V2G/V2H) is modelled as battery k with a per-timestep power
        ceiling. ``param_batt_charge_ceiling[k]`` and
        ``param_batt_discharge_ceiling[k]`` are horizon vectors in W, with the
        same terminal convention as battery_charge/discharge_power_max: the
        power ``P_batt`` carries (AC side for an AC-coupled battery, DC bus for
        a hybrid). Battery efficiency does not reduce it.
        ``param_batt_discharge_energy_max[k]`` caps the energy battery k may
        deliver over the horizon (Wh, battery side), e.g. a V2G warranty or
        cycle budget.

        The ``availability * power_max`` product is formed numerically at
        set-time (as for ``param_soc_target_floor``), so the problem stays DPP /
        warm-start safe. The defaults are the plain power limits and a budget
        the battery cannot reach, which makes all three constraints redundant:
        behaviour is unchanged unless a runtime value is passed. They are
        vector params, so they are re-created on every horizon resize.
        """
        charge_list = self._batt_list(self.plant_conf, "battery_charge_power_max", default=0)
        discharge_list = self._batt_list(self.plant_conf, "battery_discharge_power_max", default=0)
        eff_dis_list = self._batt_list(self.plant_conf, "battery_discharge_efficiency", default=1.0)
        self.param_batt_charge_ceiling = [
            cp.Parameter(self.num_timesteps, nonneg=True, name=f"batt_charge_ceiling_{k}")
            for k in range(self.n_batt)
        ]
        self.param_batt_discharge_ceiling = [
            cp.Parameter(self.num_timesteps, nonneg=True, name=f"batt_discharge_ceiling_{k}")
            for k in range(self.n_batt)
        ]
        self.param_batt_discharge_energy_max = [
            cp.Parameter(nonneg=True, name=f"batt_discharge_energy_max_{k}")
            for k in range(self.n_batt)
        ]
        for k in range(self.n_batt):
            chg = float(charge_list[k] or 0)
            dis = float(discharge_list[k] or 0)
            self.param_batt_charge_ceiling[k].value = np.full(self.num_timesteps, chg)
            self.param_batt_discharge_ceiling[k].value = np.full(self.num_timesteps, dis)
            # Stored energy a full-power discharge takes: the budget is battery side.
            self.param_batt_discharge_energy_max[k].value = (
                dis * self.time_step * self.num_timesteps / float(eff_dis_list[k] or 1.0) + 1.0
            )

    def _normalize_battery_availability(self, value, n: int) -> list:
        """Normalise the ``battery_availability`` runtime input.

        Returns a list of ``self.n_batt`` numpy arrays of length ``n`` with
        values in ``[0, 1]`` (1 = connected at full power, 0 = not connected, a
        fraction scales both power limits for that step). See
        ``_normalize_availability`` for the accepted shapes and the validation.
        """
        return self._normalize_availability(
            value, n, self.n_batt, "battery_availability", "number_of_batteries"
        )

    def _soc_floor_request(self, value, n: int, batt_conf: dict) -> list:
        """Parse the ``soc_floor`` runtime input (#1348) into per-battery fractions.

        ``value`` holds one entry per battery: ``None`` or a list with one SoC
        fraction per timestep. With one battery a flat list is that battery's
        series. A list shorter than the horizon means no floor after it; a longer
        one is cut to the horizon. ``None``/NaN or a value at or below the
        battery's minimum SoC means no floor at that step (NaN in the result), and
        a value above its maximum SoC is lowered to it.

        Returns a list of ``self.n_batt`` entries, each ``None`` (no floor at any
        step) or a numpy array of length ``n``. Raises ValueError for a bare
        number, a number in place of a battery's list, a nested or boolean entry,
        a wrong number of entries, or a value that is not a fraction in [0, 1].
        """
        if not _is_sequence(value):
            raise ValueError(
                "soc_floor must be a list of SoC fractions per timestep (one list per "
                f"battery), got {value!r}. For the same floor over the whole horizon use "
                "battery_minimum_state_of_charge."
            )
        # Only the first steps decide flat vs per-battery, so a long flat list is
        # not scanned past the horizon. A 0-d ndarray counts as nested here on
        # purpose, so it reaches the per-battery length error below.
        if self.n_batt == 1 and not any(
            isinstance(v, list | tuple | np.ndarray) for v in value[: n + 1]
        ):
            entries = [value]
        elif len(value) != self.n_batt:
            raise ValueError(
                f"soc_floor must have {self.n_batt} entries (number_of_batteries), got {len(value)}"
            )
        else:
            entries = list(value)
        requests = []
        for k, entry in enumerate(entries):
            if entry is None:
                requests.append(None)
                continue
            if not _is_sequence(entry):
                raise ValueError(
                    f"soc_floor[{k}] must be null or a list with one SoC fraction per "
                    f"timestep, got {entry!r}"
                )
            head = list(entry[:n])
            if any(isinstance(v, bool | np.bool_) for v in head):
                raise ValueError(
                    f"soc_floor[{k}] must be a list of numbers in [0, 1], got a boolean"
                )
            try:
                arr = np.asarray(head, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"soc_floor[{k}] must be a list of numbers in [0, 1], got {entry!r}"
                ) from exc
            if arr.ndim != 1:
                raise ValueError(
                    f"soc_floor[{k}] must be a flat list with one SoC fraction per "
                    "timestep, got a nested list"
                )
            set_values = arr[~np.isnan(arr)]
            if np.any(set_values < 0.0) or np.any(set_values > 1.0):
                raise ValueError(
                    f"soc_floor[{k}] must be a fraction in [0, 1] (NOT percent), got "
                    f"values in [{set_values.min()}, {set_values.max()}]"
                )
            if arr.size < n:
                self.logger.debug(
                    f"soc_floor[{k}] has {arr.size} values for a {n}-step horizon; "
                    "no floor after them."
                )
                arr = np.concatenate([arr, np.full(n - arr.size, np.nan)])
            arr = np.where(arr > batt_conf["soc_min"][k], arr, np.nan)
            if np.all(np.isnan(arr)):
                requests.append(None)
                continue
            requests.append(np.minimum(arr, batt_conf["soc_max"][k]))
        return requests

    def _soc_floor_energy(
        self, value, n: int, batt_conf: dict, soc_init_list: list, avail_list: list
    ) -> list:
        """Turn the ``soc_floor`` runtime input (#1348) into the per-battery floors
        (Wh) the soft floor is built with. See ``_soc_floor_request`` for the shapes.

        A value at step t holds through step t: it bounds the stored energy at the
        end of step t and also at its start (the end of the step before). Per
        battery, after parsing, the steps with a value are walked in order:

        1. The first one sets the shortfall the run starts with: how far its value
           is above what the battery can hold or reach by the START of that step,
           charging at full power only in the steps before it that have no floor.
           At step 0 that is ``soc_init`` itself, so a run that starts under its
           reserve is held where it is instead of being charged back up.
        2. That shortfall is carried, not made up: each later floor is its value
           less the shortfall, so a rise in the floor is built by its own increase
           and a lower value never lowers the floor under where the battery is held.
           A step with no floor gives the plan a free step to charge, so after it
           the held level grows by that step's reach.
        3. No floor is above what full-power charging from ``soc_init`` can reach by
           the start of its step: per step the stored energy can grow by at most
           ``eff_chg * min(charge_power_max, charge_ceiling) * time_step`` (the
           rated and availability charge bounds in the model). Where this
           lowers a floor, the rest is added to the carried shortfall, so a reserve
           out of reach is built as far as the time before it allows and then held,
           not climbed at full power. A warning names the first such step.
        4. A step where ``battery_availability`` is 0 gets no floor (the SoC is
           frozen there): its value is ignored, as if it were null, so it does not
           steer the walk above. Neither does a value left at or below the minimum
           SoC get a floor: the soc_min recovery already keeps the SoC from going
           under ``soc_init`` there.
        5. Each floor is then also set on the step before it (walking back over
           steps where ``battery_availability`` is 0, where the SoC cannot move),
           keeping the larger value there. So the level a step asks for has to be
           in place when that step starts. In MPC only step 0 of a plan is
           applied, and the next run holds at ``soc_init`` (rule 1); a plan that
           left the charge for the first step of a window would never deliver it.
           Rule 3 already keeps this reachable: the floor at step t is at most
           what can be reached by the end of step t - 1.

        Returns a list of ``self.n_batt`` entries, each ``None`` (no floor for that
        battery) or a numpy array of length ``n`` in Wh, 0.0 where there is no floor.
        """
        requests = self._soc_floor_request(value, n, batt_conf)
        floors = []
        for k, req in enumerate(requests):
            if req is None:
                floors.append(None)
                continue
            cap_k = batt_conf["cap"][k]
            init_wh = float(soc_init_list[k]) * cap_k
            min_wh = batt_conf["soc_min"][k] * cap_k
            tol = 1e-6 * cap_k
            wanted = req * cap_k
            # Rule 4: a value at a step where the battery is unavailable is ignored.
            frozen = ~(avail_list[k] > 0)
            has_req = ~np.isnan(wanted) & ~frozen
            # The limits are at the terminal; the battery stores eff_chg of it.
            gain = (
                batt_conf["eff_chg"][k]
                * np.minimum(
                    batt_conf["charge_power_max"][k],
                    self.param_batt_charge_ceiling[k].value,
                )
                * self.time_step
            )
            # Stored energy reachable by the start of each step, charging in every
            # step before it (reach) or only in the steps before it with no floor
            # (free).
            reach = init_wh + np.concatenate(([0.0], np.cumsum(gain)[:-1]))
            free = init_wh + np.concatenate(([0.0], np.cumsum(np.where(has_req, 0.0, gain))[:-1]))
            floor = np.zeros(n)
            shortfall = None
            lowered = None
            prev = None
            for t in np.flatnonzero(has_req):
                w = wanted[t]
                if shortfall is None:
                    shortfall = max(w - free[t], 0.0)
                    if t > 0 and shortfall > tol:
                        lowered = (t, w, free[t])
                else:
                    # Rule 2: the steps with no floor since the last floor are
                    # free to charge in, so they make up that much of the
                    # shortfall, on top of the level any rise has built.
                    shortfall = max(shortfall - (free[t] - free[prev]), 0.0)
                prev = t
                held = min(w, max(free[t], w - shortfall))
                f = min(held, reach[t])
                if held - f > tol and lowered is None:
                    lowered = (t, w, f)
                shortfall = max(shortfall, w - f)
                floor[t] = f
            if has_req[0] and wanted[0] > init_wh + tol and init_wh > min_wh:
                self.logger.info(
                    f"Battery {k}: soc_init={soc_init_list[k]} is under the soc_floor "
                    f"({req[0]:.3f}) at timestep 0; the floor is held at soc_init, apart "
                    "from any rise in the floor, which is built, so the battery stops "
                    "discharging instead of charging back up."
                )
            if lowered is not None:
                t, w, f = lowered
                self.logger.warning(
                    f"Battery {k}: soc_floor={w / cap_k:.3f} at timestep {t} cannot "
                    f"be reached from soc_init={soc_init_list[k]} by the start of that "
                    f"step; the floor is lowered to the reachable SoC (~{f / cap_k:.3f} "
                    "there) and held at that shortfall, given battery_charge_power_max, "
                    "battery_charge_efficiency and battery_availability."
                )
            has_floor = has_req & (floor > min_wh)
            if not np.any(has_floor):
                floors.append(None)
                continue
            built = np.where(has_floor, floor, 0.0)
            # Rule 5: the level of step t is also needed by the end of the step
            # before it (the last step before t where the SoC can move).
            out = built.copy()
            for t in np.flatnonzero(has_floor):
                s = t - 1
                while s >= 0 and frozen[s]:
                    s -= 1
                if s >= 0:
                    out[s] = max(out[s], built[t])
            floors.append(out)
        return floors

    def _warn_soc_floor_missed(self) -> None:
        """Log a warning for each battery whose plan stays under its soc_floor (#1348).

        The floor is soft, so a plan that cannot hold it is still Optimal; this is
        where the miss shows. Only a miss above 0.1 % of the capacity counts, so
        solver noise does not warn.
        """
        shortfall = self.vars.get("soc_floor_shortfall")
        if shortfall is None:
            return
        caps = self._battery_conf_as_lists()["cap"]
        for k, var in enumerate(shortfall):
            if var is None or var.value is None:
                continue
            miss = np.asarray(var.value, dtype=float).ravel()
            steps = np.flatnonzero(miss > 1e-3 * caps[k])
            if steps.size == 0:
                continue
            self.logger.warning(
                f"Battery {k}: the plan stays under the soc_floor at {steps.size} "
                f"timestep(s) from timestep {int(steps[0])}, by up to "
                f"{float(miss.max()) / caps[k]:.3f} of the capacity; the battery cannot "
                "hold or reach the floor there (for example a load above PV plus "
                "maximum_power_from_grid, or a charge limit the reach estimate does not "
                "count), or, under set_battery_first_priority, the floor is so close to "
                "the minimum SOC that the plan drops to it instead."
            )

    def _normalize_availability(self, value, n: int, count: int, name: str, count_name: str):
        """Normalise a per-unit availability runtime input (``battery_availability``,
        ``def_availability``).

        Returns a list of ``count`` numpy arrays of length ``n`` with values in
        ``[0, 1]``. A value outside ``[0, 1]`` (for instance a percentage) or a
        non-numeric value raises ValueError; NaN reads as 1.

        Accepted shapes: ``None`` (always available), a scalar (broadcast to
        every unit and step), or a list with one entry per unit where each
        entry is ``None``, a scalar or a per-timestep list. With ``count == 1``
        a flat list of numbers is read as the time series of unit 0. A time
        series shorter than the horizon is padded with its last value, a
        longer one is truncated.
        """

        def _series(entry, k):
            if entry is None:
                return np.ones(n)
            try:
                if isinstance(entry, list | tuple | np.ndarray):
                    arr = np.asarray(entry, dtype=float).ravel()
                else:
                    arr = np.full(n, float(entry))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{name}[{k}] must be a number or a list of numbers in [0, 1], got {entry!r}"
                ) from exc
            if arr.size == 0:
                return np.ones(n)
            arr = np.nan_to_num(arr, nan=1.0)
            if np.any(arr < 0.0) or np.any(arr > 1.0):
                raise ValueError(
                    f"{name}[{k}] must be a fraction in [0, 1] (NOT "
                    f"percent), got values in [{arr.min()}, {arr.max()}]"
                )
            if arr.size != n:
                self.logger.warning(
                    f"{name}[{k}] has {arr.size} values for a "
                    f"{n}-step horizon; padding/truncating to the horizon."
                )
                if arr.size < n:
                    arr = np.concatenate([arr, np.full(n - arr.size, arr[-1])])
                else:
                    arr = arr[:n]
            return arr

        if value is None:
            return [np.ones(n) for _ in range(count)]
        if not isinstance(value, list | tuple | np.ndarray):
            return [_series(value, k) for k in range(count)]
        value = list(value)
        nested = any(isinstance(v, list | tuple | np.ndarray) or v is None for v in value)
        if count == 1 and not nested and len(value) != 1:
            return [_series(value, 0)]
        if len(value) != count:
            raise ValueError(f"{name} must have {count} entries ({count_name}), got {len(value)}")
        return [_series(value[k], k) for k in range(count)]

    def _sequence_placements(self, k: int, n: int) -> np.ndarray:
        """Power profile of every placement the sequence load k can take.

        Row ``s`` is the (remaining) power sequence started at step ``s``. A load
        that is already running keeps its single placement at t=0, and a
        sequence longer than the horizon is truncated to one placement. Shared
        by the constraint builder and the ``def_availability`` check, so both
        see the same placements.
        """
        power_sequence = self.optim_conf["nominal_power_of_deferrable_loads"][k]
        elapsed_steps = int(self.param_current_operating_timesteps[k].value)
        if elapsed_steps > 0:
            power_sequence = power_sequence[elapsed_steps:]
        sequence_length = len(power_sequence)
        if self.param_def_current_state[k].value:
            y_len = 1
        else:
            y_len = max(n - sequence_length + 1, 1)
        rows = np.zeros((y_len, n))
        for start_t in range(y_len):
            end_t = min(start_t + sequence_length, n)
            rows[start_t, start_t:end_t] = power_sequence[: (end_t - start_t)]
        return rows

    def _apply_def_availability(self, avail_list: list) -> None:
        """Apply the ``def_availability`` runtime input to the deferrable loads.

        ``avail_list[k]`` (see ``_normalize_availability``) multiplies the
        window mask of load k, so the existing constraint
        ``p_deferrable[k] <= nominal_power * window_mask[k]`` becomes a
        per-step power ceiling of ``availability * nominal_power`` and ``0``
        keeps the load off. This is a parameter change only: no new
        constraint or variable, so a cached problem picks up a new mask
        without a rebuild.

        A semi-continuous load runs at its ON level or not at all, and a
        sequence load runs its fixed power profile, so for both any value below
        1 blocks the step: their mask is set to 0 there instead of scaled. That
        keeps the step blocked when the ON level is lowered below nominal (a
        thermal cap) and in the relaxed retry, which treats every load as
        continuous. A sequence must still have one complete placement in the
        available steps, else a ValueError names the load (the alternative is
        an infeasible model).

        A load cannot run where the ceiling leaves no room for its ON state:
        ``0``, a blocked step as above, else a ceiling below the minimum power
        of this call (``_min_power_of_deferrable_loads``). A forced
        run of the load (single-constant pin, min-on remainder, current-power
        force-on) ends at the first such step, and a single-constant load loses
        its "already running" credit there, so the rest of its run counts as a
        new block. A ``def_current_power`` pin above the ceiling at t=0 is
        dropped. Without that release the mask and a force-on would make the
        model infeasible.
        """
        nominal_powers = self.optim_conf["nominal_power_of_deferrable_loads"]
        # The minimum powers this call builds its constraints with (a direct
        # perform_optimization caller can override the configured ones).
        min_powers = getattr(self, "_min_power_of_deferrable_loads", None)
        if min_powers is None:
            min_powers = self.optim_conf.get("minimum_power_of_deferrable_loads") or []
        semi_cont = self.optim_conf["treat_deferrable_load_as_semi_cont"]
        max_cost = self.optim_conf.get("deferrable_load_max_cost") or []
        for k in range(min(len(avail_list), len(self.param_window_masks))):
            avail = avail_list[k]
            if np.all(avail >= 1.0):
                continue
            nominal = nominal_powers[k]
            is_sequence = isinstance(nominal, list)
            nominal = float(max(nominal)) if is_sequence else float(nominal)
            window = np.asarray(self.param_window_masks[k].value, dtype=float).copy()

            if is_sequence or (k < len(semi_cont) and semi_cont[k]):
                cannot_run = avail < 1.0
                self.param_window_masks[k].value = np.where(cannot_run, 0.0, window)
            else:
                min_power = float(min_powers[k]) if k < len(min_powers) else 0.0
                cannot_run = (avail <= 0.0) | (avail * nominal < min_power - 1e-9)
                self.param_window_masks[k].value = window * avail

            if is_sequence:
                # Every placement is a fixed profile; the model has to pick one
                # (unless a max cost lets it skip a load that is not running).
                may_skip = (
                    k < len(max_cost)
                    and max_cost[k] > 0
                    and not self.param_def_current_state[k].value
                )
                if not may_skip:
                    rows = self._sequence_placements(k, len(avail))

                    def _fits(mask, rows=rows, m=nominal):
                        return bool(np.any(np.all(rows <= m * mask + 1e-6, axis=1)))

                    if _fits(window) and not _fits(self.param_window_masks[k].value):
                        raise ValueError(
                            f"def_availability[{k}] leaves no complete placement for the "
                            f"power sequence of deferrable load {k}: a value below 1 blocks "
                            "a step of a sequence load, and a sequence that is already "
                            "running cannot be interrupted."
                        )
            if k < len(self.param_running_lb):
                self._release_force_on_at(k, cannot_run)
            if (
                k < len(self.param_def_current_power_active)
                and self.param_def_current_power_active[k].value > 0
                and self.param_def_current_power[k].value > avail[0] * nominal + 1e-9
            ):
                self.param_def_current_power_active[k].value = 0.0
                self.logger.warning(
                    "Deferrable load %d: def_current_power %.0f W is above its "
                    "def_availability ceiling at t=0 (%.0f W); the power pin is dropped.",
                    k,
                    self.param_def_current_power[k].value,
                    avail[0] * nominal,
                )
            self.logger.debug(
                "Deferrable load %d: def_availability blocks %d and limits %d of %d timesteps",
                k,
                int(np.sum(avail <= 0.0)),
                int(np.sum((avail > 0.0) & (avail < 1.0))),
                len(avail),
            )

    def _release_force_on_at(self, k: int, cannot_run: np.ndarray) -> None:
        """End a forced run at the first step the load cannot run.

        A forced run (single-constant pin, min-on remainder, current-power
        force-on) pins ``p_def_bin2[k] >= 1``. Where the load cannot run at all -
        ``def_availability`` blocks the step, or ``max_thermal_power`` leaves a
        ceiling below its minimum power - that pin contradicts the power bounds
        and makes the MILP infeasible. The run ends at the first such step, and a
        single-constant load loses its "already running" credit there, so the
        rest of its run counts as a new block.

        A released step is also released from the "full step only" mask of a
        still-running minimum on-time (#1105), so the fractional remainder step
        is free to land where the run ends.
        """
        if k >= len(self.param_running_lb):
            return
        lb = np.asarray(self.param_running_lb[k].value, dtype=float).copy()
        blocked_forced = np.flatnonzero(cannot_run & (lb > 0))
        if not blocked_forced.size:
            return
        lb[blocked_forced[0] :] = 0.0
        self.param_running_lb[k].value = lb
        min_on_full_lb = getattr(self, "param_min_on_full_lb", [])
        if k < len(min_on_full_lb):
            min_on_full_lb[k].value = np.minimum(
                np.asarray(min_on_full_lb[k].value, dtype=float), lb
            )
        if k < len(self.param_already_running_sc):
            self.param_already_running_sc[k].value = 0.0

    def _capped_steps_below_min_power(self, k: int, n: int) -> np.ndarray:
        """Steps where ``max_thermal_power`` leaves no room for the load's
        minimum power: ``cap / COP < min_power`` makes the step impossible to run,
        because the thermal ceiling and the electrical floor contradict each
        other there. Empty for every load that is not capped."""
        cap_entry = getattr(self, "_thermal_cap_by_load", {}).get(k)
        if cap_entry is None:
            return np.zeros(n, dtype=bool)
        min_powers = getattr(self, "_min_power_of_deferrable_loads", None)
        if min_powers is None:
            min_powers = self.optim_conf.get("minimum_power_of_deferrable_loads") or []
        min_power = float(min_powers[k]) if k < len(min_powers) and min_powers[k] else 0.0
        if min_power <= 0:
            return np.zeros(n, dtype=bool)
        # The live parameter carries the COP a cache hit refreshed; the recorded
        # array is the build-time fallback.
        params = getattr(self, "param_thermal", {}).get(k)
        cops = None
        if params is not None and "heatpump_cops" in params:
            cops = np.asarray(params["heatpump_cops"].value, dtype=float)
        if cops is None or cops.size != n:
            cops = np.asarray(cap_entry[1], dtype=float)
            if cops.size == 1:
                cops = np.full(n, float(cops[0]))
        if cops.size != n:
            # A horizon the build did not see: no reliable per-step answer.
            return np.zeros(n, dtype=bool)
        return float(cap_entry[0]) / np.maximum(cops, 1e-9) < min_power

    def _init_current_period_peak_param(self) -> None:
        """Initialize the CVXPY parameter for the peak grid import already
        incurred this billing period (issue #623, Phase 2).

        ``param_current_period_peak`` is a single scalar in WATTS (matching
        p_grid_pos / peak_import) used to raise the floor of the ``peak_import``
        epigraph variable so the demand / capacity charge accounts for a peak
        already locked in for the period: once the floor binds, shaving below it
        has zero marginal value, so the solver does not waste battery or
        deferrable flexibility on a peak it cannot reduce.

        Like ``param_soc_target_floor`` it is a ``cp.Parameter`` so its value is
        set per call without forcing a problem rebuild (DPP / warm-start safe).
        Default 0.0 makes the added constraint ``peak_import >= 0`` redundant
        with the variable's own non-negativity and the existing
        ``peak_import >= p_grid_pos`` epigraph, so behaviour is identical to
        Phase 1 unless a value is explicitly passed. Being a scalar (not
        horizon-dependent) it does NOT need re-creation when the horizon
        resizes, so unlike ``_init_soc_target_params`` it is created in
        __init__ only.
        """
        self.param_current_period_peak = cp.Parameter(nonneg=True, name="current_period_peak")
        self.param_current_period_peak.value = 0.0

    def _init_capacity_window_param(self) -> None:
        """Initialize the CVXPY parameter masking the capacity-charge epigraph to a
        demand window (issue #623, Phase 3).

        ``param_capacity_window`` is a per-horizon vector of weights in [0, 1]
        applied to each grid-import timestep inside the ``peak_import`` epigraph:
        ``peak_import >= mask[t] * p_grid_pos[t]``. Tariffs that charge demand
        only inside a daily window (e.g. 16:00-20:00 business days) set 1 on
        in-window timesteps and 0 elsewhere, so off-window import can no longer
        inflate the priced peak. The mask is computed by the caller (Home
        Assistant owns the business-day / holiday / season calendar) - EMHASS
        stays tariff-agnostic.

        ``cp.multiply(Parameter, Variable)`` is DPP, so per-call value updates
        do not force recanonicalisation (warm-start safe). Default all-ones
        reproduces the unmasked ``peak_import >= p_grid_pos`` epigraph exactly,
        so behaviour is identical to Phase 2 unless a mask is explicitly passed.
        Like ``param_soc_target_floor`` it is horizon-shaped, so it must be
        re-created whenever the horizon length changes. Called from __init__
        and from the resize block in ``perform_optimization``.

        With N=1 (``capacity_charge_interval_timesteps``) the parameter is used
        directly in the #1066 epigraph above; with N>1 (issue #540) its numeric
        value at each completed tariff interval's endpoint is instead folded
        into the interval-aggregation matrix built by
        ``_build_capacity_interval_arrays``.
        """
        self.param_capacity_window = cp.Parameter(
            self.num_timesteps, nonneg=True, name="capacity_window_mask"
        )
        self.param_capacity_window.value = np.ones(self.num_timesteps)

    def _init_capacity_interval_params(self) -> None:
        """Initialize fixed-shape DPP parameters for N>1 capacity aggregation.

        For completed tariff intervals, Q = A @ p_grid_pos + c. The numeric
        matrix A already includes demand-window endpoint weights and c carries
        realised history for the first interval. Building both in NumPy before
        assigning them to CVXPY Parameters avoids Parameter-by-Parameter
        products, so window/history updates do not rebuild the problem. The
        shape depends only on horizon length and structural N; N=1 bypasses
        this machinery and retains the #1066 per-timestep path.
        """
        k_max = ceil(self.num_timesteps / self.capacity_charge_interval_timesteps)
        self.param_capacity_interval_matrix = cp.Parameter(
            (k_max, self.num_timesteps), nonneg=True, name="capacity_interval_matrix"
        )
        self.param_capacity_interval_matrix.value = np.zeros((k_max, self.num_timesteps))
        self.param_capacity_realised_contribution = cp.Parameter(
            k_max, nonneg=True, name="capacity_realised_contribution"
        )
        self.param_capacity_realised_contribution.value = np.zeros(k_max)

    def _init_capacity_multi_params(self) -> None:
        """Set up K independent capacity/demand components (issue #540 Part B).

        ``capacity_cost_per_kw`` is a list of K rates. Each component k gets its
        own rate, tariff measurement interval, eligibility window, MPC
        consideration, realised open-interval history and already-incurred
        incumbent peak - none shared with, copied from or influenced by any
        other component. All components price the SAME single physical dispatch
        (one ``p_grid_pos``, one solver call, one objective): only the capacity
        portion of the objective gains one independent peak epigraph per
        component, ``sum_k capacity_rate[k] * peak_import[k]``.

        This mirrors the released K=1 setup exactly, indexed by k:
        ``_init_capacity_window_param``   -> ``param_capacity_window_k[k]``
        ``_init_current_period_peak_param`` -> ``param_current_period_peak_k[k]``
        ``_init_capacity_interval_params`` -> ``param_capacity_interval_matrix_k[k]``
        / ``param_capacity_realised_contribution_k[k]`` (only when that
        component's own N_k > 1). A component whose rate is <= 0 is
        economically inactive - no peak_import variable, no capacity epigraph,
        no objective contribution, no active interval aggregation - exactly as
        ``capacity_cost_per_kw == 0`` is a no-op at K=1. Its fixed indexed
        window / incumbent Parameter containers may still exist as part of the
        generic structure; nothing reads them.
        """
        # capacity_cost_per_kw is a canonical K>=2 list here (utils.
        # canonicalize_capacity_charge_config collapsed a scalar / [] / [x]).
        self._capacity_cost_per_kw_list = self._get_capacity_cost_per_kw_list()
        self.n_capacity_components = len(self._capacity_cost_per_kw_list)
        self._capacity_charge_interval_timesteps_list = (
            self._get_capacity_charge_interval_timesteps_list()
        )
        # Per-component gate, mirroring the K=1 gate exactly but applied
        # independently: a component with rate <= 0 or N_k == 1 gets no
        # interval-aggregation machinery.
        self._capacity_interval_aggregation_active_list = [
            self._capacity_cost_per_kw_list[k] > 0
            and self._capacity_charge_interval_timesteps_list[k] > 1
            for k in range(self.n_capacity_components)
        ]
        # Scalar per-component incumbents: horizon-independent, created once
        # (like the K=1 scalar), never re-created on resize.
        self.param_current_period_peak_k = [
            cp.Parameter(nonneg=True, name=f"current_period_peak_{k}")
            for k in range(self.n_capacity_components)
        ]
        for p in self.param_current_period_peak_k:
            p.value = 0.0
        # Horizon-shaped Parameters: (re)created here and on every resize.
        self._init_capacity_multi_shape_params()

    def _init_capacity_multi_shape_params(self) -> None:
        """(Re)create the horizon-shaped per-component capacity Parameters
        (issue #540 Part B): one window vector per component, plus the interval
        matrix / realised-contribution pair for each component whose own
        N_k > 1. Called from ``_init_capacity_multi_params`` and from the
        horizon-resize block in ``perform_optimization``. The structural lists
        (rates, N_k, per-component aggregation gate) and the scalar incumbents
        are horizon-independent and are NOT touched here.
        """
        self.param_capacity_window_k = [
            cp.Parameter(self.num_timesteps, nonneg=True, name=f"capacity_window_mask_{k}")
            for k in range(self.n_capacity_components)
        ]
        for p in self.param_capacity_window_k:
            p.value = np.ones(self.num_timesteps)
        self.param_capacity_interval_matrix_k = [None] * self.n_capacity_components
        self.param_capacity_realised_contribution_k = [None] * self.n_capacity_components
        for k in range(self.n_capacity_components):
            if self._capacity_interval_aggregation_active_list[k]:
                self._init_capacity_interval_params_k(k)

    def _init_capacity_interval_params_k(self, k: int) -> None:
        """Per-component (issue #540 Part B) analogue of
        ``_init_capacity_interval_params`` for component ``k``: fixed-shape DPP
        Parameters for ``Q_k = A_k @ p_grid_pos + c_k``, shaped by the horizon
        and component ``k``'s own ``N_k`` (never another component's).
        """
        interval_n = self._capacity_charge_interval_timesteps_list[k]
        k_max = ceil(self.num_timesteps / interval_n)
        matrix = cp.Parameter(
            (k_max, self.num_timesteps), nonneg=True, name=f"capacity_interval_matrix_{k}"
        )
        matrix.value = np.zeros((k_max, self.num_timesteps))
        contribution = cp.Parameter(k_max, nonneg=True, name=f"capacity_realised_contribution_{k}")
        contribution.value = np.zeros(k_max)
        self.param_capacity_interval_matrix_k[k] = matrix
        self.param_capacity_realised_contribution_k[k] = contribution

    def _init_deferrable_load_params(self) -> None:
        """
        Initialize CVXPY parameters for deferrable loads (window masks and energy constraints).

        This method creates:
        - param_window_masks: Allow changing time windows without rebuilding the problem
        - param_target_energy: Target energy for Big-M energy constraints
        - param_energy_active: Flags to enable/disable energy constraints
        - param_required_timesteps: Required timesteps for binary loads
        - param_timesteps_active: Flags to enable/disable timestep constraints

        Called from __init__ and when resizing the optimization problem.
        """
        num_def_loads = self.optim_conf.get("number_of_deferrable_loads", 0)
        n = self.num_timesteps

        # Window Mask Parameters for Deferrable Loads
        # mask[t] = 0 means load must be off at timestep t
        # mask[t] = 1 means load can operate at timestep t
        self.param_window_masks = []
        for k in range(num_def_loads):
            mask = cp.Parameter(n, nonneg=True, name=f"window_mask_{k}")
            mask.value = np.ones(n)  # Default: no restriction
            self.param_window_masks.append(mask)

        # Energy Constraint Parameters for Deferrable Loads
        # Uses Big-M formulation to enable/disable the constraint
        self.param_target_energy = []  # Target energy in Wh
        self.param_energy_active = []  # 1 = constraint active, 0 = inactive (relaxed via Big-M)
        self.param_required_timesteps = []  # For binary loads: number of timesteps to run
        self.param_timesteps_active = []  # 1 = timestep constraint active, 0 = inactive
        self.param_rem_level = []  # Power (W) of the fractional remainder step (issue #1105)
        self.param_rem_active = []  # 1 = a fractional remainder step is required, 0 = none
        for k in range(num_def_loads):
            # Target energy parameter
            energy_param = cp.Parameter(nonneg=True, name=f"target_energy_{k}")
            energy_param.value = 0.0
            self.param_target_energy.append(energy_param)

            # Energy constraint active flag
            energy_active = cp.Parameter(nonneg=True, name=f"energy_active_{k}")
            energy_active.value = 0.0
            self.param_energy_active.append(energy_active)

            # Fractional remainder step of a semi-continuous load (issue #1105): the
            # power (W) of the single step that carries the part of the energy target
            # that is not a whole number of steps, and whether such a step exists.
            rem_level = cp.Parameter(nonneg=True, name=f"semi_cont_rem_level_{k}")
            rem_level.value = 0.0
            self.param_rem_level.append(rem_level)
            rem_active = cp.Parameter(nonneg=True, name=f"semi_cont_rem_active_{k}")
            rem_active.value = 0.0
            self.param_rem_active.append(rem_active)

            # Required timesteps for binary loads
            timesteps_param = cp.Parameter(nonneg=True, name=f"required_timesteps_{k}")
            timesteps_param.value = 0.0
            self.param_required_timesteps.append(timesteps_param)

            # Timesteps constraint active flag
            timesteps_active = cp.Parameter(nonneg=True, name=f"timesteps_active_{k}")
            timesteps_active.value = 0.0
            self.param_timesteps_active.append(timesteps_active)

        # Deferrable load current state parameters (for startup detection)
        # Allows updating def_current_state without rebuilding constraints.
        # IMPORTANT: Values MUST be exactly 0.0 or 1.0 (binary indicator).
        # Fractional values would weaken the MIP startup/on-off constraints.
        self.param_def_current_state = []
        for k in range(num_def_loads):
            p = cp.Parameter(nonneg=True, name=f"def_current_state_{k}")
            p.value = 0.0
            self.param_def_current_state.append(p)

        # Running lower-bound masks for single-constant loads that are currently running.
        # param_running_lb[k][t] = 1 forces p_def_bin2[k][t] = 1 (load must stay on).
        # param_already_running_sc[k] = 1 suppresses the mandatory startup event so the
        # solver doesn't try to turn the load off and back on to satisfy sum(starts)==1.
        self.param_running_lb = []
        self.param_already_running_sc = []
        # Steps that a still-running minimum on-time forces to be FULL steps (not the
        # fractional remainder step); only read for loads with a remainder (issue #1105).
        self.param_min_on_full_lb = []
        for k in range(num_def_loads):
            lb = cp.Parameter(n, nonneg=True, name=f"running_lb_{k}")
            lb.value = np.zeros(n)
            self.param_running_lb.append(lb)
            full_lb = cp.Parameter(n, nonneg=True, name=f"min_on_full_lb_{k}")
            full_lb.value = np.zeros(n)
            self.param_min_on_full_lb.append(full_lb)
            ar = cp.Parameter(nonneg=True, name=f"already_running_sc_{k}")
            ar.value = 0.0
            self.param_already_running_sc.append(ar)

        # Min-on-time elapsed tracking (for initial-condition remainder, issue #952).
        # param_current_on_timesteps[k]: integer timesteps the load has already been ON
        # at the start of this horizon. Only meaningful when def_current_state[k]=True
        # and def_minimum_on_time[k] > 0. Absent in optim_conf -> no initial force.
        # This is a scalar nonneg Parameter (mirrors param_def_current_state).
        # The CONSTRAINT enforcing remaining = max(0, N - elapsed) ON steps is applied
        # by writing param_running_lb in the per-solve param-update block below.
        self.param_current_on_timesteps = []
        for k in range(num_def_loads):
            cot = cp.Parameter(nonneg=True, name=f"current_on_timesteps_{k}")
            cot.value = 0.0
            self.param_current_on_timesteps.append(cot)

        # Min-off-time elapsed tracking (for initial-condition remainder, #952 follow-on).
        # param_current_off_timesteps[k]: integer timesteps the load has already been OFF
        # at the start of this horizon. Only meaningful when def_current_state[k]=False
        # and def_minimum_off_time[k] > 0. Absent in optim_conf -> no initial force.
        # The CONSTRAINT enforcing remaining = max(0, N - elapsed) OFF steps is applied
        # by writing param_running_ub in the per-solve param-update block below.
        self.param_current_off_timesteps = []
        for k in range(num_def_loads):
            coft = cp.Parameter(nonneg=True, name=f"current_off_timesteps_{k}")
            coft.value = 0.0
            self.param_current_off_timesteps.append(coft)

        # Force-OFF mask: param_running_ub[k] is a per-load length-n CVXPY Parameter
        # vector. Default value 1.0 = no force (upper bound is never tight). When the
        # min-off remainder is active, entries are set to 0.0 to force bin2[k][t] <= 0.
        # Constraint bin2[k] <= param_running_ub[k] is added ONLY for loads with
        # def_minimum_off_time[k] > 0 (so inactive loads never see a trivial bin2<=1
        # constraint). Mirrors param_running_lb but for the OFF direction.
        self.param_running_ub = []
        for k in range(num_def_loads):
            ub = cp.Parameter(n, nonneg=True, name=f"running_ub_{k}")
            ub.value = np.ones(n)
            self.param_running_ub.append(ub)

        # Current-power parameters (issue #605).
        # param_def_current_power[k]: the actual power (W) the load is drawing at t=0.
        # param_def_current_power_active[k]: 1 iff the power-pin constraint should be
        #   tight (i.e. the load is affected AND pin-eligible, see below). Both are set
        #   on every solve by _update_def_current_power_params. Default 0.0 = no-op.
        # _def_current_power_affected[k]: True iff def_current_power changes anything for
        #   load k (drives the t=0 force-on / phantom-startup suppression). Excludes
        #   single_const / sequence / thermal loads entirely (see the update method).
        self.param_def_current_power = []
        self.param_def_current_power_active = []
        self._def_current_power_affected = [False] * num_def_loads
        for k in range(num_def_loads):
            pw = cp.Parameter(nonneg=True, name=f"def_current_power_{k}")
            pw.value = 0.0
            self.param_def_current_power.append(pw)
            active = cp.Parameter(nonneg=True, name=f"def_current_power_active_{k}")
            active.value = 0.0
            self.param_def_current_power_active.append(active)

        # Separate soft reference to the last executed setpoint (issue #1195).
        # This never pins P_deferrable; validity is an objective coefficient
        # that can be toggled safely on a cached solve.
        self.param_def_previous_power = []
        self.param_def_previous_power_valid = []
        for k in range(num_def_loads):
            previous = cp.Parameter(nonneg=True, name=f"def_previous_power_{k}")
            previous.value = 0.0
            self.param_def_previous_power.append(previous)
            valid = cp.Parameter(nonneg=True, name=f"def_previous_power_valid_{k}")
            valid.value = 0.0
            self.param_def_previous_power_valid.append(valid)

        # Completed operating-timesteps parameters (issue #983).
        # param_current_operating_timesteps[k]: how many operating timesteps load k has
        # already run today. Used to decrement required_timesteps and target_energy in the
        # per-solve param-update block, clamped at 0. Absent key -> no decrement (no-op).
        self.param_current_operating_timesteps = []
        for k in range(num_def_loads):
            cotp = cp.Parameter(nonneg=True, name=f"current_operating_timesteps_{k}")
            cotp.value = 0.0
            self.param_current_operating_timesteps.append(cotp)

        # Load active parameters: allows deactivating non-thermal loads with 0 operating
        # timesteps without rebuilding the problem. When param_load_active[k] = 0, all
        # binary variables for load k are forced to 0 by constraints, letting the solver
        # presolve them away instantly instead of branching on them.
        self.param_load_active = []
        for k in range(num_def_loads):
            p = cp.Parameter(nonneg=True, name=f"load_active_{k}")
            p.value = 1.0  # Default: all loads active
            self.param_load_active.append(p)
        # Thermal Parameters for warm-starting
        # Dict keyed by load index k, stores all parameters needed for thermal constraints
        # This allows updating runtime values (forecasts, temperatures) without rebuilding constraints
        self.param_thermal = {}
        # Lag window of each thermal_config load with thermal_inertia (#1136): its
        # length and the fixed heat and cooling terms, so a cache hit can recheck the
        # fixed temperature path against the new bounds without rebuilding.
        self._thermal_lag_window = {}
        # Effective per-step floor of each shared tank (static list and
        # min_temperature_curve combined), keyed by tank index; filled when the
        # tank is built and published as min_temp_heater{k} for its members.
        self._shared_tank_min_floors = {}
        # COP refinement mode, validated once: an unknown value (e.g. a typo) falls
        # back to the default instead of silently running the DP.
        cop_solver = str(self.optim_conf.get("cop_solver", "static")).strip().lower()
        if cop_solver not in ("static", "auto", "dp"):
            self.logger.warning(
                "cop_solver=%r is not one of 'static', 'auto', 'dp'; using 'static'",
                self.optim_conf.get("cop_solver"),
            )
            cop_solver = "static"
        self._cop_solver = cop_solver
        def_load_config = self.optim_conf.get("def_load_config", []) or []
        for k in range(num_def_loads):
            if k < len(def_load_config) and def_load_config[k]:
                cfg = def_load_config[k]
                if "thermal_config" in cfg:
                    hc = cfg["thermal_config"]
                    if isinstance(hc, dict):
                        for bad_key in (key for key in hc if key not in THERMAL_CONFIG_KNOWN_KEYS):
                            hint = THERMAL_CONFIG_KEY_HINTS.get(bad_key)
                            if hint:
                                correct_key, role = hint
                                self.logger.warning(
                                    "Deferrable load %d thermal_config: unknown key '%s' is "
                                    "ignored; did you mean '%s' (%s)?",
                                    k,
                                    bad_key,
                                    correct_key,
                                    role,
                                )
                            else:
                                self.logger.warning(
                                    "Deferrable load %d thermal_config: unknown key '%s' is "
                                    "ignored. Recognized keys: %s.",
                                    k,
                                    bad_key,
                                    ", ".join(sorted(THERMAL_CONFIG_KNOWN_KEYS)),
                                )
                    init_temp = float(hc.get("start_temperature", 20.0) or 20.0)
                    min_temps = hc.get("min_temperatures", [])
                    max_temps = hc.get("max_temperatures", [])
                    desired_temps = hc.get("desired_temperatures", [])

                    self.param_thermal[k] = {
                        "type": "thermal_config",
                        "start_temp": cp.Parameter(name=f"thermal_start_temp_{k}", value=init_temp),
                        "outdoor_temp": cp.Parameter(n, name=f"thermal_outdoor_temp_{k}"),
                        "min_temps": cp.Parameter(n, name=f"thermal_min_temps_{k}"),
                        "max_temps": cp.Parameter(n, name=f"thermal_max_temps_{k}"),
                        "desired_temps": cp.Parameter(n, name=f"thermal_desired_temps_{k}"),
                    }
                    # Initialize with default values
                    self.param_thermal[k]["outdoor_temp"].value = np.full(n, 15.0)
                    self.param_thermal[k]["min_temps"].value = self._pad_temp_array(
                        min_temps, n, 18.0
                    )
                    self.param_thermal[k]["max_temps"].value = self._pad_temp_array(
                        max_temps, n, 26.0
                    )
                    self.param_thermal[k]["desired_temps"].value = self._pad_temp_array(
                        desired_temps, n, 22.0
                    )

                elif "thermal_battery" in cfg:
                    hc = cfg["thermal_battery"]
                    init_temp = float(hc.get("start_temperature", 20.0) or 20.0)
                    min_temps = hc.get("min_temperatures", [])
                    max_temps = hc.get("max_temperatures", [])
                    desired_temps = hc.get("desired_temperatures", [])

                    self.param_thermal[k] = {
                        "type": "thermal_battery",
                        "start_temp": cp.Parameter(
                            name=f"thermal_battery_start_temp_{k}", value=init_temp
                        ),
                        "outdoor_temp": cp.Parameter(n, name=f"thermal_battery_outdoor_temp_{k}"),
                        "min_temps": cp.Parameter(n, name=f"thermal_battery_min_temps_{k}"),
                        "max_temps": cp.Parameter(n, name=f"thermal_battery_max_temps_{k}"),
                        "thermal_losses": cp.Parameter(n, name=f"thermal_battery_losses_{k}"),
                        "heating_demand": cp.Parameter(
                            n, name=f"thermal_battery_heating_demand_{k}"
                        ),
                        "thermal_balance": cp.Parameter(n, name=f"thermal_battery_balance_{k}"),
                        "heatpump_cops": cp.Parameter(n, name=f"thermal_battery_cops_{k}"),
                        "desired_temps": cp.Parameter(n, name=f"thermal_battery_desired_temps_{k}"),
                        # Room a bound gets when free gains alone carry the store
                        # past it (zero: the bound is hard). A Parameter, so a
                        # cached problem follows the forecast of each run.
                        "bound_relief": cp.Parameter(
                            n, nonneg=True, name=f"thermal_battery_bound_relief_{k}"
                        ),
                    }
                    # Initialize with default values
                    self.param_thermal[k]["outdoor_temp"].value = np.full(n, 15.0)
                    self.param_thermal[k]["min_temps"].value = self._pad_temp_array(
                        min_temps, n, 18.0
                    )
                    self.param_thermal[k]["max_temps"].value = self._pad_temp_array(
                        max_temps, n, 26.0
                    )
                    self.param_thermal[k]["thermal_losses"].value = np.zeros(n)
                    self.param_thermal[k]["heating_demand"].value = np.zeros(n)
                    self.param_thermal[k]["thermal_balance"].value = np.zeros(n)
                    self.param_thermal[k]["bound_relief"].value = np.zeros(n)
                    self.param_thermal[k]["heatpump_cops"].value = np.full(n, 3.0)
                    self.param_thermal[k]["desired_temps"].value = self._pad_temp_array(
                        desired_temps, n, 22.0
                    )

                    # Thermal inertia support (first-order low-pass filter on heat input)
                    # Always define q_input_start so downstream logic can rely on its presence.
                    # tau_hours controls whether inertia dynamics are applied, not whether
                    # this parameter exists.
                    q_input_init = float(hc.get("q_input_initial", 0.0) or 0.0)
                    self.param_thermal[k]["q_input_start"] = cp.Parameter(
                        name=f"thermal_battery_q_input_start_{k}", value=q_input_init
                    )

        # Legacy compatibility - keep param_thermal_start_temps as alias
        self.param_thermal_start_temps = {
            k: (params["type"], params["start_temp"]) for k, params in self.param_thermal.items()
        }

    def _pad_temp_array(self, temp_list: list, n: int, default: float) -> np.ndarray:
        """Pad/truncate temperature list to length n, replacing None with default."""
        if not temp_list:
            return np.full(n, default)
        arr = np.array([default if v is None else float(v) for v in temp_list[:n]])
        if len(arr) < n:
            arr = np.concatenate([arr, np.full(n - len(arr), default)])
        return arr

    def _persist_q_input(self, k: int, params: dict, hc: dict) -> None:
        """Auto-persist Q_input from previous solve and apply manual override.

        Called on cache hit to carry forward the thermal inertia filter state.
        Only persists when thermal inertia is currently enabled (tau > 0) AND a
        previous solve produced q_input values. If tau was changed to 0, any stale
        q_input_var is cleared to prevent surprising persistence.

        :param k: Deferrable load index
        :param params: The param_thermal[k] dict for this load
        :param hc: The thermal_battery config dict from def_load_config
        """
        tau_hours = float(hc.get("thermal_inertia_time_constant", 0.0) or 0.0)

        if tau_hours > 0 and "q_input_var" in params:
            prev_q = params["q_input_var"].value
            if prev_q is not None and len(prev_q) > 1:
                # Use index 1: in MPC the horizon shifts by one timestep,
                # so prev_q[1] becomes the new initial condition.
                new_q_start = float(prev_q[1])
                self.logger.debug(
                    "Auto-persisting q_input for load %s: %.4f -> %.4f",
                    k,
                    params["q_input_start"].value,
                    new_q_start,
                )
                params["q_input_start"].value = new_q_start
            elif prev_q is None:
                # Previous solve was infeasible — q_input has no values.
                # Fall back to heating demand so the next iteration doesn't
                # stay stuck at q_input_start=0 (which causes a persistent
                # infeasibility loop when start_temp <= min_temp).
                demand = params.get("heating_demand")
                fallback = 0.0
                if (
                    demand is not None
                    and hasattr(demand, "value")
                    and demand.value is not None
                    and len(demand.value) > 0
                ):
                    fallback = max(float(demand.value[0]), 0.0)
                old_val = float(params["q_input_start"].value or 0.0)
                if fallback > 0.0 or old_val < 1e-6:
                    params["q_input_start"].value = fallback
                    if abs(fallback - old_val) > 1e-6:
                        self.logger.warning(
                            "Load %s: previous solve infeasible, resetting "
                            "q_input_start from %.4f to heating demand fallback %.4f",
                            k,
                            old_val,
                            fallback,
                        )
                # Force problem rebuild so the feasibility guard in
                # _add_thermal_battery_constraints re-evaluates with the
                # updated q_input_start.  Without this, the constraint
                # structure from the initial build is reused on warm-start
                # and the guard condition is never re-checked.
                self.prob = None
                # Skip the q_input_initial override below — the recovery
                # value must survive to break the infeasibility loop.
                return
        elif tau_hours == 0 and "q_input_var" in params:
            # Inertia was disabled — clear stale variable reference
            del params["q_input_var"]
            params["q_input_start"].value = 0.0

        # Manual override via config takes priority
        if "q_input_initial" in hc:
            params["q_input_start"].value = float(hc.get("q_input_initial", 0.0) or 0.0)

    def _update_def_current_state_params(self, num_def_loads: int) -> None:
        """Update def_current_state CVXPY Parameters from optim_conf.

        Validates that each entry is a bool or numeric 0/1, raising ValueError
        for unexpected values that would silently weaken MIP constraints.
        Missing entries default to off (0.0).
        """
        if "def_current_state" not in self.optim_conf:
            # Reset all to 0.0 to avoid stale values from previous solves
            for k in range(min(num_def_loads, len(self.param_def_current_state))):
                self.param_def_current_state[k].value = 0.0
            return

        def_state_conf = self.optim_conf["def_current_state"]
        n_conf_states = len(def_state_conf)

        if n_conf_states != num_def_loads:
            self.logger.warning(
                "def_current_state length mismatch: "
                "num_deferrable_loads=%d, len(def_current_state)=%d; "
                "extra entries will be ignored or missing ones assumed off",
                num_def_loads,
                n_conf_states,
            )

        for k in range(num_def_loads):
            state = def_state_conf[k] if k < n_conf_states else False
            # Validate binary: accept bool and numeric 0/1, reject everything else
            if isinstance(state, bool):
                self.param_def_current_state[k].value = float(state)
            elif isinstance(state, int | float) and state in (0, 1, 0.0, 1.0):
                self.param_def_current_state[k].value = float(state)
            else:
                raise ValueError(
                    f"Invalid def_current_state value at index {k}: {state!r}. "
                    "Expected one of {{True, False, 0, 1, 0.0, 1.0}}."
                )

    @staticmethod
    def _coerce_nonneg_timesteps(value, k: int, param_name: str) -> int:
        """Validate a per-load timestep entry into a non-negative int (issue #952).

        Shared by def_minimum_on_time, def_minimum_off_time, def_current_on_timesteps,
        and def_current_off_timesteps so all min-on/off and elapsed-timestep validation
        lives in one place and a malformed value fails loudly with context instead of
        a bare int() error.
        """
        try:
            steps = int(value)
        except (TypeError, ValueError) as err:
            raise ValueError(
                f"Invalid {param_name} value at index {k}: {value!r}. "
                "Expected a non-negative integer (timesteps)."
            ) from err
        if steps < 0:
            raise ValueError(f"{param_name}[{k}]={steps} is negative; must be >= 0.")
        return steps

    def _update_def_current_on_timesteps_params(self, num_def_loads: int) -> None:
        """Update def_current_on_timesteps CVXPY Parameters from optim_conf.

        Reads ``optim_conf["def_current_on_timesteps"]`` (a per-load list of
        non-negative integers representing how many timesteps each load has
        already been ON at the start of the horizon) and writes the values
        into ``self.param_current_on_timesteps``.

        This is used to compute the remaining min-on-time steps for a currently-
        running load (issue #952): remaining = max(0, N - elapsed). When the key
        is absent from optim_conf the parameter is reset to 0.0 for all loads,
        which means no initial-run forcing is applied (NOT assumed-zero-elapsed;
        the absent-key path is intentionally a no-op).

        See also: ``_update_def_current_state_params`` (mirrors the same pattern).
        """
        if "def_current_on_timesteps" not in self.optim_conf:
            for k in range(min(num_def_loads, len(self.param_current_on_timesteps))):
                self.param_current_on_timesteps[k].value = 0.0
            return

        cot_conf = self.optim_conf["def_current_on_timesteps"]
        n_conf = len(cot_conf)
        if n_conf != num_def_loads:
            self.logger.warning(
                "def_current_on_timesteps length mismatch: "
                "num_deferrable_loads=%d, len(def_current_on_timesteps)=%d; "
                "extra entries will be ignored or missing ones assumed 0",
                num_def_loads,
                n_conf,
            )

        for k in range(num_def_loads):
            val = cot_conf[k] if k < n_conf else 0
            elapsed = self._coerce_nonneg_timesteps(val, k, "def_current_on_timesteps")
            if k < len(self.param_current_on_timesteps):
                self.param_current_on_timesteps[k].value = float(elapsed)

    def _update_def_current_off_timesteps_params(self, num_def_loads: int) -> None:
        """Update def_current_off_timesteps CVXPY Parameters from optim_conf.

        Reads ``optim_conf["def_current_off_timesteps"]`` (a per-load list of
        non-negative integers representing how many timesteps each load has
        already been OFF at the start of the horizon) and writes the values
        into ``self.param_current_off_timesteps``.

        This is used to compute the remaining min-off-time steps for a currently-
        stopped load (#952 follow-on): remaining = max(0, N - elapsed). When the key
        is absent from optim_conf the parameter is reset to 0.0 for all loads,
        which means no initial-off forcing is applied (NOT assumed-zero-elapsed;
        the absent-key path is intentionally a no-op).

        See also: ``_update_def_current_on_timesteps_params`` (mirrors the same pattern).
        """
        if "def_current_off_timesteps" not in self.optim_conf:
            for k in range(min(num_def_loads, len(self.param_current_off_timesteps))):
                self.param_current_off_timesteps[k].value = 0.0
            return

        coft_conf = self.optim_conf["def_current_off_timesteps"]
        n_conf = len(coft_conf)
        if n_conf != num_def_loads:
            self.logger.warning(
                "def_current_off_timesteps length mismatch: "
                "num_deferrable_loads=%d, len(def_current_off_timesteps)=%d; "
                "extra entries will be ignored or missing ones assumed 0",
                num_def_loads,
                n_conf,
            )

        for k in range(num_def_loads):
            val = coft_conf[k] if k < n_conf else 0
            elapsed = self._coerce_nonneg_timesteps(val, k, "def_current_off_timesteps")
            if k < len(self.param_current_off_timesteps):
                self.param_current_off_timesteps[k].value = float(elapsed)

    def _normalize_def_power_change_weights(self) -> tuple[float, ...]:
        """Validate and freeze the eligible per-load setpoint-change weights."""
        count = int(self.optim_conf.get("number_of_deferrable_loads", 0) or 0)
        raw = self.optim_conf.get("deferrable_power_change_cost")
        if raw is None:
            values = [0.0] * count
        elif isinstance(raw, list | tuple | np.ndarray):
            values = list(np.asarray(raw, dtype=object).ravel())
        else:
            values = [raw] * count
        values = values[:count] + [0.0] * max(0, count - len(values))

        configured = []
        for k, value in enumerate(values):
            if value is None:
                value = 0.0
            if isinstance(value, bool):
                raise ValueError(
                    f"deferrable_power_change_cost[{k}] must be a finite non-negative number"
                )
            try:
                weight = float(value)
            except (TypeError, ValueError, OverflowError) as err:
                raise ValueError(
                    f"deferrable_power_change_cost[{k}] must be a finite non-negative number"
                ) from err
            if not np.isfinite(weight) or weight < 0 or weight > utils.MAX_LOAD_NUMBER:
                raise ValueError(
                    f"deferrable_power_change_cost[{k}]={weight!r} must be finite and between "
                    f"0 and {utils.MAX_LOAD_NUMBER:g}"
                )
            configured.append(weight)

        semi_cont = self.optim_conf.get("treat_deferrable_load_as_semi_cont")
        single_constant = self.optim_conf.get("set_deferrable_load_single_constant")
        nominal = self.optim_conf.get("nominal_power_of_deferrable_loads")
        electric = self.optim_conf.get("is_electric_load")
        load_configs = self.optim_conf.get("def_load_config")
        semi_cont = [] if semi_cont is None else semi_cont
        single_constant = [] if single_constant is None else single_constant
        nominal = [] if nominal is None else nominal
        electric = [True] * count if electric is None else electric
        load_configs = [] if load_configs is None else load_configs
        shared_members = self._load_shared_tank_membership()

        eligible = []
        for k, weight in enumerate(configured):
            is_sequence = k < len(nominal) and isinstance(nominal[k], list)
            load_config = load_configs[k] if k < len(load_configs) else {}
            is_excluded_thermal = k in shared_members or any(
                key in (load_config or {}) for key in ("thermal_battery", "thermal_source")
            )
            is_electric = k >= len(electric) or bool(electric[k])
            is_semi_cont = k < len(semi_cont) and bool(semi_cont[k])
            is_single_constant = k < len(single_constant) and bool(single_constant[k])
            if is_electric and not (
                is_semi_cont or is_single_constant or is_sequence or is_excluded_thermal
            ):
                eligible.append(weight)
            else:
                eligible.append(0.0)
        return tuple(eligible)

    def _update_def_previous_power_params(self, num_def_loads: int) -> None:
        """Refresh the separate, optional MPC setpoint reference (issue #1195)."""
        power_values = self.optim_conf.get("def_previous_power")
        valid_values = self.optim_conf.get("def_previous_power_valid")
        power_values = [] if power_values is None else power_values
        valid_values = [] if valid_values is None else valid_values
        if isinstance(power_values, np.ndarray | tuple):
            power_values = list(power_values)
        elif not isinstance(power_values, list):
            power_values = [power_values] * num_def_loads
        if isinstance(valid_values, np.ndarray | tuple):
            valid_values = list(valid_values)
        elif not isinstance(valid_values, list):
            valid_values = [valid_values] * num_def_loads
        if not power_values and not valid_values:
            power_values = [0.0] * num_def_loads
            valid_values = [False] * num_def_loads
        elif "def_previous_power_valid" not in self.optim_conf:
            valid_values = [value is not None for value in power_values]
        if len(power_values) != num_def_loads or len(valid_values) != num_def_loads:
            self.logger.warning(
                "def_previous_power length mismatch: num_deferrable_loads=%d, "
                "len(def_previous_power)=%d, len(def_previous_power_valid)=%d; "
                "missing entries are treated as unavailable",
                num_def_loads,
                len(power_values),
                len(valid_values),
            )

        for k in range(min(num_def_loads, len(self.param_def_previous_power))):
            power = power_values[k] if k < len(power_values) else 0.0
            valid = valid_values[k] if k < len(valid_values) else False
            if power is None:
                power = 0.0
                valid = False
            if isinstance(power, bool):
                raise ValueError(f"Invalid def_previous_power value at index {k}: {power!r}.")
            try:
                watts = float(power)
            except (TypeError, ValueError, OverflowError) as err:
                raise ValueError(
                    f"Invalid def_previous_power value at index {k}: {power!r}."
                ) from err
            if not np.isfinite(watts) or watts < 0 or watts > utils.MAX_LOAD_NUMBER:
                raise ValueError(
                    f"def_previous_power[{k}]={watts!r} must be finite and between 0 and "
                    f"{utils.MAX_LOAD_NUMBER:g} watts."
                )
            if not isinstance(valid, bool | int | float) or valid not in (False, True, 0, 1):
                raise ValueError(
                    f"Invalid def_previous_power_valid value at index {k}: {valid!r}. "
                    "Expected a boolean or 0/1."
                )
            self.param_def_previous_power[k].value = watts
            self.param_def_previous_power_valid[k].value = float(bool(valid))

    @staticmethod
    def _coerce_nonneg_power(value, k: int, param_name: str) -> float:
        """Validate a per-load def_current_power entry into a non-negative float (issue #605).

        A malformed value fails loudly with the param name and index for context.
        """
        try:
            watts = float(value)
        except (TypeError, ValueError) as err:
            raise ValueError(
                f"Invalid {param_name} value at index {k}: {value!r}. "
                "Expected a non-negative number (watts)."
            ) from err
        if watts < 0:
            raise ValueError(f"{param_name}[{k}]={watts} is negative; must be >= 0.")
        return watts

    def _update_def_current_power_params(self, num_def_loads: int) -> None:
        """Update def_current_power CVXPY Parameters from optim_conf (issue #605).

        Reads ``optim_conf["def_current_power"]`` (a per-load list of non-negative
        floats in watts representing the power each load is currently drawing) and
        writes the values into ``self.param_def_current_power`` and
        ``self.param_def_current_power_active``.

        Side-effect: when power[k] > 0, also bumps ``param_def_current_state[k]``
        to max(existing, 1.0) so the t=0 phantom-startup penalty is suppressed
        (mirrors the logic a caller would supply via def_current_state). The
        *input* boolean def_current_state is left untouched; only the internal
        CVXPY Parameter is shared.

        When the key is absent from optim_conf all parameters reset to 0.0, which
        is an exact no-op (no pin, no force-on, no phantom-startup suppression).

        Must be called AFTER ``_update_def_current_state_params`` so the existing
        param_def_current_state value is available for the max(...) bump.
        """
        self._def_current_power_affected = [False] * num_def_loads
        if "def_current_power" not in self.optim_conf:
            for k in range(min(num_def_loads, len(self.param_def_current_power))):
                self.param_def_current_power[k].value = 0.0
                self.param_def_current_power_active[k].value = 0.0
            return

        dcp_conf = self.optim_conf["def_current_power"]
        n_conf = len(dcp_conf)
        if n_conf != num_def_loads:
            self.logger.warning(
                "def_current_power length mismatch: "
                "num_deferrable_loads=%d, len(def_current_power)=%d; "
                "extra entries will be ignored or missing ones assumed 0",
                num_def_loads,
                n_conf,
            )

        # Eligibility is structural (determined at build time from load type).
        # Re-derive it here using the same flags used in the constraint block so the
        # parameters match what was baked into the problem.
        nominal_powers = self.optim_conf.get("nominal_power_of_deferrable_loads", [])
        semi_cont_flags = self.optim_conf.get("treat_deferrable_load_as_semi_cont", [])
        single_const_flags = self.optim_conf.get("set_deferrable_load_single_constant", [])
        # Shared-tank members carry `thermal_source`, not `thermal_config` /
        # `thermal_battery`, so they never land in param_thermal: count them as
        # thermal here too, exactly like the param_load_active check does.
        shared_tank_membership = self._load_shared_tank_membership()

        for k in range(num_def_loads):
            val = dcp_conf[k] if k < n_conf else 0
            watts = self._coerce_nonneg_power(val, k, "def_current_power")

            if k < len(self.param_def_current_power):
                self.param_def_current_power[k].value = watts

            is_semi_cont = semi_cont_flags[k] if k < len(semi_cont_flags) else False
            is_single_const = single_const_flags[k] if k < len(single_const_flags) else False
            is_sequence_load = k < len(nominal_powers) and isinstance(nominal_powers[k], list)
            is_thermal = k in self.param_thermal or k in shared_tank_membership

            # A load is AFFECTED by def_current_power only when injecting its t=0
            # power/on-state is meaningful and safe. Excluded entirely:
            #   - single_const: runs as one fixed block; "currently running" is already
            #     handled by def_current_state (which pins the remaining required
            #     timesteps). A below-nominal pin here would fight the required-energy
            #     target and silently relax the MIP, so use def_current_state for these.
            #   - sequence (list-valued nominal power): shaped by convolution, no free
            #     t=0 power variable to pin or force.
            #   - thermal: governed by temperature dynamics, not an on/off binary.
            affected = watts > 0 and not is_single_const and not is_sequence_load and not is_thermal
            if k < len(self._def_current_power_affected):
                self._def_current_power_affected[k] = affected

            # The power PIN additionally needs a free t=0 power variable, so semi_cont
            # is excluded from the pin (its power == nominal*bin); for an affected
            # semi_cont load the t=0 force-on alone injects nominal (or the remainder
            # step's average power when under one step of energy remains), which is
            # correct for an on/off device.
            pin_active = affected and not is_semi_cont
            if k < len(self.param_def_current_power_active):
                self.param_def_current_power_active[k].value = 1.0 if pin_active else 0.0

            # Suppress phantom startup: if this load is reported as running now,
            # bump param_def_current_state so t=0 is not counted as a start event.
            if affected and k < len(self.param_def_current_state):
                self.param_def_current_state[k].value = max(
                    self.param_def_current_state[k].value, 1.0
                )

    def _update_def_current_operating_timesteps_params(self, num_def_loads: int) -> None:
        """Update def_current_operating_timesteps CVXPY Parameters from optim_conf (issue #983).

        Reads ``optim_conf["def_current_operating_timesteps"]`` (a per-load list of
        non-negative integers representing how many operating timesteps each must-run load
        has already completed today) and writes the values into
        ``self.param_current_operating_timesteps``.

        When the key is absent from optim_conf all parameters reset to 0.0, which is an
        exact no-op (no decrement applied). The actual decrement of ``required_timesteps``
        and ``target_energy`` is applied in the per-solve param-update loop using the
        parameter values set here.

        A length mismatch is warned and handled gracefully: extra entries are ignored,
        missing ones are assumed 0 (no decrement for that load).
        """
        if "def_current_operating_timesteps" not in self.optim_conf:
            for k in range(min(num_def_loads, len(self.param_current_operating_timesteps))):
                self.param_current_operating_timesteps[k].value = 0.0
            return

        cots_conf = self.optim_conf["def_current_operating_timesteps"]
        n_conf = len(cots_conf)
        if n_conf != num_def_loads:
            self.logger.warning(
                "def_current_operating_timesteps length mismatch: "
                "num_deferrable_loads=%d, len(def_current_operating_timesteps)=%d; "
                "extra entries will be ignored or missing ones assumed 0",
                num_def_loads,
                n_conf,
            )

        for k in range(num_def_loads):
            val = cots_conf[k] if k < n_conf else 0
            elapsed = self._coerce_nonneg_timesteps(val, k, "def_current_operating_timesteps")
            if k < len(self.param_current_operating_timesteps):
                self.param_current_operating_timesteps[k].value = float(elapsed)

    def _batt_list(
        self,
        source: dict,
        key: str,
        *,
        required: bool = False,
        default: float | None = None,
    ) -> list:
        """
        Normalise one plant_conf/optim_conf battery value into a length
        self.n_batt list.

        utils.check_batt_params has already normalised these values before
        they reach this class: at number_of_batteries == 1 the value is left
        a bare scalar (single-battery math untouched); at N > 1 it is already
        an exact-length-N list. This helper only wraps the N==1 scalar into a
        1-element list so the rest of this module can iterate uniformly over
        ``for k in range(self.n_batt)``. It never mutates ``source``.

        ``required=True`` mirrors an existing direct ``source[key]`` read
        (KeyError if missing); ``required=False`` mirrors an existing
        ``source.get(key, default)`` read.
        """
        value = source[key] if required else source.get(key, default)
        if isinstance(value, list):
            if len(value) != self.n_batt:
                raise ValueError(
                    f"{key} has {len(value)} entries but number_of_batteries={self.n_batt}"
                )
            return value
        return [value] * self.n_batt

    def _batt_weight_list(self, value) -> list:
        """
        Normalise weight_battery_charge/weight_battery_discharge into a
        length self.n_batt list, mirroring utils.check_batt_weight_params'
        disambiguation at this module's own boundary.

        At n_batt == 1 the single entry IS the original value untouched
        (scalar or a flat time-series list): wrapping it as index 0 of a
        1-element list is a no-op for every existing single-battery read site
        (they all did ``np.array(weight_dis)`` on the raw value; now they do the
        exact same thing on ``weight_list[0]``).

        At n_batt > 1, utils.check_batt_weight_params has already resolved the
        value into a length-n_batt nested list (each entry a per-battery
        scalar or time series) before it reaches here, so the common case is
        just a pass-through. The remaining branches are a defensive fallback
        for a hand-built config that bypassed utils.py (e.g. a unit test
        constructing plant_conf/optim_conf directly): a bare scalar or a flat
        list not of length n_batt is broadcast/shared to every battery.
        """
        if self.n_batt == 1:
            return [value]
        if isinstance(value, list) and len(value) == self.n_batt:
            return list(value)
        return [value] * self.n_batt

    def _batt_derating_list(self, value) -> list:
        """
        Normalise battery_charge_power_derating into a length self.n_batt list.

        utils.check_batt_charge_derating has already validated the shape and, at
        N > 1, nested it per battery; this helper only dispatches on that shape
        so the rest of this module can iterate over ``for k in range(n_batt)``.
        A shared table is a list of [soc_threshold, power_max] pairs, so its first
        element's first element is a number; a per-battery value is a list of
        such tables, so that same position holds a pair.
        """
        if not value:
            return [None] * self.n_batt
        if isinstance(value[0][0], list | tuple):
            return list(value)
        return [value] * self.n_batt

    def _batt_watts_list(self, key: str) -> list:
        """Read an optional per-battery power (W, default 0) and reject invalid values."""
        values = [
            0 if value is None else value
            for value in self._batt_list(self.plant_conf, key, default=0)
        ]
        for k, value in enumerate(values):
            if not utils._is_real_number(value) or value < 0:
                label = f"{key}[{k}]" if self.n_batt > 1 else key
                raise ValueError(f"{label} must be a finite number of Watts >= 0, got {value!r}")
        return values

    def _battery_conf_as_lists(self) -> dict:
        """
        Read every per-battery plant_conf/optim_conf value as a length
        self.n_batt list. Called from variable/parameter construction,
        constraint building, the objective, and results extraction, so every
        caller stays in lockstep on the same normalised view. Read-only:
        never mutates self.plant_conf/self.optim_conf.
        """
        return {
            "charge_power_max": self._batt_list(
                self.plant_conf, "battery_charge_power_max", default=0
            ),
            "discharge_power_max": self._batt_list(
                self.plant_conf, "battery_discharge_power_max", default=0
            ),
            "self_discharge_power": self._batt_watts_list("battery_self_discharge_power"),
            "active_power_loss": self._batt_watts_list("battery_active_power_loss"),
            "cap": self._batt_list(
                self.plant_conf, "battery_nominal_energy_capacity", required=True
            ),
            "eff_dis": self._batt_list(
                self.plant_conf, "battery_discharge_efficiency", required=True
            ),
            "eff_chg": self._batt_list(self.plant_conf, "battery_charge_efficiency", required=True),
            "soc_min": self._batt_list(
                self.plant_conf, "battery_minimum_state_of_charge", required=True
            ),
            "soc_max": self._batt_list(
                self.plant_conf, "battery_maximum_state_of_charge", required=True
            ),
            "soc_target": self._batt_list(
                self.plant_conf, "battery_target_state_of_charge", required=True
            ),
            "stress_cost": self._batt_list(self.plant_conf, "battery_stress_cost", default=0),
            "soc_deficit_threshold": self._batt_list(
                self.optim_conf, "battery_soc_deficit_threshold", default=0.4
            ),
            "soc_deficit_cost": self._batt_list(
                self.optim_conf, "battery_soc_deficit_cost", default=0.0
            ),
            "soc_surplus_threshold": self._batt_list(
                self.optim_conf, "battery_soc_surplus_threshold", default=0.9
            ),
            "soc_surplus_cost": self._batt_list(
                self.optim_conf, "battery_soc_surplus_cost", default=0.0
            ),
            "weight_dis": self._batt_weight_list(self.optim_conf["weight_battery_discharge"]),
            "weight_chg": self._batt_weight_list(self.optim_conf["weight_battery_charge"]),
            "charge_derating": self._batt_derating_list(
                self.plant_conf.get("battery_charge_power_derating")
            ),
        }

    def _max_charge_reach_wh(
        self,
        k: int,
        batt_conf: dict,
        avail_k: np.ndarray,
        n_steps: int,
        start_wh: float,
        solar_power: np.ndarray | None = None,
    ) -> float:
        """
        Upper bound on the energy (Wh) battery k can hold after its first
        ``n_steps`` timesteps when it starts with ``start_wh`` stored.

        The rated, availability and derating limits all cap the terminal power,
        and the battery stores battery_charge_efficiency of it. So one step
        stores at most
        efficiency * charge_power_max * min(availability, derating) * time_step.

        The derating fraction follows the SoC a step starts at, so a battery
        that can start a step just below a threshold may charge faster than one
        charging flat out. The reach after each step is the best of the previous
        reach plus its own gain and every threshold between the lowest and the
        highest SoC the step can start at, plus the gain just below it.

        The lowest SoC falls each step by the discharge power limit divided by
        the discharge efficiency (the stored energy it takes) but never below
        soc_min, or below the start when that is under soc_min (the recovery
        constraints keep it there). Other discharge limits are ignored, so the
        result can over-estimate but never under-estimates: a target above it
        is out of reach. When ``solar_power`` is supplied, charging is also capped
        by the stored energy the PV forecast can provide in each step.
        """
        avail = np.asarray(avail_k[:n_steps], dtype=float)
        hours = np.broadcast_to(self._step_hours(), (self.num_timesteps,))[:n_steps]
        chg_dt = float(batt_conf["charge_power_max"][k]) * hours
        eff = float(batt_conf["eff_chg"][k])
        if solar_power is None:
            step_gain = chg_dt * avail * eff
        else:
            pv = np.maximum(np.asarray(solar_power[:n_steps], dtype=float), 0.0)
            step_gain = np.minimum(chg_dt * avail, pv * hours) * eff
        derating = batt_conf["charge_derating"][k]
        if not derating:
            return float(start_wh) + float(np.sum(step_gain))
        cap = float(batt_conf["cap"][k])
        step_drop = (
            float(batt_conf["discharge_power_max"][k])
            * hours
            * avail
            / float(batt_conf["eff_dis"][k])
        )
        low = reach = float(start_wh)
        floor_wh = min(low, float(batt_conf["soc_min"][k]) * cap)
        for gain_max, drop_max, power_dt in zip(step_gain, step_drop, chg_dt, strict=True):
            best = reach
            fraction = 1.0
            # Rows ascend by SoC (utils.check_batt_charge_derating).
            for soc_threshold, power_max in derating:
                threshold_wh = soc_threshold * cap
                if threshold_wh > reach:
                    break
                if threshold_wh > low:
                    best = max(best, threshold_wh + min(gain_max, power_dt * fraction * eff))
                fraction = power_max
            reach = max(best, reach + min(gain_max, power_dt * fraction * eff))
            low = max(low - drop_max, floor_wh)
        return reach

    def _no_grid_grouped_deferrable_loads(self) -> set[int]:
        """Return deferrable loads that consume a shared group power cap."""
        grouped_loads = set()
        for group in self.optim_conf.get("deferrable_load_groups") or []:
            if group.get("max_power") is None:
                continue
            for name in group.get("names") or []:
                kind, index = utils.parse_deferrable_group_member(name)
                if kind == "deferrable":
                    grouped_loads.add(index)
        return grouped_loads

    def _no_grid_sequence_load_options(
        self,
        def_start_timestep: list,
        def_end_timestep: list,
        def_avail_list: list | None,
    ) -> list[tuple[int, np.ndarray]]:
        """Return the feasible placements of mandatory sequence loads.

        Sequence loads are mandatory unless a max-cost setting makes an
        unstarted load optional. Their placement binaries are included in the
        PV recovery check so a pinned load cannot be mistaken for chargeable
        surplus.
        """
        result = []
        n = self.num_timesteps
        nominal_powers = self.optim_conf.get("nominal_power_of_deferrable_loads", [])
        max_costs = self.optim_conf.get("deferrable_load_max_cost") or []
        is_electric_loads = self.optim_conf.get("is_electric_load") or []
        grouped_loads = self._no_grid_grouped_deferrable_loads()
        for k, power in enumerate(nominal_powers):
            if not isinstance(power, list):
                continue
            if k < len(is_electric_loads) and not is_electric_loads[k] and k not in grouped_loads:
                continue
            running = bool(self.param_def_current_state[k].value)
            if not running and k < len(max_costs) and max_costs[k] > 0:
                continue
            options = self._sequence_placements(k, n)
            elapsed = int(self.param_current_operating_timesteps[k].value)
            sequence_length = min(max(0, len(power) - elapsed), n)
            start, end, _ = self.validate_def_timewindow(
                def_start_timestep[k],
                def_end_timestep[k],
                sequence_length,
                n,
                is_sequence=True,
            )
            raw_start, raw_end = def_start_timestep[k], def_end_timestep[k]
            configured = (raw_start > 0 or raw_end > 0) and raw_start <= raw_end
            effective_size = max(0, min(n, raw_end) - max(0, raw_start))
            allowed = np.zeros(n, dtype=bool)
            if end > start:
                allowed[start:end] = True
            elif not (configured and effective_size <= 0):
                allowed[:] = True
            availability = (
                np.asarray(def_avail_list[k], dtype=float)
                if def_avail_list is not None
                else np.ones(n)
            )
            feasible = [
                row
                for row in options
                if np.all(allowed[row > 0]) and np.all(availability[row > 0] >= 1.0)
            ]
            if feasible:
                result.append((k, np.asarray(feasible, dtype=float)))
        return result

    def _no_grid_scalar_load_requirements(
        self,
        def_total_hours: list | None,
        def_total_timestep: list | None,
        def_start_timestep: list,
        def_end_timestep: list,
        def_avail_list: list | None,
    ) -> list[tuple[int, float, np.ndarray, bool, float | None]] | None:
        """Return mandatory scalar-load energy and per-step power ceilings.

        Sequence profiles are handled by ``_no_grid_sequence_load_options``.
        A scalar load with an operating-time requirement is represented by a
        power vector whose energy must equal its remaining target. This lets
        the recovery check account for its consumption in the same load/PV
        balance, including a scalar load pinned to a single timestep. ``None``
        means a mandatory load has scheduling constraints that this auxiliary
        model cannot safely represent; the caller must not keep a recovery
        requirement based on a relaxed load schedule.
        """
        requirements = []
        n = self.num_timesteps
        nominal_powers = self.optim_conf.get("nominal_power_of_deferrable_loads", [])
        semi_cont_flags = self.optim_conf.get("treat_deferrable_load_as_semi_cont", [])
        single_constant_flags = self.optim_conf.get("set_deferrable_load_single_constant", [])
        max_costs = self.optim_conf.get("deferrable_load_max_cost") or []
        startup_penalties = self.optim_conf.get("set_deferrable_startup_penalty") or []
        max_startups = self.optim_conf.get("set_deferrable_max_startups") or []
        minimum_on_times = self.optim_conf.get("def_minimum_on_time") or []
        minimum_off_times = self.optim_conf.get("def_minimum_off_time") or []
        is_electric_loads = self.optim_conf.get("is_electric_load") or []
        grouped_loads = self._no_grid_grouped_deferrable_loads()
        min_powers = getattr(self, "_min_power_of_deferrable_loads", None)
        if min_powers is None:
            min_powers = self.optim_conf.get("minimum_power_of_deferrable_loads") or []
        configs = self.optim_conf.get("def_load_config") or []

        for group in self.optim_conf.get("deferrable_load_groups") or []:
            if group.get("mutual_exclusion") and any(
                utils.parse_deferrable_group_member(name)[0] == "deferrable"
                for name in group.get("names") or []
            ):
                # The recovery LP does not model the group's at-most-one-on
                # binaries. Let dispatch decide whether recovery can coexist.
                return None

        for k, nominal_power in enumerate(nominal_powers):
            if isinstance(nominal_power, list) or k >= len(self.param_current_operating_timesteps):
                continue
            load_config = configs[k] if k < len(configs) else {}
            if (
                "thermal_config" in load_config
                or "thermal_battery" in load_config
                or k in self.param_thermal
            ):
                if k >= len(is_electric_loads) or is_electric_loads[k] or k in grouped_loads:
                    return None
                continue
            if k < len(is_electric_loads) and not is_electric_loads[k] and k not in grouped_loads:
                continue
            running = bool(self.param_def_current_state[k].value)

            nominal_power = float(nominal_power)
            elapsed = int(self.param_current_operating_timesteps[k].value)
            semi_cont = bool(k < len(semi_cont_flags) and semi_cont_flags[k])
            has_requirement = False
            if def_total_timestep and k < len(def_total_timestep) and def_total_timestep[k] > 0:
                has_requirement = True
                required_steps = ceil(def_total_timestep[k])
                target_energy = nominal_power * required_steps * self.time_step
            elif def_total_hours and k < len(def_total_hours) and def_total_hours[k] > 0:
                has_requirement = True
                target_energy = nominal_power * float(def_total_hours[k])
                required_steps = self._required_steps_for_hours(k, def_total_hours[k])
            else:
                required_steps = 0
                target_energy = 0.0

            availability = (
                np.asarray(def_avail_list[k], dtype=float)
                if def_avail_list is not None
                else np.ones(n)
            )
            force_on_at_start = (
                k < len(self._def_current_power_affected)
                and self._def_current_power_affected[k]
                and (availability[0] >= 1.0 if semi_cont else availability[0] > 0.0)
            )
            pinned_power = None
            if (
                k < len(self.param_def_current_power_active)
                and self.param_def_current_power_active[k].value > 0.5
            ):
                candidate_pin = float(self.param_def_current_power[k].value)
                if candidate_pin <= nominal_power * availability[0] + 1e-6:
                    pinned_power = candidate_pin
            elif semi_cont and force_on_at_start:
                pinned_power = nominal_power

            # A max-cost load's operating target is conditional on the load being
            # scheduled. The dispatch may choose to leave it off, even when its
            # reported current state is on. Keep only power forced by current-power
            # input; a remaining minimum-on constraint makes this estimate
            # inconclusive below.
            if k < len(max_costs) and max_costs[k] > 0:
                if pinned_power is None:
                    has_requirement = False
                    required_steps = 0
                    target_energy = 0.0
                elif not semi_cont:
                    # A continuous max-cost load can satisfy the current power pin
                    # without being marked scheduled, so its remaining target is
                    # not mandatory in this auxiliary recovery model.
                    return None

            if has_requirement:
                required_steps = max(0, required_steps - elapsed)
                target_energy = max(
                    0.0,
                    target_energy - elapsed * nominal_power * self.time_step,
                )
                if required_steps <= 0 or target_energy <= 1e-6:
                    continue

                nominal_step_energy = nominal_power * self.time_step
                exact_full_steps = (
                    semi_cont
                    and nominal_step_energy > 0.0
                    and abs(
                        target_energy / nominal_step_energy
                        - round(target_energy / nominal_step_energy)
                    )
                    <= 1e-6
                )
                # The main model places one remainder step for fractional
                # semi-continuous targets. The per-step LP below would spread that
                # energy across slots, which can incorrectly leave recovery required.
                if semi_cont and not exact_full_steps:
                    return None
            pinned_energy_wh = None
            if pinned_power is not None and pinned_power > 0.0:
                pinned_energy_wh = pinned_power * self.time_step
                if has_requirement and pinned_energy_wh > target_energy + 1e-6:
                    return None
                if not has_requirement:
                    target_energy = pinned_energy_wh
            if not has_requirement and pinned_energy_wh is None:
                min_on_n = (
                    self._coerce_nonneg_timesteps(minimum_on_times[k], k, "def_minimum_on_time")
                    if k < len(minimum_on_times) and minimum_on_times[k] is not None
                    else 0
                )
                if running and min_on_n > 0:
                    return None
                continue
            if not has_requirement:
                exact_full_steps = semi_cont

            # These constraints can force a different or more restricted load
            # placement than the continuous allocation below. Do not retain a
            # recovery target based on a relaxed scalar-load schedule.
            min_power = float(min_powers[k] or 0.0) if k < len(min_powers) else 0.0
            if (
                (k < len(single_constant_flags) and single_constant_flags[k])
                or min_power > 0.0
                or (k < len(startup_penalties) and (startup_penalties[k] or 0) > 0.0)
                or (k < len(max_startups) and (max_startups[k] or 0) > 0)
                or (k < len(minimum_on_times) and (minimum_on_times[k] or 0) > 0)
                or (k < len(minimum_off_times) and (minimum_off_times[k] or 0) > 0)
            ):
                return None

            if has_requirement:
                start, end, _warning = self.validate_def_timewindow(
                    def_start_timestep[k],
                    def_end_timestep[k],
                    required_steps,
                    n,
                )
                raw_start, raw_end = def_start_timestep[k], def_end_timestep[k]
                configured = (raw_start > 0 or raw_end > 0) and raw_start <= raw_end
                effective_size = max(0, min(n, raw_end) - max(0, raw_start))
                if end <= start and configured and effective_size <= 0 and not force_on_at_start:
                    continue

                allowed = np.zeros(n, dtype=float)
                if end > start:
                    allowed[start:end] = 1.0
                elif not (configured and effective_size <= 0):
                    allowed[:] = 1.0
            else:
                allowed = np.zeros(n, dtype=float)

            if semi_cont:
                max_power = nominal_power * allowed * (availability >= 1.0)
            else:
                max_power = nominal_power * allowed * availability
            if force_on_at_start:
                allowed[0] = 1.0
                max_power[0] = nominal_power * (1.0 if semi_cont else availability[0])
            if pinned_energy_wh is not None:
                max_power[0] = pinned_power
            requirements.append(
                (k, float(target_energy), max_power, exact_full_steps, pinned_energy_wh)
            )

        return requirements

    def _joint_pv_recovery_shortfalls(
        self,
        low_batteries: list[int],
        low_gaps: dict[int, float],
        batt_conf: dict,
        soc_init: list[float],
        pv_power: np.ndarray,
        sequence_load_options: list[tuple[int, np.ndarray]] | None = None,
        battery_charge_power_limits: dict[int, np.ndarray] | None = None,
        battery_charge_group_limits: list[tuple[list[int], np.ndarray]] | None = None,
        shared_inverter_paths: list[tuple[dict, np.ndarray]] | None = None,
        scalar_load_requirements: list[tuple[int, float, np.ndarray, bool, float | None]]
        | None = None,
    ) -> np.ndarray | None:
        """Minimize recovery shortfalls under PV, load, and battery limits.

        Charge variables are input-side Wh per low battery and timestep. The
        model also checks whether grid import or a battery above its minimum can
        serve household load while PV charges the low batteries. Hybrid
        inverters apply their DC-to-AC conversion before the load is counted.
        SOC-dependent charge limits use the same step-start threshold logic as
        the main model.
        """
        from scipy.optimize import Bounds, LinearConstraint, linprog, milp
        from scipy.sparse import coo_matrix, vstack

        n_batteries = len(low_batteries)
        n_steps = self.num_timesteps
        solve_started = time.perf_counter()
        timeout = utils.bounded_solver_option(
            "lp_solver_timeout", self.optim_conf.get("lp_solver_timeout", 180), 180, self.logger
        )
        deadline = solve_started + float(timeout)

        def remaining_time() -> float:
            return max(0.01, deadline - time.perf_counter())

        sequence_load_options = sequence_load_options or []
        is_electric_loads = self.optim_conf.get("is_electric_load") or []

        def is_electric_deferrable_load(index: int) -> bool:
            return index >= len(is_electric_loads) or bool(is_electric_loads[index])

        exact_shared_inverter_bus = shared_inverter_paths is not None
        n_charge_vars = n_batteries * n_steps
        n_slack_vars = n_batteries
        slack_end = n_charge_vars + n_slack_vars
        low_derating_tables = [batt_conf["charge_derating"][k] or () for k in low_batteries]
        charge_bounds = []
        low_discharge_bounds = []

        for k in low_batteries:
            max_charge = float(batt_conf["charge_power_max"][k])
            charge_ceiling = np.asarray(self.param_batt_charge_ceiling[k].value, dtype=float)
            input_power_cap = np.minimum(max_charge, charge_ceiling)
            if battery_charge_power_limits is not None and k in battery_charge_power_limits:
                input_power_cap = np.minimum(
                    input_power_cap,
                    np.asarray(battery_charge_power_limits[k], dtype=float)[:n_steps],
                )
            charge_bounds.extend(
                (0.0, float(input_power_cap[t] * self.time_step)) for t in range(n_steps)
            )
            discharge_power_cap = float(self.param_battery_discharge_power_max[k].value)
            discharge_ceiling = np.asarray(self.param_batt_discharge_ceiling[k].value, dtype=float)
            low_discharge_bounds.extend(
                (
                    0.0,
                    float(min(discharge_power_cap, discharge_ceiling[t]) * self.time_step),
                )
                for t in range(n_steps)
            )

        # With one inverter, load supply belongs in the recovery allocation. A
        # battery below minimum cannot discharge during recovery, but another
        # battery above minimum can serve load while PV charges the first one.
        joint_ac_balance = self.n_inv == 1 and not self.plant_conf["inverter_is_hybrid"]
        joint_hybrid_balance = self.n_inv == 1 and self.plant_conf["inverter_is_hybrid"]
        joint_load_balance = joint_ac_balance or joint_hybrid_balance
        support_batteries = []
        support_power_caps = {}
        support_energy_caps = {}
        support_charge_power_caps = {}
        support_state_floors = {}
        if joint_load_balance or exact_shared_inverter_bus:
            low_battery_set = set(low_batteries)
            for k in range(self.n_batt):
                if k in low_battery_set:
                    continue
                cap = float(batt_conf["cap"][k])
                initial_energy = float(soc_init[k]) * cap
                minimum_energy = float(batt_conf["soc_min"][k]) * cap
                support_state_floors[k] = min(initial_energy, minimum_energy)
                max_charge = float(batt_conf["charge_power_max"][k])
                charge_ceiling = np.asarray(self.param_batt_charge_ceiling[k].value, dtype=float)
                charge_power_cap = np.minimum(max_charge, charge_ceiling)
                eff_dis = float(batt_conf["eff_dis"][k])
                max_discharge = float(self.param_battery_discharge_power_max[k].value)
                discharge_ceiling = np.asarray(
                    self.param_batt_discharge_ceiling[k].value, dtype=float
                )
                power_cap = np.minimum(max_discharge, discharge_ceiling)
                energy_cap = eff_dis * float(self.param_batt_discharge_energy_max[k].value)
                if (energy_cap > 1e-6 and np.any(power_cap > 1e-6)) or np.any(
                    charge_power_cap > 1e-6
                ):
                    support_batteries.append(k)
                    support_power_caps[k] = power_cap
                    support_energy_caps[k] = energy_cap
                    support_charge_power_caps[k] = charge_power_cap

        # The dispatch model makes high-SOC recovery a one-way transition: once
        # a battery that started above its maximum reaches that maximum, it may
        # not charge above it again. This static auxiliary model cannot represent
        # that state-dependent ceiling, so defer to dispatch while the hard
        # recovery requirement is active instead of retaining an optimistic
        # support-battery path.
        if any(
            soc_init[k] > batt_conf["soc_max"][k] + 1e-6
            and self.param_soc_high_required[k].value > 0.5
            for k in support_batteries
        ):
            return None

        low_discharge_start = n_charge_vars + n_slack_vars
        n_low_discharge_vars = n_batteries * n_steps
        support_start = low_discharge_start + n_low_discharge_vars
        n_support_vars = len(support_batteries) * n_steps
        support_charge_start = support_start + n_support_vars
        n_support_charge_vars = len(support_batteries) * n_steps
        grid_start = support_charge_start + n_support_charge_vars
        n_grid_vars = n_steps if joint_load_balance or exact_shared_inverter_bus else 0
        inverter_start = grid_start + n_grid_vars
        n_inverter_vars = n_steps if joint_hybrid_balance else 0
        inverter_ac_start = inverter_start + n_inverter_vars
        n_inverter_ac_vars = n_steps if joint_hybrid_balance else 0
        inverter_curve = None
        if joint_hybrid_balance:
            inverter_curve = self._inverter_power_curve("inverter_power_curve_dc_ac", "dc_ac")
        n_curve_segments = max(0, len(inverter_curve[0]) - 1) if inverter_curve else 0
        inverter_curve_u_start = inverter_ac_start + n_inverter_ac_vars
        n_inverter_curve_u_vars = n_curve_segments * n_steps
        inverter_curve_binary_start = inverter_curve_u_start + n_inverter_curve_u_vars
        n_inverter_curve_binary_vars = max(0, n_curve_segments - 1) * n_steps
        shared_output_start = inverter_curve_binary_start + n_inverter_curve_binary_vars
        n_shared_output_vars = (
            len(shared_inverter_paths) * n_steps if exact_shared_inverter_bus else 0
        )
        shared_direct_start = shared_output_start + n_shared_output_vars
        n_shared_direct_vars = self.n_batt * n_steps if exact_shared_inverter_bus else 0
        shared_gate_inverters = (
            [
                i
                for i, (spec, _pv) in enumerate(shared_inverter_paths)
                if spec["batteries"] and spec["cap_in"] > 0 and spec["cap_out"] > 0
            ]
            if exact_shared_inverter_bus
            else []
        )
        shared_gate_start = shared_direct_start + n_shared_direct_vars
        n_shared_gate_vars = len(shared_gate_inverters) * n_steps
        shared_gate_offsets = {
            inverter_index: position * n_steps
            for position, inverter_index in enumerate(shared_gate_inverters)
        }
        shared_curve_layout = {}
        shared_curve_u_offset = 0
        shared_curve_binary_offset = 0
        for inverter_index, (spec, _pv) in enumerate(shared_inverter_paths or []):
            curve = spec["curve_ac_dc"] if exact_shared_inverter_bus else None
            if curve is None:
                continue
            n_segments = len(curve[0]) - 1
            shared_curve_layout[inverter_index] = {
                "n_segments": n_segments,
                "u_offset": shared_curve_u_offset,
                "binary_offset": shared_curve_binary_offset,
            }
            shared_curve_u_offset += n_segments * n_steps
            shared_curve_binary_offset += max(0, n_segments - 1) * n_steps
        shared_curve_u_start = shared_gate_start + n_shared_gate_vars
        n_shared_curve_u_vars = shared_curve_u_offset
        shared_curve_binary_start = shared_curve_u_start + n_shared_curve_u_vars
        n_shared_curve_binary_vars = shared_curve_binary_offset
        shared_dc_curve_layout = {}
        shared_dc_curve_u_offset = 0
        shared_dc_curve_binary_offset = 0
        for inverter_index, (spec, _pv) in enumerate(shared_inverter_paths or []):
            curve = spec["curve_dc_ac"] if exact_shared_inverter_bus else None
            if curve is None:
                continue
            n_segments = len(curve[0]) - 1
            shared_dc_curve_layout[inverter_index] = {
                "n_segments": n_segments,
                "u_offset": shared_dc_curve_u_offset,
                "binary_offset": shared_dc_curve_binary_offset,
            }
            shared_dc_curve_u_offset += n_segments * n_steps
            shared_dc_curve_binary_offset += max(0, n_segments - 1) * n_steps
        shared_dc_curve_u_start = shared_curve_binary_start + n_shared_curve_binary_vars
        n_shared_dc_curve_u_vars = shared_dc_curve_u_offset
        shared_dc_curve_binary_start = shared_dc_curve_u_start + n_shared_dc_curve_u_vars
        n_shared_dc_curve_binary_vars = shared_dc_curve_binary_offset
        scalar_load_requirements = scalar_load_requirements or []
        scalar_load_start = shared_dc_curve_binary_start + n_shared_dc_curve_binary_vars
        n_scalar_load_vars = len(scalar_load_requirements) * n_steps
        scalar_load_binary_loads = [
            i
            for i, (_k, _energy, _power, exact_full_steps, _pin_wh) in enumerate(
                scalar_load_requirements
            )
            if exact_full_steps
        ]
        scalar_load_binary_start = scalar_load_start + n_scalar_load_vars
        scalar_load_binary_offsets = {
            load_index: position * n_steps
            for position, load_index in enumerate(scalar_load_binary_loads)
        }
        n_scalar_load_binary_vars = len(scalar_load_binary_loads) * n_steps
        scalar_load_offsets = {
            load_index: scalar_load_start + position * n_steps
            for position, (load_index, *_rest) in enumerate(scalar_load_requirements)
        }
        sequence_start = scalar_load_binary_start + n_scalar_load_binary_vars
        sequence_var_indices = {}
        next_sequence_var = sequence_start
        for load_index, options in sequence_load_options:
            if len(options) > 1:
                sequence_var_indices[load_index] = list(
                    range(next_sequence_var, next_sequence_var + len(options))
                )
                next_sequence_var += len(options)
        state_start = next_sequence_var
        n_state_vars = n_batteries * (n_steps + 1)
        support_state_start = state_start + n_state_vars
        n_support_state_vars = len(support_batteries) * (n_steps + 1)
        low_recovered_start = support_state_start + n_support_state_vars
        n_low_recovered_vars = n_batteries * n_steps
        low_direction_start = low_recovered_start + n_low_recovered_vars
        n_low_direction_vars = n_batteries * n_steps
        indicator_start = low_direction_start + n_low_direction_vars
        n_base_vars = indicator_start
        support_discharge_bounds = [
            (0.0, float(support_power_caps[k][t] * self.time_step))
            for k in support_batteries
            for t in range(n_steps)
        ]
        support_charge_bounds = [
            (0.0, float(support_charge_power_caps[k][t] * self.time_step))
            for k in support_batteries
            for t in range(n_steps)
        ]
        derating_tables = low_derating_tables + [
            batt_conf["charge_derating"][k] or () for k in support_batteries
        ]
        has_derating = any(derating_tables)

        pv_available = np.maximum(np.asarray(pv_power[:n_steps], dtype=float), 0.0)
        load_power = np.maximum(np.asarray(self.param_load_forecast.value, dtype=float), 0.0)
        fixed_sequence_load = np.zeros(n_steps)
        for load_index, options in sequence_load_options:
            if is_electric_deferrable_load(load_index) and len(options) == 1:
                fixed_sequence_load += options[0]
        grid_import_limit = np.zeros(n_steps)
        inverter_dc_efficiency = 1.0
        inverter_dc_power_cap = 0.0
        if joint_load_balance or exact_shared_inverter_bus:
            grid_import_limit = self._prepare_power_limit_array(
                self.plant_conf.get("maximum_power_from_grid", 9000),
                "maximum_power_from_grid",
                n_steps,
            )
        if joint_hybrid_balance:
            output_cap, _ = self._hybrid_inverter_ac_caps()
            if inverter_curve is None:
                inverter_dc_efficiency = float(
                    self.plant_conf.get("inverter_efficiency_dc_ac", 1.0)
                )
                inverter_dc_power_cap = (
                    output_cap / inverter_dc_efficiency if inverter_dc_efficiency > 0 else 0.0
                )
            else:
                inverter_dc_power_cap = float(inverter_curve[1][-1])

        n_indicators = sum(len(table) * n_steps for table in derating_tables)
        n_vars = n_base_vars + n_indicators
        row_indices = []
        col_indices = []
        values = []
        row_upper = []

        def add_row(coefficients: dict[int, float], upper: float) -> None:
            row = len(row_upper)
            for col, value in coefficients.items():
                if value:
                    row_indices.append(row)
                    col_indices.append(col)
                    values.append(value)
            row_upper.append(upper)

        def add_equality(coefficients: dict[int, float], value: float) -> None:
            add_row(coefficients, value)
            add_row({col: -coef for col, coef in coefficients.items()}, -value)

        battery_charge_offsets = {k: i * n_steps for i, k in enumerate(low_batteries)}
        battery_charge_offsets.update(
            {k: support_charge_start + j * n_steps for j, k in enumerate(support_batteries)}
        )

        for load_index, (_k, energy_wh, max_power, exact_full_steps, pinned_energy_wh) in enumerate(
            scalar_load_requirements
        ):
            load_offset = scalar_load_start + load_index * n_steps
            add_equality(
                {load_offset + t: 1.0 for t in range(n_steps)},
                float(energy_wh),
            )
            if pinned_energy_wh is not None:
                add_equality({load_offset: 1.0}, float(pinned_energy_wh))
            if exact_full_steps:
                binary_offset = scalar_load_binary_start + scalar_load_binary_offsets[load_index]
                for t in range(n_steps):
                    load_cap_wh = float(max_power[t] * self.time_step)
                    load_var = load_offset + t
                    binary_var = binary_offset + t
                    add_row({load_var: 1.0, binary_var: -load_cap_wh}, 0.0)
                    add_row({load_var: -1.0, binary_var: load_cap_wh}, 0.0)

        # Shared PV input limit and each battery's stored-energy requirement.
        for t in range(n_steps):
            pv_row = {i * n_steps + t: 1.0 for i in range(n_batteries)}
            for j in range(len(support_batteries)):
                pv_row[support_charge_start + j * n_steps + t] = 1.0
            if not joint_load_balance and not exact_shared_inverter_bus:
                for load_index, options in sequence_load_options:
                    if not is_electric_deferrable_load(load_index):
                        continue
                    indices = sequence_var_indices.get(load_index)
                    if indices is not None:
                        for index, option in zip(indices, options, strict=True):
                            pv_row[index] = float(option[t] * self.time_step)
                for load_index, (deferrable_index, *_rest) in enumerate(scalar_load_requirements):
                    if is_electric_deferrable_load(deferrable_index):
                        pv_row[scalar_load_start + load_index * n_steps + t] = 1.0
            add_row(
                pv_row,
                float(
                    (
                        pv_available[t]
                        if joint_load_balance or exact_shared_inverter_bus
                        else pv_available[t] - fixed_sequence_load[t]
                    )
                    * self.time_step
                ),
            )
        for batteries, power_limit in battery_charge_group_limits or []:
            battery_indices = [low_batteries.index(k) for k in batteries if k in low_batteries]
            for t in range(n_steps):
                add_row(
                    {i * n_steps + t: 1.0 for i in battery_indices},
                    float(power_limit[t] * self.time_step),
                )
        for i, k in enumerate(low_batteries):
            eff = float(batt_conf["eff_chg"][k])
            coefficients = {i * n_steps + t: -eff for t in range(n_steps)}
            eff_dis = float(batt_conf["eff_dis"][k])
            for t in range(n_steps):
                coefficients[low_discharge_start + i * n_steps + t] = 1.0 / eff_dis
            coefficients[n_charge_vars + i] = -1.0
            add_row(coefficients, -float(low_gaps[k]))

        # Track each low battery's stored energy through the horizon. The
        # recurrence keeps SOC threshold rows linear in horizon length instead
        # of rebuilding a dense prefix sum for every timestep.
        for i, k in enumerate(low_batteries):
            state_offset = state_start + i * (n_steps + 1)
            eff = float(batt_conf["eff_chg"][k])
            eff_dis = float(batt_conf["eff_dis"][k])
            cap = float(batt_conf["cap"][k])
            minimum_energy = float(batt_conf["soc_min"][k]) * cap
            recovery_margin = max(cap * 1e-6, 1e-3)
            init_wh = float(soc_init[k]) * cap
            low_recovery_m = max(minimum_energy - init_wh, 0.0)
            high_recovery_m = max(cap - minimum_energy + recovery_margin, 0.0)
            add_equality({state_offset: 1.0}, float(soc_init[k]) * float(batt_conf["cap"][k]))
            for t in range(n_steps):
                charge_var = i * n_steps + t
                discharge_var = low_discharge_start + i * n_steps + t
                direction_var = low_direction_start + i * n_steps + t
                recovered_var = low_recovered_start + i * n_steps + t
                # Match the main battery direction binary: a battery cannot charge
                # and discharge in the same timestep.
                add_row(
                    {charge_var: 1.0, direction_var: float(charge_bounds[charge_var][1])},
                    float(charge_bounds[charge_var][1]),
                )
                add_row(
                    {
                        discharge_var: 1.0,
                        direction_var: -float(low_discharge_bounds[i * n_steps + t][1]),
                    },
                    0.0,
                )
                add_equality(
                    {
                        state_offset + t + 1: 1.0,
                        state_offset + t: -1.0,
                        charge_var: -eff,
                        discharge_var: 1.0 / eff_dis,
                    },
                    0.0,
                )
                # Recovery is a one-way transition at the battery's minimum SOC.
                # Discharge can resume only in the step after the trajectory has
                # reached that floor, matching soc_low_recovered in the main model.
                add_row(
                    {
                        state_offset + t + 1: -1.0,
                        recovered_var: low_recovery_m,
                    },
                    -minimum_energy + low_recovery_m,
                )
                add_row(
                    {
                        state_offset + t + 1: 1.0,
                        recovered_var: -high_recovery_m,
                    },
                    minimum_energy - recovery_margin,
                )
                if t == 0:
                    add_row({discharge_var: 1.0}, 0.0)
                else:
                    add_row(
                        {
                            discharge_var: 1.0,
                            low_recovered_start + i * n_steps + t - 1: -float(
                                low_discharge_bounds[i * n_steps + t][1]
                            ),
                        },
                        0.0,
                    )
                    add_row(
                        {
                            low_recovered_start + i * n_steps + t - 1: 1.0,
                            recovered_var: -1.0,
                        },
                        0.0,
                    )

        # Healthy batteries can take an earlier PV surplus and discharge it to
        # the household in a later step. Track their stored energy as well as
        # their discharge, so neither the initial SOC nor a later hard target
        # is mistaken for freely available load support.
        for j, k in enumerate(support_batteries):
            state_offset = support_state_start + j * (n_steps + 1)
            eff_chg = float(batt_conf["eff_chg"][k])
            eff_dis = float(batt_conf["eff_dis"][k])
            add_equality({state_offset: 1.0}, float(soc_init[k]) * float(batt_conf["cap"][k]))
            for t in range(n_steps):
                add_equality(
                    {
                        state_offset + t + 1: 1.0,
                        state_offset + t: -1.0,
                        support_charge_start + j * n_steps + t: -eff_chg,
                        support_start + j * n_steps + t: 1.0 / eff_dis,
                    },
                    0.0,
                )
                floor = float(self.param_soc_target_floor[k].value[t])
                if floor > 0.0:
                    add_row({state_offset + t + 1: -1.0}, -floor)
                add_row(
                    {state_offset + t + 1: -1.0},
                    -support_state_floors[k],
                )
        # The same hard target floor applies to a battery recovering from below
        # minimum. It may be higher than the recovery minimum.
        for i, k in enumerate(low_batteries):
            state_offset = state_start + i * (n_steps + 1)
            for t in range(n_steps):
                floor = float(self.param_soc_target_floor[k].value[t])
                if floor > 0.0:
                    add_row({state_offset + t + 1: -1.0}, -floor)

        # Mandatory sequence choices are exact one-of-placement decisions.
        for load_index, _options in sequence_load_options:
            indices = sequence_var_indices.get(load_index)
            if indices is not None:
                add_row(dict.fromkeys(indices, 1.0), 1.0)
                add_row(dict.fromkeys(indices, -1.0), -1.0)

        # Above-minimum batteries can discharge to serve household load, subject
        # to their power availability and aggregate stored-energy budgets.
        for j, k in enumerate(support_batteries):
            add_row(
                {support_start + j * n_steps + t: 1.0 for t in range(n_steps)},
                support_energy_caps[k],
            )
        for i, k in enumerate(low_batteries):
            discharge_energy_cap = float(batt_conf["eff_dis"][k]) * float(
                self.param_batt_discharge_energy_max[k].value
            )
            add_row(
                {low_discharge_start + i * n_steps + t: 1.0 for t in range(n_steps)},
                discharge_energy_cap,
            )

        if joint_ac_balance:
            for t in range(n_steps):
                coefficients = {i * n_steps + t: 1.0 for i in range(n_batteries)}
                for i in range(n_batteries):
                    coefficients[low_discharge_start + i * n_steps + t] = -1.0
                for j in range(len(support_batteries)):
                    coefficients[support_charge_start + j * n_steps + t] = 1.0
                for load_index, options in sequence_load_options:
                    if not is_electric_deferrable_load(load_index):
                        continue
                    indices = sequence_var_indices.get(load_index)
                    if indices is not None:
                        for index, option in zip(indices, options, strict=True):
                            coefficients[index] = float(option[t] * self.time_step)
                for load_index, (deferrable_index, *_rest) in enumerate(scalar_load_requirements):
                    if is_electric_deferrable_load(deferrable_index):
                        coefficients[scalar_load_start + load_index * n_steps + t] = 1.0
                for j in range(len(support_batteries)):
                    coefficients[support_start + j * n_steps + t] = -1.0
                coefficients[grid_start + t] = -1.0
                add_row(
                    coefficients,
                    float(
                        (pv_available[t] - load_power[t] - fixed_sequence_load[t]) * self.time_step
                    ),
                )
        elif joint_hybrid_balance:
            for t in range(n_steps):
                # DC bus: PV and battery discharge supply charge plus inverter input.
                dc_balance = {i * n_steps + t: 1.0 for i in range(n_batteries)}
                for i in range(n_batteries):
                    dc_balance[low_discharge_start + i * n_steps + t] = -1.0
                for j in range(len(support_batteries)):
                    dc_balance[support_start + j * n_steps + t] = -1.0
                    dc_balance[support_charge_start + j * n_steps + t] = 1.0
                dc_balance[inverter_start + t] = 1.0
                add_row(dc_balance, float(pv_available[t] * self.time_step))
                # AC bus: inverter output and grid import supply household load.
                add_row(
                    {
                        **{grid_start + t: -1.0, inverter_ac_start + t: -1.0},
                        **{
                            index: float(option[t] * self.time_step)
                            for load_index, options in sequence_load_options
                            if is_electric_deferrable_load(load_index)
                            for indices in [sequence_var_indices.get(load_index)]
                            if indices is not None
                            for index, option in zip(indices, options, strict=True)
                        },
                        **{
                            scalar_load_start + load_index * n_steps + t: 1.0
                            for load_index, (deferrable_index, *_rest) in enumerate(
                                scalar_load_requirements
                            )
                            if is_electric_deferrable_load(deferrable_index)
                        },
                    },
                    -float((load_power[t] + fixed_sequence_load[t]) * self.time_step),
                )

            if inverter_curve is None:
                for t in range(n_steps):
                    add_equality(
                        {
                            inverter_ac_start + t: 1.0,
                            inverter_start + t: -inverter_dc_efficiency,
                        },
                        0.0,
                    )
            else:
                ac_points, dc_points = inverter_curve
                segment_ac = np.diff(ac_points) * self.time_step
                segment_dc = np.diff(dc_points) * self.time_step
                for t in range(n_steps):
                    dc_row = {inverter_start + t: 1.0}
                    ac_row = {inverter_ac_start + t: 1.0}
                    for segment in range(n_curve_segments):
                        u_index = inverter_curve_u_start + segment * n_steps + t
                        dc_row[u_index] = -float(segment_dc[segment])
                        ac_row[u_index] = -float(segment_ac[segment])
                    add_equality(dc_row, 0.0)
                    add_equality(ac_row, 0.0)
                    for segment in range(n_curve_segments - 1):
                        binary_index = inverter_curve_binary_start + segment * n_steps + t
                        current_u = inverter_curve_u_start + segment * n_steps + t
                        next_u = inverter_curve_u_start + (segment + 1) * n_steps + t
                        add_row({next_u: 1.0, binary_index: -1.0}, 0.0)
                        add_row({binary_index: 1.0, current_u: -1.0}, 0.0)

        elif exact_shared_inverter_bus:
            for t in range(n_steps):
                ac_output_row = {}
                ac_load_row = {grid_start + t: -1.0}
                for load_index, (deferrable_index, *_rest) in enumerate(scalar_load_requirements):
                    if is_electric_deferrable_load(deferrable_index):
                        ac_load_row[scalar_load_start + load_index * n_steps + t] = 1.0
                for load_index, options in sequence_load_options:
                    if not is_electric_deferrable_load(load_index):
                        continue
                    indices = sequence_var_indices.get(load_index)
                    if indices is not None:
                        for index, option in zip(indices, options, strict=True):
                            ac_load_row[index] = float(option[t] * self.time_step)
                fixed_load_wh = float((load_power[t] + fixed_sequence_load[t]) * self.time_step)

                for inverter_index, (spec, pv) in enumerate(shared_inverter_paths):
                    output_var = shared_output_start + inverter_index * n_steps + t
                    ac_output_row[output_var] = -1.0
                    output_curve = spec["curve_dc_ac"]
                    curved_dc_source = output_curve is not None
                    dc_ac_eff = float(spec["eff_dc_ac"])
                    dc_source_row = (
                        {}
                        if curved_dc_source
                        else {output_var: (1.0 / dc_ac_eff if dc_ac_eff > 0 else 0.0)}
                    )
                    if not curved_dc_source and dc_ac_eff <= 0:
                        add_row({output_var: 1.0}, 0.0)

                    local_direct = []
                    ac_input_row = {}
                    charger_dc_row = {}
                    for k in spec["batteries"]:
                        charge_offset = battery_charge_offsets.get(k)
                        direct_var = shared_direct_start + k * n_steps + t
                        can_charge_direct = (
                            charge_offset is not None
                            and spec["shape"] == "hybrid"
                            and spec["has_pv"]
                        )
                        if can_charge_direct:
                            add_row(
                                {
                                    direct_var: 1.0,
                                    charge_offset + t: -1.0,
                                },
                                0.0,
                            )
                            local_direct.append(direct_var)
                        else:
                            add_row({direct_var: 1.0}, 0.0)

                        if charge_offset is not None:
                            charge_var = charge_offset + t
                            if spec["curve_ac_dc"] is None:
                                eff_ac_dc = float(spec["eff_ac_dc"])
                                if eff_ac_dc > 0:
                                    ac_input_row[charge_var] = 1.0 / eff_ac_dc
                                    ac_input_row[direct_var] = -1.0 / eff_ac_dc
                                else:
                                    add_row(
                                        {charge_var: 1.0, direct_var: -1.0},
                                        0.0,
                                    )
                            else:
                                charger_dc_row[charge_var] = 1.0
                                charger_dc_row[direct_var] = -1.0

                        low_index = low_batteries.index(k) if k in low_batteries else None
                        support_index = (
                            support_batteries.index(k) if k in support_batteries else None
                        )
                        if low_index is not None:
                            dc_source_row[low_discharge_start + low_index * n_steps + t] = -1.0
                        if support_index is not None:
                            dc_source_row[support_start + support_index * n_steps + t] = -1.0

                    for direct_var in local_direct:
                        dc_source_row[direct_var] = 1.0

                    if curved_dc_source:
                        layout = shared_dc_curve_layout[inverter_index]
                        ac_points, dc_points = output_curve
                        ac_widths = np.diff(ac_points) * self.time_step
                        dc_widths = np.diff(dc_points) * self.time_step
                        curve_u_indices = []
                        output_curve_row = {output_var: 1.0}
                        for segment in range(layout["n_segments"]):
                            u_index = (
                                shared_dc_curve_u_start + layout["u_offset"] + segment * n_steps + t
                            )
                            curve_u_indices.append(u_index)
                            dc_source_row[u_index] = float(dc_widths[segment])
                            output_curve_row[u_index] = -float(ac_widths[segment])
                        add_equality(output_curve_row, 0.0)
                        if inverter_index in shared_gate_offsets and curve_u_indices:
                            gate_var = shared_gate_start + shared_gate_offsets[inverter_index] + t
                            add_row({curve_u_indices[0]: 1.0, gate_var: -1.0}, 0.0)
                        for segment in range(layout["n_segments"] - 1):
                            binary_index = (
                                shared_dc_curve_binary_start
                                + layout["binary_offset"]
                                + segment * n_steps
                                + t
                            )
                            add_row(
                                {curve_u_indices[segment + 1]: 1.0, binary_index: -1.0},
                                0.0,
                            )
                            add_row(
                                {binary_index: 1.0, curve_u_indices[segment]: -1.0},
                                0.0,
                            )

                    charger_curve = spec["curve_ac_dc"]
                    if charger_curve is not None:
                        layout = shared_curve_layout[inverter_index]
                        ac_points, dc_points = charger_curve
                        ac_widths = np.diff(ac_points) * self.time_step
                        dc_widths = np.diff(dc_points) * self.time_step
                        curve_u_indices = []
                        for segment in range(layout["n_segments"]):
                            u_index = (
                                shared_curve_u_start + layout["u_offset"] + segment * n_steps + t
                            )
                            curve_u_indices.append(u_index)
                            charger_dc_row[u_index] = -float(dc_widths[segment])
                            ac_input_row[u_index] = float(ac_widths[segment])
                        add_equality(charger_dc_row, 0.0)
                        if inverter_index in shared_gate_offsets:
                            gate_var = shared_gate_start + shared_gate_offsets[inverter_index] + t
                            if curve_u_indices:
                                add_row(
                                    {curve_u_indices[0]: 1.0, gate_var: 1.0},
                                    1.0,
                                )
                        for segment in range(layout["n_segments"] - 1):
                            binary_index = (
                                shared_curve_binary_start
                                + layout["binary_offset"]
                                + segment * n_steps
                                + t
                            )
                            add_row(
                                {curve_u_indices[segment + 1]: 1.0, binary_index: -1.0},
                                0.0,
                            )
                            add_row(
                                {binary_index: 1.0, curve_u_indices[segment]: -1.0},
                                0.0,
                            )

                    pv_wh = float(max(pv[t], 0.0) * self.time_step)
                    add_row(dc_source_row, pv_wh)

                    cap_in_wh = float(spec["cap_in"] * self.time_step)
                    if spec["curve_ac_dc"] is None and spec["eff_ac_dc"] <= 0:
                        add_row(ac_input_row, 0.0)
                    elif inverter_index in shared_gate_offsets:
                        gate_var = shared_gate_start + shared_gate_offsets[inverter_index] + t
                        gated_ac_input_row = dict(ac_input_row)
                        gated_ac_input_row[gate_var] = cap_in_wh
                        add_row(gated_ac_input_row, cap_in_wh)
                        add_row(
                            {
                                output_var: 1.0,
                                gate_var: -float(spec["cap_out"] * self.time_step),
                            },
                            0.0,
                        )
                    else:
                        add_row(ac_input_row, cap_in_wh)

                    for var, coefficient in ac_input_row.items():
                        ac_load_row[var] = ac_load_row.get(var, 0.0) + coefficient

                ac_load_row.update(ac_output_row)
                add_row(ac_load_row, -fixed_load_wh)

        # A shared deferrable-load group can also cap battery charge power.
        # Include both battery terms and any mandatory sequence load that is
        # scheduled by this recovery feasibility model.
        for group in self.optim_conf.get("deferrable_load_groups") or []:
            max_power = group.get("max_power")
            if max_power is None:
                continue
            limits = np.asarray(max_power, dtype=float).ravel()
            if limits.size == 1:
                limits = np.full(n_steps, limits[0])
            elif limits.size >= n_steps:
                limits = limits[:n_steps]
            else:
                continue
            weights = group.get("weights") or {}
            members = [utils.parse_deferrable_group_member(name) for name in group["names"]]
            fixed_group_load = np.zeros(n_steps)
            for name, (kind, index) in zip(group["names"], members, strict=True):
                if kind == "deferrable":
                    weight = float(weights.get(name, 1))
                    for load_index, options in sequence_load_options:
                        if load_index != index:
                            continue
                        if len(options) == 1:
                            fixed_group_load += weight * options[0]
            for t in range(n_steps):
                coefficients = {}
                for name, (kind, index) in zip(group["names"], members, strict=True):
                    battery_weight = weights.get(name) or {}
                    if kind == "battery":
                        charge_weight = float(battery_weight.get("charge", 1))
                        discharge_weight = float(battery_weight.get("discharge", 0))
                        if index in low_batteries:
                            low_index = low_batteries.index(index)
                            coefficients[low_index * n_steps + t] = charge_weight
                            coefficients[low_discharge_start + low_index * n_steps + t] = (
                                discharge_weight
                            )
                        if index in support_batteries:
                            support_index = support_batteries.index(index)
                            coefficients[support_start + support_index * n_steps + t] = (
                                discharge_weight
                            )
                            coefficients[support_charge_start + support_index * n_steps + t] = (
                                charge_weight
                            )
                    elif kind == "deferrable" and index in scalar_load_offsets:
                        coefficients[scalar_load_offsets[index] + t] = float(weights.get(name, 1))
                    elif index in sequence_var_indices:
                        weight = float(weights.get(name, 1))
                        options = next(opts for li, opts in sequence_load_options if li == index)
                        for var_index, option in zip(
                            sequence_var_indices[index], options, strict=True
                        ):
                            coefficients[var_index] = weight * float(option[t] * self.time_step)
                if np.isfinite(limits[t]):
                    add_row(
                        coefficients,
                        float((limits[t] - fixed_group_load[t]) * self.time_step),
                    )

        if self.optim_conf.get("set_battery_dynamic", False):
            for i, k in enumerate(low_batteries):
                max_charge = float(batt_conf["charge_power_max"][k])
                max_discharge = float(self.param_battery_discharge_power_max[k].value)
                ramp_up = self.time_step * self.optim_conf["battery_dynamic_max"] * max_charge
                ramp_down = self.time_step * self.optim_conf["battery_dynamic_min"] * max_charge
                for t in range(n_steps - 1):
                    current = i * n_steps + t
                    next_step = current + 1
                    add_row(
                        {current: 1.0, next_step: -1.0},
                        ramp_up * self.time_step,
                    )
                    add_row(
                        {next_step: 1.0, current: -1.0},
                        -ramp_down * self.time_step,
                    )
                discharge_ramp_up = (
                    self.time_step
                    * self.optim_conf["battery_dynamic_max"]
                    * max_discharge
                    * self.time_step
                )
                discharge_ramp_down = (
                    self.time_step
                    * self.optim_conf["battery_dynamic_min"]
                    * max_discharge
                    * self.time_step
                )
                for t in range(1, n_steps):
                    current = low_discharge_start + i * n_steps + t
                    previous = current - 1
                    add_row({current: 1.0, previous: -1.0}, discharge_ramp_up)
                    add_row({current: -1.0, previous: 1.0}, -discharge_ramp_down)
            for j, k in enumerate(support_batteries):
                max_discharge = float(self.param_battery_discharge_power_max[k].value)
                max_charge = float(batt_conf["charge_power_max"][k])
                ramp_up = (
                    self.time_step
                    * self.optim_conf["battery_dynamic_max"]
                    * max_discharge
                    * self.time_step
                )
                ramp_down = (
                    self.time_step
                    * self.optim_conf["battery_dynamic_min"]
                    * max_discharge
                    * self.time_step
                )
                for t in range(1, n_steps):
                    current = support_start + j * n_steps + t
                    previous = current - 1
                    add_row({current: 1.0, previous: -1.0}, ramp_up)
                    add_row({current: -1.0, previous: 1.0}, -ramp_down)
                charge_ramp_up = (
                    self.time_step
                    * self.optim_conf["battery_dynamic_max"]
                    * max_charge
                    * self.time_step
                )
                charge_ramp_down = (
                    self.time_step
                    * self.optim_conf["battery_dynamic_min"]
                    * max_charge
                    * self.time_step
                )
                for t in range(n_steps - 1):
                    current = support_charge_start + j * n_steps + t
                    next_step = current + 1
                    add_row({current: 1.0, next_step: -1.0}, charge_ramp_up)
                    add_row({next_step: 1.0, current: -1.0}, -charge_ramp_down)

        # SOC derating uses the actual battery SOC at the start of every step.
        next_indicator = indicator_start
        tracked_charges = [
            (k, i * n_steps, state_start + i * (n_steps + 1), low_derating_tables[i])
            for i, k in enumerate(low_batteries)
        ] + [
            (
                k,
                support_charge_start + j * n_steps,
                support_state_start + j * (n_steps + 1),
                derating_tables[len(low_batteries) + j],
            )
            for j, k in enumerate(support_batteries)
        ]
        for k, charge_offset, state_offset, table in tracked_charges:
            cap = float(batt_conf["cap"][k])
            max_charge = float(batt_conf["charge_power_max"][k])
            table_start = next_indicator
            recovery_margin = max(cap * 1e-6, 1e-3)
            for t in range(n_steps):
                charge_var = charge_offset + t
                input_cap = max_charge * self.time_step
                coefficients = {charge_var: 1.0}
                previous_fraction = 1.0
                for threshold_index, (_threshold, power_fraction) in enumerate(table):
                    indicator = table_start + threshold_index * n_steps + t
                    coefficients[indicator] = (
                        max_charge * self.time_step * (previous_fraction - float(power_fraction))
                    )
                    previous_fraction = float(power_fraction)
                add_row(coefficients, input_cap)

                for threshold_index, (threshold, _power_fraction) in enumerate(table):
                    indicator = table_start + threshold_index * n_steps + t
                    threshold_wh = float(threshold) * cap
                    state = state_offset + t
                    add_row({state: -1.0, indicator: cap}, -threshold_wh + cap)
                    add_row({state: 1.0, indicator: -cap}, threshold_wh - recovery_margin)
            next_indicator += len(table) * n_steps

        matrix = coo_matrix(
            (values, (row_indices, col_indices)), shape=(len(row_upper), n_vars)
        ).tocsr()
        bounds = (
            charge_bounds
            + [(0.0, None)] * n_slack_vars
            + low_discharge_bounds
            + support_discharge_bounds
            + support_charge_bounds
        )
        if joint_load_balance or exact_shared_inverter_bus:
            bounds.extend(
                (0.0, float(grid_import_limit[t] * self.time_step)) for t in range(n_steps)
            )
        if joint_hybrid_balance:
            bounds.extend(
                (0.0, float(inverter_dc_power_cap * self.time_step)) for _ in range(n_steps)
            )
            output_cap, _ = self._hybrid_inverter_ac_caps()
            bounds.extend((0.0, float(output_cap * self.time_step)) for _ in range(n_steps))
            bounds.extend((0.0, 1.0) for _ in range(n_inverter_curve_u_vars))
            bounds.extend((0.0, 1.0) for _ in range(n_inverter_curve_binary_vars))
        if exact_shared_inverter_bus:
            bounds.extend(
                (0.0, float(spec["cap_out"] * self.time_step))
                for spec, _pv in shared_inverter_paths
                for _ in range(n_steps)
            )
            bounds.extend((0.0, None) for _ in range(n_shared_direct_vars))
            bounds.extend((0.0, 1.0) for _ in range(n_shared_gate_vars))
            bounds.extend((0.0, 1.0) for _ in range(n_shared_curve_u_vars))
            bounds.extend((0.0, 1.0) for _ in range(n_shared_curve_binary_vars))
            bounds.extend((0.0, 1.0) for _ in range(n_shared_dc_curve_u_vars))
            bounds.extend((0.0, 1.0) for _ in range(n_shared_dc_curve_binary_vars))
        bounds.extend(
            (0.0, float(max_power[t] * self.time_step))
            for _k, _energy_wh, max_power, _exact, _pin_wh in scalar_load_requirements
            for t in range(n_steps)
        )
        bounds.extend((0.0, 1.0) for _ in range(n_scalar_load_binary_vars))
        bounds.extend((0.0, 1.0) for _ in range(next_sequence_var - sequence_start))
        state_bounds = []
        for _i, k in enumerate(low_batteries):
            cap = float(batt_conf["cap"][k])
            init_wh = float(soc_init[k]) * cap
            state_bounds.append((init_wh, init_wh))
            max_wh = float(batt_conf["soc_max"][k]) * cap
            state_bounds.extend((0.0, max_wh) for _ in range(n_steps))
        bounds.extend(state_bounds)
        support_state_bounds = []
        for _j, k in enumerate(support_batteries):
            cap = float(batt_conf["cap"][k])
            init_wh = float(soc_init[k]) * cap
            minimum_wh = support_state_floors[k]
            maximum_wh = max(float(batt_conf["soc_max"][k]) * cap, init_wh)
            support_state_bounds.append((init_wh, init_wh))
            support_state_bounds.extend((minimum_wh, maximum_wh) for _ in range(n_steps))
        bounds.extend(support_state_bounds)
        bounds.extend((0.0, 1.0) for _ in range(n_low_recovered_vars))
        bounds.extend((0.0, 1.0) for _ in range(n_low_direction_vars))
        bounds.extend((0.0, 1.0) for _ in range(n_indicators))

        use_milp = (
            has_derating
            or bool(sequence_var_indices)
            or n_inverter_curve_binary_vars > 0
            or n_shared_curve_binary_vars > 0
            or n_shared_dc_curve_binary_vars > 0
            or n_scalar_load_binary_vars > 0
            or n_low_recovered_vars > 0
        )
        objective = np.zeros(n_vars if use_milp else n_base_vars)
        objective[n_charge_vars:slack_end] = 1.0
        if not use_milp:
            result = linprog(
                objective,
                A_ub=matrix,
                b_ub=np.asarray(row_upper),
                bounds=bounds,
                method="highs",
                options={"time_limit": remaining_time()},
            )
            if not result.success or result.x is None:
                return None
            return np.maximum(result.x[n_charge_vars:slack_end], 0.0)

        variable_bounds = Bounds(
            np.asarray([lower for lower, _ in bounds]),
            np.asarray([np.inf if upper is None else upper for _, upper in bounds]),
        )
        integrality = np.zeros(n_vars, dtype=int)
        integrality[sequence_start:state_start] = 1
        integrality[
            inverter_curve_binary_start : inverter_curve_binary_start + n_inverter_curve_binary_vars
        ] = 1
        integrality[shared_gate_start : shared_gate_start + n_shared_gate_vars] = 1
        integrality[
            shared_curve_binary_start : shared_curve_binary_start + n_shared_curve_binary_vars
        ] = 1
        integrality[
            shared_dc_curve_binary_start : shared_dc_curve_binary_start
            + n_shared_dc_curve_binary_vars
        ] = 1
        integrality[
            scalar_load_binary_start : scalar_load_binary_start + n_scalar_load_binary_vars
        ] = 1
        integrality[low_recovered_start:indicator_start] = 1
        integrality[indicator_start:] = 1
        slack_objective = np.zeros(n_vars)
        slack_objective[n_charge_vars:slack_end] = 1.0
        constraints = LinearConstraint(
            matrix, np.full(len(row_upper), -np.inf), np.asarray(row_upper)
        )
        slack_result = milp(
            slack_objective,
            integrality=integrality,
            bounds=variable_bounds,
            constraints=constraints,
            options={"mip_rel_gap": 0.0, "time_limit": remaining_time()},
        )
        if not slack_result.success or slack_result.x is None:
            return None

        first_stage_shortfalls = np.maximum(slack_result.x[n_charge_vars:slack_end], 0.0)
        if time.perf_counter() >= deadline:
            return first_stage_shortfalls

        # Among minimum-shortfall solutions, minimize charge input to avoid
        # moving later steps into a lower derating band unnecessarily.
        secondary_objective = np.zeros(n_vars)
        secondary_objective[:n_charge_vars] = 1.0
        secondary_objective[support_charge_start : support_charge_start + n_support_charge_vars] = (
            1.0
        )
        slack_row = coo_matrix(
            (
                np.ones(n_slack_vars),
                (np.zeros(n_slack_vars, dtype=int), np.arange(n_charge_vars, slack_end)),
            ),
            shape=(1, n_vars),
        ).tocsr()
        secondary_constraints = LinearConstraint(
            vstack((matrix, slack_row), format="csr"),
            np.concatenate((np.full(len(row_upper), -np.inf), [-np.inf])),
            np.concatenate((np.asarray(row_upper), [float(slack_result.fun) + 1e-7])),
        )
        input_result = milp(
            secondary_objective,
            integrality=integrality,
            bounds=variable_bounds,
            constraints=secondary_constraints,
            options={"mip_rel_gap": 0.0, "time_limit": remaining_time()},
        )
        if not input_result.success or input_result.x is None:
            return first_stage_shortfalls
        return np.maximum(input_result.x[n_charge_vars:slack_end], 0.0)

    def _normalize_soc_arg(
        self, value: float | list | None, name: str = "soc_init/soc_final"
    ) -> list:
        """
        Normalise a perform_optimization soc_init/soc_final argument into a
        length self.n_batt list (#610). A bare float (or None) broadcasts to
        every battery - the pre-#610 call convention, still exactly what a
        single-battery caller passes today, so at n_batt == 1 this is a true
        no-op ([value] round-trips to the same value at index 0). An explicit
        list must be exactly self.n_batt long (hard error otherwise, matching
        check_batt_params' no-silent-padding stance).
        """
        if value is None:
            return [None] * self.n_batt
        if isinstance(value, list | tuple):
            if len(value) != self.n_batt:
                raise ValueError(
                    f"{name} list must have {self.n_batt} entries "
                    f"(number_of_batteries), got {len(value)}"
                )
            return list(value)
        return [value] * self.n_batt

    def _setup_battery_stress_cost(self, k: int, stress_unit_cost: float, max_power: float) -> dict:
        """
        Per-battery variant of _setup_stress_cost (#610). battery_stress_cost is
        a per-battery array but battery_stress_segments stays a single global
        PWL-discretisation knob (a discretisation choice, not a physical
        battery property), so this cannot reuse the generic key-based lookup
        verbatim: it takes the
        already-resolved per-battery stress-cost value directly, reads the
        shared segments knob under the unqualified "battery" key, and gives the
        created Variable a battery-index-qualified name (mirrors the
        deferrable-load ``f"..._{k}"`` naming idiom).
        """
        active = stress_unit_cost > 0 and max_power > 0
        stress_cost_var = None
        if active:
            stress_cost_var = cp.Variable(
                self.num_timesteps, nonneg=True, name=f"battery_stress_cost_{k}"
            )
        return {
            "active": active,
            "vars": stress_cost_var,
            "unit_cost": stress_unit_cost,
            "max_power": max_power,
            "segments": self._get_stress_segments("battery_stress_segments") if active else 10,
        }

    def update_battery_power_limits(self, plant_conf: dict) -> None:
        """
        Update battery charge/discharge power-limit Parameters from plant_conf.

        Called on cache hit to sync runtime power-limit values without
        rebuilding constraints. Mirrors update_thermal_start_temps. One
        Parameter pair per battery (#610); ``plant_conf`` here is the
        possibly-refreshed runtime config, so values are read from it (not
        ``self.plant_conf``) via the same ``_batt_list`` normaliser used
        everywhere else, keyed off the structural ``self.n_batt``.

        :param plant_conf: The plant configuration containing
            battery_charge_power_max / battery_discharge_power_max
        """
        charge_list = self._batt_list(plant_conf, "battery_charge_power_max", default=0)
        discharge_list = self._batt_list(plant_conf, "battery_discharge_power_max", default=0)
        for k in range(self.n_batt):
            new_charge_max = float(charge_list[k] or 0)
            new_discharge_max = float(discharge_list[k] or 0)
            if self.param_battery_charge_power_max[k].value != new_charge_max:
                self.param_battery_charge_power_max[k].value = new_charge_max
            if self.param_battery_discharge_power_max[k].value != new_discharge_max:
                self.param_battery_discharge_power_max[k].value = new_discharge_max

    def update_thermal_start_temps(self, optim_conf: dict) -> None:
        """
        Update thermal start temperature parameters from optim_conf.

        Called on cache hit to sync runtime thermal parameters without rebuilding constraints.
        This is a convenience wrapper that only updates start_temp. For full updates including
        forecasts, use update_thermal_params().

        :param optim_conf: The optimization configuration containing def_load_config
        """
        def_load_config = optim_conf.get("def_load_config", []) or []
        for k, (thermal_type, param) in self.param_thermal_start_temps.items():
            if k < len(def_load_config) and def_load_config[k]:
                cfg = def_load_config[k]
                if thermal_type == "thermal_config" and "thermal_config" in cfg:
                    hc = cfg["thermal_config"]
                    new_temp = float(hc.get("start_temperature", 20.0) or 20.0)
                    if param.value != new_temp:
                        self.logger.debug(
                            f"Updating thermal_config start_temp for load {k}: {param.value} -> {new_temp}"
                        )
                        param.value = new_temp
                elif thermal_type == "thermal_battery" and "thermal_battery" in cfg:
                    hc = cfg["thermal_battery"]
                    new_temp = float(hc.get("start_temperature", 20.0) or 20.0)
                    if param.value != new_temp:
                        self.logger.debug(
                            f"Updating thermal_battery start_temp for load {k}: {param.value} -> {new_temp}"
                        )
                        param.value = new_temp

                    if k in self.param_thermal:
                        self._persist_q_input(k, self.param_thermal[k], hc)

    def update_thermal_params(
        self, optim_conf: dict, data_opt: pd.DataFrame, p_load: np.ndarray
    ) -> None:
        """
        Update all thermal parameters from optim_conf and data_opt.

        Called on cache hit to sync all runtime thermal parameters without rebuilding constraints.
        This includes start_temperature, outdoor_temp forecasts, min/max temps, and derived
        values like thermal_losses, heating_demand, and heatpump_cops.

        :param optim_conf: The optimization configuration containing def_load_config
        :param data_opt: DataFrame with forecast data (outdoor_temperature_forecast, ghi, etc.)
        :param p_load: Load power forecast array (for internal gains calculation)
        """
        def_load_config = optim_conf.get("def_load_config", []) or []
        n = self.num_timesteps

        for k, params in self.param_thermal.items():
            if k >= len(def_load_config) or not def_load_config[k]:
                continue

            cfg = def_load_config[k]
            thermal_type = params["type"]

            # Get outdoor temperature forecast
            outdoor_temp = self._get_clean_outdoor_temp(data_opt, n)

            if thermal_type == "thermal_config" and "thermal_config" in cfg:
                hc = cfg["thermal_config"]

                # Update start_temperature
                new_start_temp = float(hc.get("start_temperature", 20.0) or 20.0)
                if params["start_temp"].value != new_start_temp:
                    self.logger.debug(
                        f"Updating thermal_config start_temp for load {k}: "
                        f"{params['start_temp'].value} -> {new_start_temp}"
                    )
                params["start_temp"].value = new_start_temp

                # Update outdoor_temp
                params["outdoor_temp"].value = outdoor_temp

                # Update min/max temperatures
                min_temps = hc.get("min_temperatures", [])
                max_temps = hc.get("max_temperatures", [])
                params["min_temps"].value = self._pad_temp_array(min_temps, n, 18.0)
                params["max_temps"].value = self._pad_temp_array(max_temps, n, 26.0)

                # Update desired_temperatures
                desired_temps = hc.get("desired_temperatures", [])
                params["desired_temps"].value = self._pad_temp_array(desired_temps, n, 22.0)

                # The lag window's bounds are not enforced; recheck the fixed path.
                self._warn_lag_window_bounds(k, new_start_temp, outdoor_temp, min_temps, max_temps)

            elif thermal_type == "thermal_battery" and "thermal_battery" in cfg:
                hc = cfg["thermal_battery"]

                # Update start_temperature
                new_start_temp = float(hc.get("start_temperature", 20.0) or 20.0)
                if params["start_temp"].value != new_start_temp:
                    self.logger.debug(
                        f"Updating thermal_battery start_temp for load {k}: "
                        f"{params['start_temp'].value} -> {new_start_temp}"
                    )
                params["start_temp"].value = new_start_temp

                # Update outdoor_temp
                params["outdoor_temp"].value = outdoor_temp

                # Update min/max temperatures
                min_temps = hc.get("min_temperatures", [])
                max_temps = hc.get("max_temperatures", [])
                params["min_temps"].value = self._pad_temp_array(min_temps, n, 18.0)
                params["max_temps"].value = self._pad_temp_array(max_temps, n, 26.0)

                # Update desired_temperatures
                if "desired_temps" in params:
                    desired_temps_list = hc.get("desired_temperatures", [])
                    params["desired_temps"].value = self._pad_temp_array(
                        desired_temps_list, n, 22.0
                    )

                # Compute derived arrays
                indoor_target_temp = hc.get(
                    "indoor_target_temperature",
                    min_temps[0] if min_temps else 20.0,
                )

                # Conversion factors per timestep (Carnot COP for heat pumps,
                # flat value for constant-efficiency sources like gas boilers).
                heatpump_cops = utils.resolve_thermal_battery_cop(hc, outdoor_temp, length=n)
                params["heatpump_cops"].value = np.array(heatpump_cops)

                # A cache hit re-values the COP but cannot re-add constraints, so the
                # semi-continuous ON level (built as min(nominal, cap/COP)) has to
                # follow: a higher COP shrinks cap/COP, and keeping the old level would
                # leave the source unable to turn on where the cap binds.
                cap_entry = getattr(self, "_thermal_cap_by_load", {}).get(k)
                if cap_entry is not None:
                    on_level = getattr(self, "_semi_cont_on_level", {}).get(k)
                    if on_level is not None:
                        nominal = np.broadcast_to(
                            np.asarray(
                                self.optim_conf["nominal_power_of_deferrable_loads"][k],
                                dtype=float,
                            ),
                            on_level.shape,
                        )
                        on_level.value = np.minimum(
                            nominal,
                            float(cap_entry[0])
                            / np.maximum(
                                np.asarray(heatpump_cops, dtype=float)[: on_level.size], 1e-9
                            ),
                        )
                    # The refreshed COP can also push cap/COP under min_power, which
                    # forces the source off at those steps: warn, exactly as the
                    # build path and the DP refinement do.
                    self._warn_capped_level_below_min_power(
                        "Thermal battery load",
                        k,
                        heatpump_cops,
                        cap_entry[0],
                        n,
                        when="after a COP refresh",
                    )

                # Thermal losses and heating demand
                base_loss = hc.get("thermal_loss", 0.045)
                draw_off_profile = hc.get("draw_off_demand", None)

                if draw_off_profile is not None and len(draw_off_profile) > 0:
                    # Hot water tank mode: constant standby loss + tiled draw-off.
                    # thermal_loss is a public kW rate; convert to kWh/timestep.
                    params["thermal_losses"].value = self._loss_kw_to_timestep_energy(
                        np.full(n, base_loss)
                    )
                    draw_off_arr = self._tile_profile(draw_off_profile, n)
                    params["thermal_balance"].value = draw_off_arr
                else:
                    # Building heating mode: outdoor-temp-dependent losses.
                    # calculate_thermal_loss_signed returns a signed kW magnitude;
                    # convert to kWh/timestep before the temperature balance.
                    thermal_losses = utils.calculate_thermal_loss_signed(
                        outdoor_temperature_forecast=outdoor_temp.tolist(),
                        indoor_temperature=new_start_temp,
                        base_loss=base_loss,
                    )
                    params["thermal_losses"].value = self._loss_kw_to_timestep_energy(
                        np.array(thermal_losses[:n])
                    )

                    # Heating demand
                    if all(
                        key in hc
                        for key in [
                            "u_value",
                            "envelope_area",
                            "ventilation_rate",
                            "heated_volume",
                        ]
                    ):
                        window_area = hc.get("window_area", None)
                        shgc = hc.get("shgc", 0.6)
                        internal_gains_factor = hc.get("internal_gains_factor", 0.0)

                        # Solar irradiance
                        solar_irradiance = None
                        if "ghi" in data_opt.columns and window_area is not None:
                            vals = data_opt["ghi"].values
                            if len(vals) < n:
                                vals = np.concatenate((vals, np.zeros(n - len(vals))))
                            solar_irradiance = vals[:n]

                        # Internal gains
                        internal_gains_forecast = None
                        if internal_gains_factor > 0:
                            internal_gains_forecast = p_load

                        thermal_balance = utils.calculate_thermal_balance_physics(
                            u_value=hc["u_value"],
                            envelope_area=hc["envelope_area"],
                            ventilation_rate=hc["ventilation_rate"],
                            heated_volume=hc["heated_volume"],
                            indoor_target_temperature=indoor_target_temp,
                            outdoor_temperature_forecast=outdoor_temp.tolist(),
                            optimization_time_step=int(self.freq.total_seconds() / 60),
                            solar_irradiance_forecast=solar_irradiance,
                            window_area=window_area,
                            shgc=shgc,
                            internal_gains_forecast=internal_gains_forecast,
                            internal_gains_factor=internal_gains_factor,
                            sense=hc.get("sense") or "heat",
                        )
                        params["thermal_balance"].value = np.array(thermal_balance[:n])
                    elif "specific_heating_demand" in hc and "area" in hc:
                        demand = utils.calculate_heating_demand(
                            specific_heating_demand=hc["specific_heating_demand"],
                            floor_area=hc["area"],
                            outdoor_temperature_forecast=outdoor_temp.tolist(),
                            base_temperature=hc.get("base_temperature", 18.0),
                            annual_reference_hdd=hc.get("annual_reference_hdd", 3000.0),
                            optimization_time_step=int(self.freq.total_seconds() / 60),
                        )
                        params["thermal_balance"].value = np.array(demand[:n])
                    else:
                        params["thermal_balance"].value = np.zeros(n)

                # Surface solar gain (pool, outdoor tank, solar-thermal). Subtracts
                # absorbed irradiance from the signed balance. No-op when
                # solar_absorption_area is unset.
                params["thermal_balance"].value = self._apply_surface_solar_gain(
                    hc, data_opt, params["thermal_balance"].value, n
                )
                sense = utils.normalize_heat_cool_mode(
                    hc.get("sense") or "heat", field_name="sense", context="thermal demand"
                )
                params["heating_demand"].value = (
                    params["thermal_balance"].value
                    if sense == "cool"
                    else np.maximum(params["thermal_balance"].value, 0.0)
                )

                self._persist_q_input(k, params, hc)
                relief = self._thermal_battery_bound_relief(
                    k,
                    hc,
                    new_start_temp,
                    params["thermal_balance"].value,
                    params["thermal_losses"].value,
                    params["min_temps"].value,
                    params["max_temps"].value,
                    n,
                )
                params["bound_relief"].value = np.full(n, relief)
                if relief > 0 and k not in self._thermal_relief_loads:
                    # The cached problem holds this bound hard: rebuild it once
                    # with the priced form (the constraint builder adds the load
                    # to the set).
                    self.prob = None

    def _get_clean_outdoor_temp(self, data_opt: pd.DataFrame, n: int) -> np.ndarray:
        """Extract and clean outdoor temperature from data_opt."""
        outdoor_temp = self._get_clean_list("outdoor_temperature_forecast", data_opt)
        if not outdoor_temp or all(x is None for x in outdoor_temp):
            outdoor_temp = self._get_clean_list("temp_air", data_opt)

        if not outdoor_temp or all(x is None for x in outdoor_temp):
            return np.full(n, 15.0)

        outdoor_temp = np.array(
            [15.0 if (x is None or pd.isna(x)) else float(x) for x in outdoor_temp]
        )
        if len(outdoor_temp) < n:
            pad = np.full(n - len(outdoor_temp), 15.0)
            outdoor_temp = np.concatenate((outdoor_temp, pad))
        return outdoor_temp[:n]

    def _prepare_power_limit_array(self, limit_value, limit_name, data_length):
        """
        Convert power limit to numpy array for time-varying constraints.

        Args:
            limit_value: Scalar, list, or array of power limit values
            limit_name: Name of the limit (for logging)
            data_length: Expected length of optimization horizon

        Returns:
            numpy.ndarray: Array of power limits with length = data_length
        """
        if limit_value is None:
            self.logger.error(f"{limit_name} is None, using default value 9000 W")
            return np.full(data_length, 9000.0)

        # Convert to numpy array if it's a list
        if isinstance(limit_value, list):
            limit_array = np.array(limit_value, dtype=float)
        elif isinstance(limit_value, np.ndarray):
            limit_array = limit_value.astype(float)
        else:
            # Scalar value - broadcast to all timesteps
            return np.full(data_length, float(limit_value))

        # Validate length
        if len(limit_array) != data_length:
            self.logger.warning(
                f"{limit_name} length ({len(limit_array)}) doesn't match "
                f"optimization horizon ({data_length}). Using scalar from first value."
            )
            return np.full(data_length, float(limit_array[0]) if len(limit_array) > 0 else 9000.0)

        self.logger.info(f"{limit_name} configured as time-varying with {data_length} values")
        return limit_array

    def _setup_stress_cost(self, cost_conf_key, segments_conf_key, max_power, var_name_prefix):
        """
        Generic setup for a stress cost (battery or inverter).
        """
        stress_unit_cost = self.plant_conf.get(cost_conf_key, 0)
        active = stress_unit_cost > 0 and max_power > 0

        stress_cost_var = None
        if active:
            self.logger.debug(
                f"Stress cost enabled for {var_name_prefix}. "
                f"Unit Cost: {stress_unit_cost}/kWh at full load {max_power}W."
            )
            stress_cost_var = cp.Variable(
                self.num_timesteps, nonneg=True, name=f"{var_name_prefix}_stress_cost"
            )

        return {
            "active": active,
            "vars": stress_cost_var,
            "unit_cost": stress_unit_cost,
            "max_power": max_power,
            "segments": self._get_stress_segments(segments_conf_key) if active else 10,
        }

    def _get_stress_segments(self, conf_key):
        """Return the number of stress-curve segments for ``conf_key``.

        ``battery_stress_segments`` and ``inverter_stress_segments`` are read the
        same way. Default 10. A value that is not a whole number from 1 to
        ``STRESS_SEGMENTS_MAX`` warns and falls back to 10. The bound is well past
        any useful accuracy: with n equal segments the curve overestimates the
        quadratic cost by at most 1/(4 n^2) of its full-load value, so 0.25% at 10
        segments and 0.0025% at 100, while each segment adds two constraints.
        Runtime params are copied verbatim, so a numeric string such as "10" is
        accepted. The warning is logged once per key and value, since the battery
        setup reads the shared key once per battery.
        """
        raw = self.plant_conf.get(conf_key, 10)
        try:
            # A JSON true/false is not a count, even though float(True) is 1.0.
            value = None if isinstance(raw, bool) else float(raw)
        except (TypeError, ValueError, OverflowError):
            value = None
        if (
            value is not None
            and isfinite(value)
            and value == int(value)
            and 1 <= value <= STRESS_SEGMENTS_MAX
        ):
            return int(value)
        if (conf_key, repr(raw)) not in self._stress_segments_warned:
            self._stress_segments_warned.add((conf_key, repr(raw)))
            self.logger.warning(
                f"{conf_key} must be a whole number from 1 to {STRESS_SEGMENTS_MAX}, "
                f"got {raw!r}; falling back to 10 segments."
            )
        return 10

    def _build_stress_segments(self, max_power, stress_unit_cost, segments):
        """
        Generic builder for Piece-Wise Linear segments for a quadratic cost curve.
        """
        # Cost rate at nominal power (currency/hr)
        max_cost_rate_hr = (max_power / 1000.0) * stress_unit_cost
        max_cost_step = max_cost_rate_hr * self.time_step

        x_points = np.linspace(0, max_power, segments + 1)
        y_points = max_cost_step * (x_points / max_power) ** 2

        seg_params = []
        for k in range(segments):
            x0, x1 = x_points[k], x_points[k + 1]
            y0, y1 = y_points[k], y_points[k + 1]
            slope = (y1 - y0) / (x1 - x0)
            intercept = y0 - slope * x0
            seg_params.append((slope, intercept))
        return seg_params

    def _add_stress_constraints(self, constraints, power_expression, stress_var, seg_params):
        """
        Generic constraint adder for stress costs (Vectorized).

        :param constraints: List to append constraints to
        :param power_expression: CVXPY expression (vector) for the power to be penalized
        :param stress_var: CVXPY variable (vector) for the stress cost
        :param seg_params: List of (slope, intercept) tuples
        """
        for slope, intercept in seg_params:
            # Vectorized constraints for both positive and negative directions (symmetry).
            # This creates a convex envelope around |power_expression|.
            constraints.append(stress_var >= slope * power_expression + intercept)
            constraints.append(stress_var >= -slope * power_expression + intercept)

    def _get_clean_list(self, key, data_opt):
        """Helper to extract list from DataFrame/Series/List safely."""
        val = data_opt.get(key)
        if hasattr(val, "values"):
            return val.values.tolist()
        return val if isinstance(val, list) else []

    def _get_capacity_cost_per_kw(self):
        """Capacity / demand charge rate (currency per kW) for issue #623,
        coerced to a non-negative float.

        ``capacity_cost_per_kw`` is runtime-overridable (see associations.csv),
        and runtime params are copied verbatim, so an HA template typically
        delivers it as a string. Coerce defensively and fall back to 0.0 (feature
        off) on a missing, non-numeric, non-finite or negative value rather than letting
        the ``> 0`` gate crash the problem build.
        """
        raw = self.optim_conf.get("capacity_cost_per_kw", 0.0)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            self.logger.warning(
                f"Invalid capacity_cost_per_kw value ({raw!r}); "
                "ignoring it (no capacity charge applied)."
            )
            return 0.0
        # not isfinite(...) catches NaN and +/-inf; the second clause catches
        # negatives. An HA template can deliver any of these (incl. the string
        # "inf"), and cvxpy rejects a non-finite value, so fall back to 0.0.
        if not isfinite(value) or value < 0:
            self.logger.warning(
                f"capacity_cost_per_kw must be a finite number >= 0, got {raw!r}; "
                "ignoring it (no capacity charge applied)."
            )
            return 0.0
        return value

    def _get_capacity_charge_interval_timesteps(self):
        """Return tariff measurement-interval length in native timesteps.

        Default 1 preserves per-timestep capacity charging. Invalid,
        non-finite, non-positive or non-integer values warn and fall back to 1.
        """
        raw = self.optim_conf.get("capacity_charge_interval_timesteps", 1)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            self.logger.warning(
                f"Invalid capacity_charge_interval_timesteps value ({raw!r}); "
                "falling back to 1 (no tariff-interval aggregation)."
            )
            return 1
        if not isfinite(value) or value < 1 or value != int(value):
            self.logger.warning(
                f"capacity_charge_interval_timesteps must be a positive integer, "
                f"got {raw!r}; falling back to 1 (no tariff-interval aggregation)."
            )
            return 1
        return int(value)

    def _get_capacity_cost_per_kw_list(self) -> list:
        """Multi-component (issue #540 Part B) capacity-cost rates, currency per
        kW, one per component. Only meaningful when ``capacity_cost_per_kw`` is
        a list (``self._capacity_multi``); a bare scalar routes through the
        legacy ``_get_capacity_cost_per_kw`` / K=1 path instead.

        Each entry is validated exactly like the legacy scalar getter (finite,
        >= 0; invalid falls back to 0.0, which for that component alone means
        economically inactive - no ``peak_import`` decision variable, no
        capacity epigraph and no objective term for it; its fixed indexed
        window / incumbent Parameter slots may still exist as part of the
        generic per-component structure and are simply never read).
        Validation is fully per-component: one bad entry can never disable,
        zero or reuse another component's rate.
        """
        raw = self.optim_conf.get("capacity_cost_per_kw", [0.0])
        raw_list = list(raw) if len(raw) > 0 else [0.0]
        out = []
        for k, item in enumerate(raw_list):
            try:
                value = float(item)
            except (TypeError, ValueError):
                self.logger.warning(
                    f"Invalid capacity_cost_per_kw[{k}] value ({item!r}); "
                    "ignoring it (component disabled)."
                )
                out.append(0.0)
                continue
            if not isfinite(value) or value < 0:
                self.logger.warning(
                    f"capacity_cost_per_kw[{k}] must be a finite number >= 0, got "
                    f"{item!r}; ignoring it (component disabled)."
                )
                out.append(0.0)
                continue
            out.append(value)
        return out

    def _get_capacity_charge_interval_timesteps_list(self) -> list:
        """Multi-component (issue #540 Part B) tariff measurement-interval
        lengths, one per component. Only called when ``capacity_cost_per_kw``
        is a list (``self._capacity_multi``).

        ``capacity_charge_interval_timesteps`` (already canonicalised by
        ``utils.canonicalize_capacity_charge_config`` before it reaches here)
        may be:
        - a bare scalar: broadcast the same validated N to every component (most
          multi-component tariffs share one native measurement basis, e.g.
          30-minute demand intervals, even with different windows/rates);
        - a list of exactly ``self.n_capacity_components`` entries: genuine
          component-specific measurement bases.

        A wrong-length list is a whole-setting error - the tariff measurement
        basis must not be silently reinterpreted (dropping to a native
        per-timestep peak changes what the tariff bills). Canonicalisation
        raises ``ValueError`` on it upstream; this is a defensive backstop for
        direct construction that bypassed canonicalisation.

        Each entry is otherwise validated exactly like the legacy scalar getter
        (positive integer; invalid entries individually fall back to 1 with a
        component-indexed warning, independent of every other component).
        """
        raw = self.optim_conf.get("capacity_charge_interval_timesteps", 1)
        if isinstance(raw, list | tuple):
            if len(raw) != self.n_capacity_components:
                raise ValueError(
                    f"capacity_charge_interval_timesteps has {len(raw)} entries but "
                    f"capacity_cost_per_kw defines {self.n_capacity_components} capacity "
                    "component(s); provide a single value (shared measurement basis) or "
                    f"a list of exactly {self.n_capacity_components} entries "
                    "(component-specific measurement bases)."
                )
            raw_list = list(raw)
        else:
            raw_list = [raw] * self.n_capacity_components

        out = []
        for k, item in enumerate(raw_list):
            try:
                value = float(item)
            except (TypeError, ValueError):
                self.logger.warning(
                    f"Invalid capacity_charge_interval_timesteps[{k}] value ({item!r}); "
                    "falling back to 1 for this component (no tariff-interval "
                    "aggregation)."
                )
                out.append(1)
                continue
            if not isfinite(value) or value < 1 or value != int(value):
                self.logger.warning(
                    f"capacity_charge_interval_timesteps[{k}] must be a positive "
                    f"integer, got {item!r}; falling back to 1 for this component "
                    "(no tariff-interval aggregation)."
                )
                out.append(1)
                continue
            out.append(int(value))
        return out

    def _validate_capacity_interval_history(
        self, history, interval_n=None, warn_prefix=""
    ) -> np.ndarray:
        """Validate the runtime ``capacity_charge_current_interval_history``
        (issue #540): positive-import power samples (W), oldest -> newest,
        for the native timesteps already elapsed in the currently open tariff
        interval. Maximum valid length is
        ``capacity_charge_interval_timesteps - 1``.

        Fails open: any invalid input (non-numeric, NaN/inf, negative, or too
        long) is ignored with a warning, falling back to an empty history -
        i.e. the horizon start (t0) is assumed to sit exactly on an interval
        boundary, matching behaviour with the key omitted.

        ``interval_n`` / ``warn_prefix`` are the multi-component (Part B) hooks:
        the K=1 caller passes neither, so ``interval_n`` defaults to the single
        structural ``self.capacity_charge_interval_timesteps`` and the warning
        text is unchanged from the released feature (``warn_prefix`` empty); a
        per-component caller
        passes that component's own N_k and a ``"capacity_cost_per_kw[k]: "``
        prefix so a bad entry is attributed to the right component.
        """
        if interval_n is None:
            interval_n = self.capacity_charge_interval_timesteps
        max_len = interval_n - 1
        empty = np.array([], dtype=float)
        if history is None:
            return empty
        if self._shortened_hours is not None and (
            not isinstance(history, (list, tuple, np.ndarray))
            or len(history) > max_len
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float, np.number))
                or not isfinite(v)
                or v < 0
                for v in history
            )
        ):
            raise utils.RuntimeParamError(
                "Invalid capacity_charge_current_interval_history for shortened first timestep"
            )
        try:
            hist_arr = np.asarray(history, dtype=float).ravel()
        except (TypeError, ValueError):
            self.logger.warning(
                f"{warn_prefix}Invalid capacity_charge_current_interval_history "
                f"(non-numeric entries): {history!r}; ignoring it (empty history assumed)."
            )
            return empty
        if hist_arr.size > 0 and not np.all(np.isfinite(hist_arr)):
            self.logger.warning(
                f"{warn_prefix}capacity_charge_current_interval_history contains NaN/inf "
                "entries; ignoring it (empty history assumed)."
            )
            return empty
        if np.any(hist_arr < 0):
            self.logger.warning(
                f"{warn_prefix}capacity_charge_current_interval_history must contain only "
                "non-negative (import) power values; ignoring it (empty "
                "history assumed)."
            )
            return empty
        if len(hist_arr) > max_len:
            self.logger.warning(
                f"{warn_prefix}capacity_charge_current_interval_history has {len(hist_arr)} "
                f"entries but capacity_charge_interval_timesteps="
                f"{interval_n} allows at most "
                f"{max_len}; ignoring it (empty history assumed)."
            )
            return empty
        return hist_arr

    def _step_hours(self):
        """Scalar for the original grid, vector only for a shortened first step."""
        if self._shortened_hours is None:
            return self.time_step
        durations = np.full(self.num_timesteps, self.time_step)
        durations[0] = self._shortened_hours
        return durations

    def _step_energy(self, power):
        """Convert physical W to Wh without changing the power constraints."""
        return (
            cp.multiply(power, self._step_hours())
            if self._shortened_hours is not None
            else power * self.time_step
        )

    def _step_energy_sum(self, power):
        if self._shortened_hours is None:
            return cp.sum(power) * self.time_step
        return cp.sum(self._step_energy(power))

    def _capacity_native_import(self, power):
        """Completed native interval average, including its elapsed import."""
        if self._shortened_hours is None:
            return power
        ratio = self._shortened_hours / self.time_step
        weights = np.ones(self.num_timesteps)
        weights[0] = ratio
        realised = np.zeros(self.num_timesteps)
        realised[0] = (1 - ratio) * self._elapsed_import
        return cp.multiply(weights, power) + realised

    def _set_shortened_step(self, data_opt, effective_time, elapsed_import, unsupported_runtime):
        """Configure only the current solve. Normal calls retain the original model."""
        hours = None
        effective = None
        elapsed = 0.0
        if effective_time is not None:
            effective = utils.validate_first_step_effective_time(
                effective_time, data_opt.index[0], self.freq, utils._get_now()
            )
            hours = (data_opt.index[0] + self.freq - effective).total_seconds() / 3600
            # These features depend on equal-length steps or have not yet been
            # qualified. Do not silently weaken their constraints.
            unsupported = []
            use_battery = bool(self.optim_conf.get("set_use_battery"))
            battery_keys = {
                "set_battery_dynamic",
                "set_battery_first_priority",
                "battery_stress_cost",
                "battery_soc_deficit_cost",
                "battery_soc_surplus_cost",
            }
            if (use_battery and self.n_batt > 1) or self.n_inv > 1:
                unsupported.append("multiple batteries/inverters")
            if self.optim_conf.get("optimization_backend") not in (None, "cvxpy"):
                unsupported.append("coordinated backend")
            if self._get_shared_thermal_tanks() or any(
                any(x in c for x in ("thermal_config", "thermal_battery", "thermal_source"))
                for c in self.optim_conf.get("def_load_config", []) or []
            ):
                unsupported.append("thermal loads")
            if any(
                isinstance(v, list)
                for v in self.optim_conf.get("nominal_power_of_deferrable_loads", [])
            ):
                unsupported.append("sequence loads")
            for key in (
                "set_battery_dynamic",
                "set_battery_first_priority",
                "battery_stress_cost",
                "inverter_stress_cost",
                "battery_soc_deficit_cost",
                "battery_soc_surplus_cost",
                "set_deferrable_load_single_constant",
                "def_minimum_on_time",
                "def_minimum_off_time",
                "set_deferrable_startup_penalty",
                "deferrable_load_groups",
                "def_current_operating_timesteps",
                "def_current_on_timesteps",
                "set_deferrable_max_startups",
            ):
                if key in battery_keys and not use_battery:
                    continue  # inactive without a battery
                value = self.optim_conf.get(key, self.plant_conf.get(key))
                if any(bool(v) for v in (value if isinstance(value, list) else [value])):
                    unsupported.append(key)
            unsupported.extend(k for k, v in unsupported_runtime.items() if v is not None)
            if unsupported:
                raise utils.RuntimeParamError(
                    "Shortened first timestep does not support: " + ", ".join(unsupported)
                )
            rates = (
                self._get_capacity_cost_per_kw_list()
                if self._capacity_multi
                else [self._get_capacity_cost_per_kw()]
            )
            if any(rate > 0 for rate in rates) and elapsed_import is None:
                raise utils.RuntimeParamError(
                    "first_time_step_elapsed_import is required with capacity charges"
                )
            if elapsed_import is not None:
                if (
                    isinstance(elapsed_import, bool)
                    or not isinstance(elapsed_import, (int, float))
                    or not isfinite(elapsed_import)
                    or elapsed_import < 0
                ):
                    raise utils.RuntimeParamError(
                        "first_time_step_elapsed_import must be a finite non-negative number in W"
                    )
                elapsed = float(elapsed_import)
        elif elapsed_import is not None:
            raise utils.RuntimeParamError(
                "first_time_step_elapsed_import requires first_time_step_effective_time"
            )
        self._shortened_effective_start = effective
        if (hours, elapsed) != (self._shortened_hours, self._elapsed_import):
            self._shortened_hours = hours
            self._elapsed_import = elapsed
            self.vars, self.constraints = self._initialize_decision_variables()
            self.prob = None

    def _build_capacity_interval_arrays(
        self,
        window_mask: np.ndarray,
        history,
        consideration_mask: np.ndarray | None = None,
        interval_n: int | None = None,
        k_max: int | None = None,
        warn_prefix: str = "",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the numeric ``(A, c)`` pair implementing tariff
        measurement-interval aggregation for the capacity charge (issue #540):
        ``Q = A @ p_grid_pos + c`` prices the (window-masked) average import
        power over each completed tariff interval. See
        ``_init_capacity_interval_params`` for the DPP rationale.

        With ``N = capacity_charge_interval_timesteps``, ``n = num_timesteps``
        and a validated history of length ``m`` (0..N-1), the first completed
        interval's decision-index endpoint is ``e0 = N - 1 - m`` (the history's
        ``m`` already-elapsed samples plus the ``N - m`` planned samples at
        decision indices ``0..e0`` make up its ``N`` samples); every
        subsequent completed interval is the next ``N`` consecutive planned
        samples, ending every ``N`` steps after that (``e0 + N``,
        ``e0 + 2N``, ...). Each row is scaled by the window mask value at its
        endpoint, so an off-window completed interval cannot raise
        ``peak_import``.

        ``consideration_mask`` (issue #540 follow-up) is the SAME MPC capacity
        consideration weight applied per-timestep in the N=1 path, folded in
        here the same way: each row is additionally scaled by
        ``consideration_mask`` at that row's endpoint, and that endpoint
        weight applies uniformly to both the row's planned-sample entries in
        ``A`` and (for the first row) the realised-history contribution in
        ``c`` - the whole completed tariff-interval average is either
        considered or not, consistently. Defaults to all-ones (no effect,
        exact pre-existing #1079 behaviour) when omitted, e.g. when the N=1
        caller never validated one.

        Logs a warning (without altering behaviour) when ``e0 >= n`` (no
        tariff interval completes within this solve), when
        ``capacity_charge_window`` changes within the planned samples of a
        completed interval, and - separately, so the two are never
        conflated - when ``capacity_charge_consideration`` does (endpoint
        sampling then determines the applied weight in either case).
        """
        n = self.num_timesteps
        # interval_n / k_max / warn_prefix are the multi-component (Part B)
        # hooks: the K=1 caller passes none, so this reads the single structural
        # N and the single interval Parameter's row count and warns with no
        # prefix - the numeric (A, c) arrays and the warning text are unchanged
        # from the released #1079/#1092 behaviour.
        if interval_n is None:
            interval_n = self.capacity_charge_interval_timesteps
        if k_max is None:
            k_max = self.param_capacity_interval_matrix.shape[0]
        matrix = np.zeros((k_max, n))
        contribution = np.zeros(k_max)
        if consideration_mask is None:
            consideration_mask = np.ones(n)

        hist_arr = self._validate_capacity_interval_history(
            history, interval_n=interval_n, warn_prefix=warn_prefix
        )
        m = len(hist_arr)
        e0 = interval_n - 1 - m

        if e0 >= n:
            self.logger.warning(
                f"{warn_prefix}Capacity charge: with "
                f"capacity_charge_interval_timesteps={interval_n}, "
                f"capacity_charge_current_interval_history length={m} and a "
                f"prediction horizon of {n}, no tariff measurement interval "
                "completes within this solve; no prospective aggregated interval "
                "can raise peak_import this solve (the current_period_peak floor, "
                "if any, still applies)."
            )

        window_misaligned = False
        consideration_misaligned = False
        row = 0
        e = e0
        while e < n and row < k_max:
            w = float(window_mask[e]) * float(consideration_mask[e])
            if row == 0:
                start = 0
                contribution[row] = w * (float(hist_arr.sum()) / interval_n)
            else:
                start = e - interval_n + 1
            if not np.allclose(window_mask[start : e + 1], window_mask[e]):
                window_misaligned = True
            if not np.allclose(consideration_mask[start : e + 1], consideration_mask[e]):
                consideration_misaligned = True
            matrix[row, start : e + 1] = w / interval_n
            if row == 0 and self._shortened_hours is not None:
                ratio = self._shortened_hours / self.time_step
                matrix[row, 0] *= ratio
                contribution[row] += w * (1 - ratio) * self._elapsed_import / interval_n
            e += interval_n
            row += 1

        if window_misaligned:
            self.logger.warning(
                f"{warn_prefix}capacity_charge_window changes within a completed tariff "
                "measurement interval; capacity_charge_window boundaries should "
                "align with the tariff measurement interval when "
                "capacity_charge_interval_timesteps > 1, otherwise endpoint "
                "sampling determines the applied interval weight."
            )
        if consideration_misaligned:
            self.logger.warning(
                f"{warn_prefix}capacity_charge_consideration changes within a completed "
                "tariff measurement interval; capacity_charge_consideration boundaries "
                "should align with the tariff measurement interval when "
                "capacity_charge_interval_timesteps > 1, otherwise endpoint "
                "sampling determines the applied interval weight."
            )

        return matrix, contribution

    def _coerce_capacity_peak_floor(self, value, warn_prefix: str = "") -> float:
        """Coerce a runtime ``current_period_peak`` entry (Watts) to a finite
        float >= 0, failing open to 0.0 (no incurred-peak floor) with a warning
        on a non-numeric, non-finite or negative value. Shared by the K=1 path
        and every multi-component (issue #540 Part B) component; ``warn_prefix``
        (``"capacity_cost_per_kw[k]: "``) attributes a bad value to its
        component."""
        # A one-entry list is one value (the runtime parameter is declared as an
        # array, so a single-component tariff may receive [7000]).
        if isinstance(value, list | tuple) and len(value) == 1:
            value = value[0]
        try:
            peak_floor_w = float(value)
        except (TypeError, ValueError):
            self.logger.warning(
                f"{warn_prefix}Invalid current_period_peak value ({value!r}); "
                "ignoring it (no incurred-peak floor applied)."
            )
            return 0.0
        if not isfinite(peak_floor_w) or peak_floor_w < 0:
            self.logger.warning(
                f"{warn_prefix}current_period_peak must be a finite number >= 0 (Watts), "
                f"got {value!r}; ignoring it (no incurred-peak floor applied)."
            )
            return 0.0
        if peak_floor_w > 0:
            # Released v0.18.2 K=1 diagnostic, preserved (warn_prefix="" there).
            self.logger.debug(
                f"{warn_prefix}Capacity charge: flooring peak_import at already-incurred "
                f"current_period_peak = {peak_floor_w} W."
            )
        return peak_floor_w

    def _coerce_capacity_mask(
        self,
        value,
        param_name: str,
        fallback_phrase: str,
        warn_prefix: str = "",
        debug_label: str | None = None,
    ) -> np.ndarray:
        """Coerce a runtime [0, 1] weight vector (``capacity_charge_window`` or
        ``capacity_charge_consideration``) to a length-``num_timesteps`` NumPy
        array. Fails open to all-ones (``fallback_phrase`` names that no-op in
        the warning) on any non-numeric / NaN-inf / too-short input; a too-long
        vector is truncated and out-of-range weights are clipped into [0, 1].
        Shared by the K=1 path and every multi-component (Part B) component.

        ``debug_label`` (e.g. ``"demand-window mask"``) restores the released
        v0.18.2 K=1 ``"Capacity charge: <label> active on X/N timesteps"`` DEBUG
        line, emitted only on the success path (a valid vector was applied)."""
        n = self.num_timesteps
        try:
            arr = np.asarray(value, dtype=float).ravel()
        except (TypeError, ValueError):
            self.logger.warning(
                f"{warn_prefix}Invalid {param_name} (non-numeric entries): "
                f"{value!r}; ignoring it ({fallback_phrase})."
            )
            return np.ones(n)
        if not np.all(np.isfinite(arr)):
            self.logger.warning(
                f"{warn_prefix}{param_name} contains NaN/inf entries; "
                f"ignoring it ({fallback_phrase})."
            )
            return np.ones(n)
        if len(arr) < n:
            self.logger.warning(
                f"{warn_prefix}{param_name} has {len(arr)} entries but the "
                f"horizon is {n}; ignoring it ({fallback_phrase})."
            )
            return np.ones(n)
        if len(arr) > n:
            self.logger.debug(
                f"{warn_prefix}{param_name} has {len(arr)} entries; "
                f"truncating to the {n}-step horizon."
            )
            arr = arr[:n]
        if np.any(arr < 0) or np.any(arr > 1):
            self.logger.warning(f"{warn_prefix}{param_name} entries outside [0, 1]; clipping.")
            arr = np.clip(arr, 0.0, 1.0)
        if debug_label is not None:
            self.logger.debug(
                f"{warn_prefix}Capacity charge: {debug_label} active on "
                f"{int(np.count_nonzero(arr))}/{n} timesteps."
            )
        return arr

    def _apply_capacity_multi_runtime(
        self,
        current_period_peak,
        capacity_charge_window,
        capacity_charge_consideration,
        capacity_charge_current_interval_history,
    ) -> None:
        """Apply one MPC tick's runtime inputs to the K independent capacity
        components (issue #540 Part B).

        Each of the four runtime args is expected to be a list of exactly
        ``n_capacity_components`` entries, one per component in
        ``capacity_cost_per_kw`` order - never a bare scalar / 1-D value
        silently broadcast or reused across components. A non-list or
        wrong-length value is a whole-setting mismatch: it warns once and every
        component falls back to that setting's own default (no incumbent /
        full-horizon window / full consideration / empty history) rather than
        guessing a partial mapping. Nothing leaks between components or across
        ticks - every component's Parameters are (re)assigned here every call.
        """
        k_count = self.n_capacity_components

        def _per_component(value, name):
            if value is None:
                return [None] * k_count
            if not isinstance(value, list | tuple):
                self.logger.warning(
                    f"{name} must be a list of {k_count} entries (one per "
                    f"capacity_cost_per_kw component) when capacity_cost_per_kw is a "
                    f"list; got a bare {type(value).__name__}. Ignoring it for every "
                    "component rather than guessing which component it belongs to."
                )
                return [None] * k_count
            if len(value) != k_count:
                self.logger.warning(
                    f"{name} has {len(value)} entries but capacity_cost_per_kw has "
                    f"{k_count}; these must match exactly for K>1. Ignoring {name} for "
                    "every component this solve rather than applying a partial mapping."
                )
                return [None] * k_count
            return list(value)

        peak_list = _per_component(current_period_peak, "current_period_peak")
        window_list = _per_component(capacity_charge_window, "capacity_charge_window")
        consider_list = _per_component(
            capacity_charge_consideration, "capacity_charge_consideration"
        )
        history_list = _per_component(
            capacity_charge_current_interval_history,
            "capacity_charge_current_interval_history",
        )

        for k in range(k_count):
            prefix = f"capacity_cost_per_kw[{k}]: "
            on_k = self._capacity_cost_per_kw_list[k] > 0

            if on_k and peak_list[k] is not None:
                self.param_current_period_peak_k[k].value = self._coerce_capacity_peak_floor(
                    peak_list[k], warn_prefix=prefix
                )
            else:
                self.param_current_period_peak_k[k].value = 0.0

            window_mask = np.ones(self.num_timesteps)
            if on_k and window_list[k] is not None:
                window_mask = self._coerce_capacity_mask(
                    window_list[k],
                    "capacity_charge_window",
                    "full-horizon peak pricing",
                    warn_prefix=prefix,
                    debug_label="demand-window mask",
                )
            consideration_mask = np.ones(self.num_timesteps)
            if on_k and consider_list[k] is not None:
                consideration_mask = self._coerce_capacity_mask(
                    consider_list[k],
                    "capacity_charge_consideration",
                    "full consideration of every tariff-eligible timestep",
                    warn_prefix=prefix,
                    debug_label="MPC consideration",
                )
            # Same numeric eligibility x consideration composition as K=1, so no
            # Parameter x Parameter product ever reaches the epigraph.
            self.param_capacity_window_k[k].value = window_mask * consideration_mask

            if self._capacity_interval_aggregation_active_list[k]:
                interval_n = self._capacity_charge_interval_timesteps_list[k]
                k_max = self.param_capacity_interval_matrix_k[k].shape[0]
                interval_matrix, realised_contribution = self._build_capacity_interval_arrays(
                    window_mask,
                    history_list[k],
                    consideration_mask,
                    interval_n=interval_n,
                    k_max=k_max,
                    warn_prefix=prefix,
                )
                self.param_capacity_interval_matrix_k[k].value = interval_matrix
                self.param_capacity_realised_contribution_k[k].value = realised_contribution

    def _initialize_decision_variables(self):
        """
        Initialize all main decision variables for the CVXPY problem.

        Returns:
            vars_dict: Dictionary containing cvxpy Variables
            constraints: List of bounds constraints associated with these variables
        """
        vars_dict = {}
        constraints = []
        n = self.num_timesteps

        # Prepare Power Limits
        max_power_from_grid_arr = self._prepare_power_limit_array(
            self.plant_conf.get("maximum_power_from_grid", 9000), "maximum_power_from_grid", n
        )
        max_power_to_grid_arr = self._prepare_power_limit_array(
            self.plant_conf.get("maximum_power_to_grid", 9000), "maximum_power_to_grid", n
        )

        # Grid power variables
        # P_grid_neg <= 0
        vars_dict["p_grid_neg"] = cp.Variable(n, nonpos=True, name="p_grid_neg")
        # Apply vectorized lower bound constraint
        constraints.append(vars_dict["p_grid_neg"] >= -max_power_to_grid_arr)

        # P_grid_pos >= 0
        vars_dict["p_grid_pos"] = cp.Variable(n, nonneg=True, name="p_grid_pos")
        # Apply vectorized upper bound constraint
        constraints.append(vars_dict["p_grid_pos"] <= max_power_from_grid_arr)

        # Deferrable load variables
        num_deferrable_loads = self.optim_conf["number_of_deferrable_loads"]
        p_deferrable = []
        p_def_bin1 = []
        p_def_start = []
        p_def_bin2 = []
        # p_def_stop[k]: falling-edge binary (1 = load turned OFF at timestep t).
        # Only created (non-None) for loads where def_minimum_off_time[k] > 0.
        # Mirrored to p_def_start; default None = inactive (no min-off constraint).
        p_def_stop = [None] * num_deferrable_loads

        for k in range(num_deferrable_loads):
            # Calculate Upper Bound
            if isinstance(self.optim_conf["nominal_power_of_deferrable_loads"][k], list):
                up_bound = np.max(self.optim_conf["nominal_power_of_deferrable_loads"][k])
            else:
                up_bound = self.optim_conf["nominal_power_of_deferrable_loads"][k]

            # Continuous/Semi-Continuous Power Variable
            var_p_def = cp.Variable(n, nonneg=True, name=f"p_deferrable_{k}")
            p_deferrable.append(var_p_def)

            # Global upper bound (specific semi-continuous logic handled in constraints)
            constraints.append(var_p_def <= up_bound)

            # Binary Variables
            p_def_bin1.append(cp.Variable(n, boolean=True, name=f"p_def_bin1_{k}"))
            p_def_start.append(cp.Variable(n, boolean=True, name=f"p_def_start_{k}"))
            p_def_bin2.append(cp.Variable(n, boolean=True, name=f"p_def_bin2_{k}"))

        vars_dict["p_deferrable"] = p_deferrable
        vars_dict["p_def_bin1"] = p_def_bin1
        vars_dict["p_def_start"] = p_def_start
        vars_dict["p_def_bin2"] = p_def_bin2
        vars_dict["p_def_stop"] = p_def_stop
        vars_dict["group_activity"] = {}

        # Linear epigraphs for the total-variation preference. Variables are
        # created only for positive, eligible weights, so the default-zero
        # model has exactly its previous decision structure. The boundary
        # epigraph remains soft: when no previous setpoint is known its
        # objective coefficient is zero and it cannot constrain dispatch.
        power_change_terms = [None] * num_deferrable_loads
        power_change_boundary = [None] * num_deferrable_loads
        for k, weight in enumerate(self._def_power_change_weights):
            if weight <= 0:
                continue
            if n > 1:
                variation = cp.Variable(n - 1, nonneg=True, name=f"def_power_change_{k}")
                change = p_deferrable[k][1:] - p_deferrable[k][:-1]
                constraints.extend([variation >= change, variation >= -change])
                power_change_terms[k] = variation
            if n > 0:
                boundary = cp.Variable(nonneg=True, name=f"def_power_change_boundary_{k}")
                first_kw = p_deferrable[k][0] / 1000.0
                previous_kw = self.param_def_previous_power[k] / 1000.0
                constraints.extend(
                    [boundary >= first_kw - previous_kw, boundary >= previous_kw - first_kw]
                )
                power_change_boundary[k] = boundary
        vars_dict["def_power_change_terms"] = power_change_terms
        vars_dict["def_power_change_boundary"] = power_change_boundary

        # Binary indicators for Grid and Battery direction
        vars_dict["D"] = cp.Variable(n, boolean=True, name="D")

        # Battery power variables (#610: one set PER BATTERY, k in
        # range(self.n_batt), mirroring the deferrable-load f"..._{k}" naming
        # idiom at the top of this method). "E" (direction binary) is likewise
        # per-battery; "D" (grid direction) above stays a single shared binary
        # - there is only one grid connection regardless of battery count.
        if self.optim_conf["set_use_battery"]:
            vars_dict["E"] = [
                cp.Variable(n, boolean=True, name=f"E_{k}") for k in range(self.n_batt)
            ]
            vars_dict["p_sto_pos"] = []
            vars_dict["p_sto_neg"] = []
            vars_dict["soc_low_recovered"] = []
            vars_dict["soc_high_recovered"] = []
            vars_dict["soc_deficit_cost"] = []
            vars_dict["soc_surplus_cost"] = []
            for k in range(self.n_batt):
                p_sto_pos_k = cp.Variable(n, nonneg=True, name=f"p_sto_pos_{k}")
                constraints.append(p_sto_pos_k <= self.param_battery_discharge_power_max[k])
                vars_dict["p_sto_pos"].append(p_sto_pos_k)

                p_sto_neg_k = cp.Variable(n, nonpos=True, name=f"p_sto_neg_{k}")
                constraints.append(p_sto_neg_k >= -self.param_battery_charge_power_max[k])
                vars_dict["p_sto_neg"].append(p_sto_neg_k)

                vars_dict["soc_low_recovered"].append(
                    cp.Variable(n, boolean=True, name=f"soc_low_recovered_{k}")
                )
                vars_dict["soc_high_recovered"].append(
                    cp.Variable(n, boolean=True, name=f"soc_high_recovered_{k}")
                )
                vars_dict["soc_deficit_cost"].append(
                    cp.Variable(n, nonneg=True, name=f"soc_deficit_cost_{k}")
                )
                vars_dict["soc_surplus_cost"].append(
                    cp.Variable(n, nonneg=True, name=f"soc_surplus_cost_{k}")
                )
            # Terminal-SoC slacks: the signed miss on the horizon's net energy change,
            # split into two non-negative parts so the deviation stays linear. Priced in
            # the objective rather than forbidden, so an unreachable soc_final degrades
            # to "as close as allowed" instead of infeasible. One pair PER BATTERY
            # (#610): each battery's own target relaxes independently; an aggregate
            # slack would let one battery's overshoot cancel another's undershoot
            # at zero cost.
            vars_dict["soc_final_under"] = [
                cp.Variable(nonneg=True, name=f"soc_final_under_{k}") for k in range(self.n_batt)
            ]
            vars_dict["soc_final_over"] = [
                cp.Variable(nonneg=True, name=f"soc_final_over_{k}") for k in range(self.n_batt)
            ]
            # Battery-first priority gate (issue #834): binary per timestep,
            # 1 = grid import is "free" (unpenalized) in this slot. Only created
            # when the feature is enabled; otherwise it never enters self.vars.
            # battery_first_penalty (issue #1002): nonneg slack = the amount of
            # grid import that happens while the battery is still charged (the
            # gate is 0). Penalized in the objective instead of forbidden, so the
            # feature can never make the problem infeasible. Stays a SINGLE
            # aggregate gate/penalty for N batteries (#610): it gates on
            # aggregate stored energy vs aggregate minimum, not per-battery.
            if self.optim_conf.get("set_battery_first_priority", False):
                vars_dict["battery_first_import_gate"] = cp.Variable(
                    n, boolean=True, name="battery_first_import_gate"
                )
                vars_dict["battery_first_penalty"] = cp.Variable(
                    n, nonneg=True, name="battery_first_penalty"
                )
        else:
            # Create dummy zero variables to preserve logic structure without
            # conditional checks everywhere. A SINGLE dummy set regardless of
            # self.n_batt (#610): downstream code that must stay branch-free
            # (the power balance / DC-bus sums) iterates over the actual list
            # length rather than self.n_batt, so a 1-element all-zero list
            # contributes exactly zero either way.
            vars_dict["E"] = [cp.Variable(n, boolean=True, name="E_dummy")]
            vars_dict["p_sto_pos"] = [cp.Variable(n, name="p_sto_pos_dummy")]
            vars_dict["p_sto_neg"] = [cp.Variable(n, name="p_sto_neg_dummy")]
            constraints.append(vars_dict["p_sto_pos"][0] == 0)
            constraints.append(vars_dict["p_sto_neg"][0] == 0)
            vars_dict["soc_low_recovered"] = [cp.Variable(n, name="soc_low_recovered_dummy")]
            vars_dict["soc_high_recovered"] = [cp.Variable(n, name="soc_high_recovered_dummy")]
            constraints.append(vars_dict["soc_low_recovered"][0] == 0)
            constraints.append(vars_dict["soc_high_recovered"][0] == 0)
            vars_dict["soc_deficit_cost"] = [cp.Variable(n, name="soc_deficit_cost_dummy")]
            constraints.append(vars_dict["soc_deficit_cost"][0] == 0)
            vars_dict["soc_surplus_cost"] = [cp.Variable(n, name="soc_surplus_cost_dummy")]
            constraints.append(vars_dict["soc_surplus_cost"][0] == 0)

        # Self-consumption variable
        if self.costfun == "self-consumption":
            vars_dict["SC"] = cp.Variable(n, nonneg=True, name="SC")

        # Hybrid Inverter variable. Above one inverter every inverter has an AC output
        # variable and each curtailing inverter its own curtailment variable. Both are
        # result-facing, so they are created here and not in the builder (a relaxed
        # retry restores the builder's variables before the results are read).
        if self.n_inv > 1:
            vars_dict["p_inverter"] = [
                cp.Variable(n, name=f"p_inverter_{i}") for i in range(self.n_inv)
            ]
            vars_dict["p_pv_curtailment_inv"] = [
                cp.Variable(n, nonneg=True, name=f"p_pv_curtailment_{i}")
                if spec["curtail"]
                else None
                for i, spec in enumerate(self.inverter_specs)
            ]
            # A hybrid that may not curtail spills PV it cannot place instead (priced in
            # the objective, so the battery and the grid always come first).
            vars_dict["p_pv_spill_inv"] = [
                cp.Variable(n, nonneg=True, name=f"p_pv_spill_{i}")
                if spec["shape"] == "hybrid" and not spec["curtail"]
                else None
                for i, spec in enumerate(self.inverter_specs)
            ]
        elif self.plant_conf["inverter_is_hybrid"]:
            vars_dict["p_hybrid_inverter"] = cp.Variable(n, name="p_hybrid_inverter")

        # Curtailment variable
        vars_dict["p_pv_curtailment"] = cp.Variable(n, nonneg=True, name="p_pv_curtailment")

        # Peak grid-import variable for the capacity / demand charge (issue #623).
        # Opt-in: only created when capacity_cost_per_kw > 0, so when the feature
        # is off the problem is byte-identical to before (no extra variable, no
        # constraint, no objective term). peak_import (W) is a single scalar
        # bounded below by every grid-import timestep, i.e. the epigraph of
        # max(p_grid_pos) over the horizon; the cost on it is added in
        # _build_objective_function. The gate is a static config value so it is
        # part of the OptimizationCache key (a change rebuilds the problem).
        # N=1 uses the #1066 per-timestep epigraph below; N>1 (issue #540)
        # instead uses completed tariff-interval averages built as
        # Q = A @ p_grid_pos + c.
        if not self._capacity_multi and self._get_capacity_cost_per_kw() > 0:
            vars_dict["peak_import"] = cp.Variable(nonneg=True, name="peak_import")
            if self._capacity_interval_aggregation_active:
                # N > 1 (issue #540): epigraph over completed tariff-interval
                # averages, Q = A @ p_grid_pos + c. See
                # _init_capacity_interval_params for the DPP rationale.
                constraints.append(
                    vars_dict["peak_import"]
                    >= self.param_capacity_interval_matrix @ vars_dict["p_grid_pos"]
                    + self.param_capacity_realised_contribution
                )
            else:
                # N == 1 (default): the exact pre-#540 #1066 epigraph,
                # semantically identical to before this feature existed.
                constraints.append(
                    vars_dict["peak_import"]
                    >= cp.multiply(
                        self.param_capacity_window,
                        self._capacity_native_import(vars_dict["p_grid_pos"]),
                    )
                )
            # Floor peak_import at any demand already incurred this billing period
            # (issue #623, Phase 2). With the floor binding, shaving below it has
            # zero marginal value, so the solver does not waste battery /
            # deferrable flexibility on a peak already locked in for the billing period.
            # The value is a cp.Parameter (W, default 0.0) so it is updated per
            # call without a rebuild (DPP / warm-start safe); default 0.0 makes
            # this redundant with the nonneg bound and the epigraph above, so the
            # plan is identical to Phase 1.
            constraints.append(vars_dict["peak_import"] >= self.param_current_period_peak)
        elif self._capacity_multi:
            # Multi-component capacity/demand charge (issue #540 Part B): one
            # INDEPENDENT peak_import[k] epigraph per component whose
            # capacity_cost_per_kw[k] > 0. Every component shares the same
            # p_grid_pos decision (there is still exactly ONE optimisation, one
            # solver call, one physical dispatch) but never shares incumbent
            # state, window, consideration, rate or interval aggregation/history:
            # component k references only its own param_*_k[k]. A component with
            # rate <= 0 is economically inactive: no peak_import decision
            # variable, no capacity epigraph, no objective contribution, no
            # active interval aggregation - exactly as capacity_cost_per_kw == 0
            # is a no-op at K=1. Its fixed indexed runtime Parameter containers
            # (window vector, scalar incumbent) may still exist as part of the
            # generic per-component structure; they are inert - nothing reads
            # them. peak_import_k[k] is None so the objective and runtime
            # updates skip it.
            vars_dict["peak_import_k"] = [None] * self.n_capacity_components
            for k in range(self.n_capacity_components):
                if self._capacity_cost_per_kw_list[k] <= 0:
                    continue
                peak_k = cp.Variable(nonneg=True, name=f"peak_import_{k}")
                vars_dict["peak_import_k"][k] = peak_k
                if self._capacity_interval_aggregation_active_list[k]:
                    constraints.append(
                        peak_k
                        >= self.param_capacity_interval_matrix_k[k] @ vars_dict["p_grid_pos"]
                        + self.param_capacity_realised_contribution_k[k]
                    )
                else:
                    constraints.append(
                        peak_k
                        >= cp.multiply(
                            self.param_capacity_window_k[k],
                            self._capacity_native_import(vars_dict["p_grid_pos"]),
                        )
                    )
                constraints.append(peak_k >= self.param_current_period_peak_k[k])

        # Sum of deferrable loads ON THE ELECTRIC BUS. A load flagged with
        # is_electric_load[k] = False (gas boiler, oil burner, district
        # heating) provides heat to its thermal target but does NOT draw
        # electricity from the grid - its p_deferrable is in input-power-
        # equivalent units (gas burn rate, in W) and feeds the thermal
        # balance only. Excluding it from p_def_sum keeps the electric
        # balance honest (no phantom grid draw when the boiler fires).
        is_electric = self.optim_conf.get("is_electric_load", [True] * num_deferrable_loads)
        if num_deferrable_loads > 0:
            electric_loads = [
                p_deferrable[k]
                for k in range(num_deferrable_loads)
                if k >= len(is_electric) or bool(is_electric[k])
            ]
            vars_dict["p_def_sum"] = sum(electric_loads) if electric_loads else np.zeros(n)
        else:
            vars_dict["p_def_sum"] = np.zeros(n)

        return vars_dict, constraints

    def _build_objective_function(
        self,
        batt_stress_conf,
        inv_stress_conf,
        type_self_conso="bigm",
    ):
        """
        Construct the objective function based on configuration using vectorized CVXPY operations.
        Returns a CVXPY expression to be Maximized.
        """
        # Retrieve variables from self.vars (populated in _initialize_decision_variables)
        p_grid_pos = self.vars["p_grid_pos"]
        p_grid_neg = self.vars["p_grid_neg"]
        p_sto_pos = self.vars["p_sto_pos"]
        p_sto_neg = self.vars["p_sto_neg"]
        p_def_sum = self.vars["p_def_sum"]
        SC = self.vars.get("SC", None)

        # Retrieve parameters (vectors of length N)
        unit_load_cost = self.param_load_cost
        unit_prod_price = self.param_prod_price
        p_load = self.param_load_forecast

        # Common scaling factor
        # We maximize the negative cost (which is equivalent to minimizing cost)
        # or maximize Profit.
        scale = 0.001 * self.time_step

        def energy_cost(term):
            if self._shortened_hours is None:
                return scale * cp.sum(term)
            return 0.001 * self._step_energy_sum(term)

        # Initialize objective expression
        objective_terms = []

        # Base Cost Function
        if self.costfun == "profit":
            # Profit = Export Income - Import Cost
            # formulated as: -Cost - (Export_Neg_Value * Price)
            # Since p_grid_neg is negative, (Export_Neg * Price) is negative (cost-like).
            # We want to Maximize: -(ImportCost + ExportNeg*Price)
            # = -ImportCost + (-ExportNeg)*Price  <-- Positive Income

            if self.optim_conf["set_total_pv_sell"]:
                # Cost depends on Total Load (Load + Def)
                cost_term = cp.multiply(unit_load_cost, p_load + p_def_sum)
                prod_term = cp.multiply(unit_prod_price, p_grid_neg)
                objective_terms.append(-energy_cost(cost_term + prod_term))
            else:
                # Cost depends on Grid Import
                cost_term = cp.multiply(unit_load_cost, p_grid_pos)
                prod_term = cp.multiply(unit_prod_price, p_grid_neg)
                objective_terms.append(-energy_cost(cost_term + prod_term))

        elif self.costfun == "cost":
            if self.optim_conf["set_total_pv_sell"]:
                cost_term = cp.multiply(unit_load_cost, p_load + p_def_sum)
                objective_terms.append(-energy_cost(cost_term))
            else:
                cost_term = cp.multiply(unit_load_cost, p_grid_pos)
                objective_terms.append(-energy_cost(cost_term))

        elif self.costfun == "self-consumption":
            if type_self_conso == "bigm":
                bigm = SELF_CONSUMPTION_BIGM
                cost_term = bigm * cp.multiply(unit_load_cost, p_grid_pos)
                prod_term = cp.multiply(unit_prod_price, p_grid_neg)
                objective_terms.append(-energy_cost(cost_term + prod_term))
            elif type_self_conso == "maxmin":
                # Maximize SC
                objective_terms.append(energy_cost(cp.multiply(unit_load_cost, SC)))

        # Battery Cycle Cost and SOC Penalty (#610: summed over every battery
        # k, each with its own weight_dis[k]/weight_chg[k] - a flat scalar or
        # time-series per battery, sliced/broadcast exactly like the single-
        # battery code did on the whole config value).
        if self.optim_conf["set_use_battery"]:
            batt_conf = self._battery_conf_as_lists()
            cycle_cost_terms = []
            for k in range(len(p_sto_pos)):
                # p_sto_neg is negative. -weight*p_sto_neg is a positive penalty value.
                # We subtract this positive penalty from the maximization objective.
                weight_dis_k = batt_conf["weight_dis"][k]
                weight_chg_k = batt_conf["weight_chg"][k]

                # Handle time-varying weights with slicing for resized horizons
                if (
                    isinstance(weight_dis_k, list | np.ndarray)
                    and len(weight_dis_k) > self.num_timesteps
                ):
                    weight_dis_k = weight_dis_k[: self.num_timesteps]
                if (
                    isinstance(weight_chg_k, list | np.ndarray)
                    and len(weight_chg_k) > self.num_timesteps
                ):
                    weight_chg_k = weight_chg_k[: self.num_timesteps]

                cycle_cost_terms.append(
                    cp.multiply(np.array(weight_dis_k), p_sto_pos[k])
                    - cp.multiply(np.array(weight_chg_k), p_sto_neg[k])
                )
            objective_terms.append(-energy_cost(sum(cycle_cost_terms)))

            # A negative price would reward paying battery_active_power_loss, also with
            # an idle battery, so the loss is priced like spilled PV: it always costs.
            loss = self._battery_active_loss()
            if loss is not None:
                objective_terms.append(
                    -energy_cost(cp.multiply(self.param_active_loss_price, loss))
                )

            # Multi-battery symmetry-breaking tie-break (#610). Skipped at
            # n_batt == 1, where the k==0 term would be an exact-zero no-op.
            # p_sto_neg is negative-signed, so (p_sto_pos - p_sto_neg) is total
            # throughput and this term penalizes higher-index usage in BOTH
            # directions: charge and discharge ties alike resolve to the
            # lowest-index battery. Deterministic, and never overrides a real
            # cost/efficiency difference (magnitude derivation on
            # BATTERY_TIEBREAK_EPS at the top of this module).
            if self.n_batt > 1:
                tiebreak_terms = [
                    k * cp.sum(p_sto_pos[k] - p_sto_neg[k]) for k in range(len(p_sto_pos))
                ]
                objective_terms.append(-BATTERY_TIEBREAK_EPS * cp.sum(sum(tiebreak_terms)))

        # Soft total variation for eligible modulating loads (#1195). This is
        # a setpoint-change preference in currency/kW, so it intentionally has
        # no energy-cost timestep multiplier.
        for k, weight in enumerate(self._def_power_change_weights):
            if weight <= 0:
                continue
            variation = self.vars["def_power_change_terms"][k]
            boundary = self.vars["def_power_change_boundary"][k]
            if variation is not None:
                objective_terms.append(-weight * cp.sum(variation) / 1000.0)
            if boundary is not None:
                objective_terms.append(
                    -weight * cp.multiply(self.param_def_previous_power_valid[k], boundary)
                )

        # Deferrable Load Startup Penalties
        if (
            "set_deferrable_startup_penalty" in self.optim_conf
            and self.optim_conf["set_deferrable_startup_penalty"]
        ):
            p_def_start = self.vars["p_def_start"]
            for k in range(self.optim_conf["number_of_deferrable_loads"]):
                penalty = self.optim_conf["set_deferrable_startup_penalty"][k]
                if penalty > 0:
                    nominal_power = self.optim_conf["nominal_power_of_deferrable_loads"][k]
                    starts, start_prices = p_def_start[k], self.param_load_cost_pos
                    if isinstance(nominal_power, list):
                        # A sequence starts once, where its chosen placement begins.
                        # p_def_start follows the on/off state, which may switch on
                        # earlier or off at 0 W steps, so it cannot price that start.
                        starts = self._sequence_starts.get(k)
                        if starts is None:  # already running or complete
                            continue
                        nominal_power = max(nominal_power)
                        start_prices = start_prices[: starts.size]
                    # Vectorized cost calculation for this load's startups. The
                    # price is clipped to non-negative (param_load_cost_pos, as
                    # for battery_first): at a negative price the penalty would
                    # otherwise reward every start and split a run into
                    # one-step pieces.
                    startup_cost_vector = cp.multiply(starts, start_prices)
                    total_startup_cost = cp.sum(startup_cost_vector)

                    term = -scale * penalty * nominal_power * total_startup_cost
                    objective_terms.append(term)

        # Deferrable Load Max Cost Rewards
        # Add reward for scheduling loads equal to the max_cost..
        # Solver will only schedule if it can do so at lower cost than this reward.
        if hasattr(self, "deferrable_with_max_cost"):
            for k, (max_cost, load_is_scheduled) in self.deferrable_with_max_cost.items():
                # Add reward term: +max_cost * load_is_scheduled
                # This means: if solver schedules the load (load_is_scheduled=1),
                # it gets a reward of 'max_cost'
                reward_term = max_cost * load_is_scheduled
                objective_terms.append(reward_term)

                self.logger.debug(
                    f"Deferrable load {k}: added max cost reward of {max_cost} to objective"
                )

        # Per-load cost overrides. Behavior depends on whether the load is on
        # the electric balance (`is_electric_load[k]`):
        #
        # - Electric load (default): the load's power already enters p_def_sum
        #   and gets charged at unit_load_cost. Apply an ADJUSTMENT term
        #   `(per_load_cost - load_cost) * p_deferrable[k]` so the net cost
        #   becomes `per_load_cost * p_deferrable[k]` instead of the global
        #   retail tariff.
        #
        # - Non-electric load (gas / oil / district): the load was excluded
        #   from p_def_sum, so the base electric cost charges it nothing.
        #   Add the DIRECT cost `per_load_cost * p_deferrable[k]` instead of
        #   an adjustment - otherwise the (cheap_gas - retail) adjustment
        #   becomes a subsidy that pays the optimizer to fire gas.
        if self.costfun in ("profit", "cost") and self.param_cost_per_load:
            p_deferrable = self.vars.get("p_deferrable", None)
            is_electric = self.optim_conf.get(
                "is_electric_load",
                [True] * len(self.param_cost_per_load),
            )
            if p_deferrable is not None:
                for k, param_cost in enumerate(self.param_cost_per_load):
                    if k >= len(p_deferrable):
                        break
                    k_is_electric = k >= len(is_electric) or bool(is_electric[k])
                    if k_is_electric:
                        # Electric load - adjust away the global tariff
                        per_load_term = cp.multiply(param_cost - unit_load_cost, p_deferrable[k])
                    else:
                        # Non-electric load - charge directly at its commodity rate
                        per_load_term = cp.multiply(param_cost, p_deferrable[k])
                    objective_terms.append(-energy_cost(per_load_term))

        # Stress Costs
        # These variables represent a cost to be minimized.
        # Since we are Maximizing the objective, we subtract them.
        if self.n_inv > 1:
            # One stress config per inverter, summed like the batteries' (#1150).
            inv_stress_vars = [c["vars"] for c in inv_stress_conf or [] if c["active"]]
            if inv_stress_vars:
                objective_terms.append(-cp.sum(sum(inv_stress_vars)))
        elif inv_stress_conf and inv_stress_conf["active"]:
            objective_terms.append(-cp.sum(inv_stress_conf["vars"]))

        # batt_stress_conf is now a list of one per-battery stress config dict
        # (#610); each entry is only "active" (has a Variable) when that
        # battery's own battery_stress_cost > 0.
        if batt_stress_conf:
            active_batt_stress_vars = [c["vars"] for c in batt_stress_conf if c["active"]]
            if active_batt_stress_vars:
                self.logger.debug("Adding battery stress cost to objective function")
                objective_terms.append(-cp.sum(sum(active_batt_stress_vars)))

        # SOC Deficit Cost (convert to per Wh) - summed over every battery
        if self.optim_conf["set_use_battery"]:
            soc_deficit_cost = self.vars.get("soc_deficit_cost")
            if soc_deficit_cost is not None:
                self.logger.debug(
                    f"Adding SOC deficit cost {soc_deficit_cost}  to objective function: "
                )
                objective_terms.append(-cp.sum(sum(soc_deficit_cost)))

        # SOC Surplus Cost (high-SoC dwell penalty, mirror of the deficit term)
        if self.optim_conf["set_use_battery"]:
            soc_surplus_cost = self.vars.get("soc_surplus_cost")
            if soc_surplus_cost is not None:
                self.logger.debug(
                    f"Adding SOC surplus cost {soc_surplus_cost}  to objective function: "
                )
                objective_terms.append(-cp.sum(sum(soc_surplus_cost)))

        # Terminal-SoC deviation
        # penalty/reward. param_soc_final_penalty/reward are already
        # in currency per Wh (it folds in the kWh conversion and the
        # dominance factor), so the slacks enter the objective
        # directly. Coming in under the target is heavily penalized,
        # coming in over the target is rewarded by the value of the
        # energy in the battery at the end of the optimization
        # period. Summed over the per-battery slack pairs (#610);
        # every battery's miss is priced at the same rate.
        soc_final_under = self.vars.get("soc_final_under")
        if soc_final_under is not None:
            objective_terms.append(
                -self.param_soc_final_penalty * sum(soc_final_under)
                + self.param_soc_final_reward * sum(self.vars["soc_final_over"])
            )

        # Soft soc_floor shortfall (#1348), in Wh per step, priced per Wh and step by
        # param_soc_floor_penalty (see SOC_FLOOR_SHORTFALL_PENALTY_FACTOR). Only
        # present for the batteries that have a floor in this run.
        soc_floor_shortfall = self.vars.get("soc_floor_shortfall")
        if soc_floor_shortfall is not None:
            objective_terms.append(
                -self.param_soc_floor_penalty
                * sum(cp.sum(s) for s in soc_floor_shortfall if s is not None)
            )

        # A self-discharge run also makes the configured minimum SOC a soft floor.
        # Its shortfall is capped by cumulative self-discharge and priced at the same
        # high per-Wh rate, so the optimizer recharges when it can preserve that floor.
        self_discharge_min_shortfall = self.vars.get("battery_self_discharge_min_shortfall")
        if self_discharge_min_shortfall is not None:
            objective_terms.append(
                -self.param_soc_floor_penalty
                * sum(cp.sum(s) for s in self_discharge_min_shortfall if s is not None)
            )

        # Battery-first priority penalty (issue #834/#1002). battery_first_penalty
        # is the grid import that occurs while the battery is still above its
        # minimum SoC. Priced at BATTERY_FIRST_IMPORT_PENALTY_FACTOR times the
        # import tariff so draining the battery first is preferred at any tariff
        # scale, while keeping the feature a soft penalty that can never make the
        # problem infeasible. Only present when the feature is enabled. The tariff
        # is clipped to non-negative (param_load_cost_pos): a negative-price slot
        # must not turn this penalty into an unbounded reward on the otherwise
        # upper-unbounded penalty variable.
        battery_first_penalty = self.vars.get("battery_first_penalty")
        if battery_first_penalty is not None:
            objective_terms.append(
                -scale
                * BATTERY_FIRST_IMPORT_PENALTY_FACTOR
                * cp.sum(cp.multiply(self.param_load_cost_pos, battery_first_penalty))
            )

        # Capacity / demand charge (issue #623). A one-time cost on the peak grid
        # import over the optimisation, priced in currency per kW. The peak_import
        # variable only exists when capacity_cost_per_kw > 0 (opt-in; default 0 is
        # a true no-op). This is a peak-POWER charge, so it is NOT scaled by
        # time_step the way the per-timestep energy terms are; peak_import is in W
        # and divided by 1000 to price it in kW. Subtracted because the objective
        # is maximised.
        if not self._capacity_multi:
            capacity_cost_per_kw = self._get_capacity_cost_per_kw()
            if capacity_cost_per_kw > 0 and "peak_import" in self.vars:
                objective_terms.append(-capacity_cost_per_kw * (self.vars["peak_import"] / 1000.0))
        elif "peak_import_k" in self.vars:
            # Multi-component (issue #540 Part B): each component's own peak is
            # priced at its own rate and summed into the SAME single objective -
            # sum_k capacity_rate[k] * peak_import[k] / 1000. K independent
            # charges, still one optimisation. rate[k] is a plain float and
            # peak_import[k] a Variable, so every term is DPP (constant x
            # variable), exactly like K=1. A rate <= 0 component has no variable
            # (see _initialize_decision_variables) so it contributes nothing.
            for k in range(self.n_capacity_components):
                cost_k = self._capacity_cost_per_kw_list[k]
                peak_k = self.vars["peak_import_k"][k]
                if cost_k > 0 and peak_k is not None:
                    objective_terms.append(-cost_k * (peak_k / 1000.0))

        # Curtailment timing tie-break (issue #342). p_pv_curtailment carries no cost
        # of its own, so among equal-cost optima the solver may curtail early in the
        # horizon even when storing now and curtailing later is equally cheap. Add a
        # tiny time-decreasing penalty so the latest feasible timesteps are preferred.
        # The weight is normalized by the horizon length and the epsilon is orders of
        # magnitude below any real tariff coefficient, so it breaks ties without ever
        # flipping a real economic decision.
        if self.n_inv > 1:
            # Per curtailing inverter: the same time weights, plus an index tilt so an
            # exact tie splits deterministically (lowest index curtails first).
            tiebreak_weights = np.arange(self.num_timesteps, 0, -1) / self.num_timesteps
            for i, curt in enumerate(self.vars["p_pv_curtailment_inv"]):
                if curt is not None:
                    objective_terms.append(
                        -CURTAILMENT_TIEBREAK_EPS * cp.sum(cp.multiply(tiebreak_weights, curt))
                        - INVERTER_TIEBREAK_EPS * i * cp.sum(curt)
                    )
            # Spilled PV on a non-curtailing hybrid, priced so it is the last resort
            # (#1150), with the same latest-first timing tie-break as the curtailment.
            for spill in self.vars["p_pv_spill_inv"]:
                if spill is not None:
                    objective_terms.append(
                        -energy_cost(cp.multiply(self.param_spill_price, spill))
                        - CURTAILMENT_TIEBREAK_EPS * cp.sum(cp.multiply(tiebreak_weights, spill))
                    )
            # Charging a battery from the AC bus and discharging another one onto it
            # burns energy in conversion and battery losses. Without a cost on AC input
            # that round trip is a free way to dodge the time weights above (curtail
            # late instead of now), so batteries would cycle for nothing whenever
            # export is blocked or negative. At this weight per W of AC input the loop
            # always costs more than the curtailment it defers, and the term stays
            # far below a real tariff coefficient.
            if any(curt is not None for curt in self.vars["p_pv_curtailment_inv"]):
                for internals in self.vars["inverter_internals"]:
                    if "ac_in" in internals:
                        objective_terms.append(
                            -CURTAILMENT_TIEBREAK_EPS * cp.sum(internals["ac_in"])
                        )
        elif self.plant_conf["compute_curtailment"]:
            p_pv_curtailment = self.vars["p_pv_curtailment"]
            tiebreak_weights = np.arange(self.num_timesteps, 0, -1) / self.num_timesteps
            objective_terms.append(
                -CURTAILMENT_TIEBREAK_EPS * cp.sum(cp.multiply(tiebreak_weights, p_pv_curtailment))
            )

        # Sum all terms to create the final objective expression
        return cp.Maximize(cp.sum(objective_terms))

    def _add_main_power_balance_constraints(self, constraints):
        """Add the main power balance constraints (Vectorized)."""
        # Retrieve variables
        p_hybrid_inverter = self.vars.get("p_hybrid_inverter")
        p_def_sum = self.vars["p_def_sum"]
        p_grid_neg = self.vars["p_grid_neg"]
        p_grid_pos = self.vars["p_grid_pos"]
        p_pv_curtailment = self.vars["p_pv_curtailment"]
        # p_sto_pos/p_sto_neg are lists (#610), one entry per battery when
        # set_use_battery is on, a single always-zero dummy entry when off.
        # This choke point folds every battery's power into the shared
        # balance by summing over the ACTUAL list length (never self.n_batt
        # directly), so it stays branch-free regardless of whether the
        # battery feature is on.
        p_sto_pos_list = self.vars["p_sto_pos"]
        p_sto_neg_list = self.vars["p_sto_neg"]
        p_sto_pos_total = sum(p_sto_pos_list)
        p_sto_neg_total = sum(p_sto_neg_list)
        D = self.vars["D"]

        # Retrieve parameters
        p_pv = self.param_pv_forecast
        p_load = self.param_load_forecast

        # Prepare Time-Varying Limits
        # We re-calculate them here to ensure we use the correct time-varying limits
        n = self.num_timesteps
        max_power_from_grid_arr = self._prepare_power_limit_array(
            self.plant_conf.get("maximum_power_from_grid", 9000), "maximum_power_from_grid", n
        )
        max_power_to_grid_arr = self._prepare_power_limit_array(
            self.plant_conf.get("maximum_power_to_grid", 9000), "maximum_power_to_grid", n
        )

        # Main Power Balance Constraints
        if self.n_inv > 1:
            # Every inverter's AC output, and nothing else on the bus (#1150).
            constraints.append(
                sum(self.vars["p_inverter"]) - p_def_sum - p_load + p_grid_neg + p_grid_pos == 0
            )
        elif self.plant_conf["inverter_is_hybrid"]:
            constraints.append(
                p_hybrid_inverter - p_def_sum - p_load + p_grid_neg + p_grid_pos == 0
            )
        else:
            # A non-hybrid battery's power is AC, so its battery_active_power_loss
            # is one more draw on the AC bus.
            loss = self._battery_active_loss()
            if loss is not None:
                p_load = p_load + loss
            if self.plant_conf["compute_curtailment"]:
                constraints.append(
                    p_pv
                    - p_pv_curtailment
                    - p_def_sum
                    - p_load
                    + p_grid_neg
                    + p_grid_pos
                    + p_sto_pos_total
                    + p_sto_neg_total
                    == 0
                )
            else:
                constraints.append(
                    p_pv
                    - p_def_sum
                    - p_load
                    + p_grid_neg
                    + p_grid_pos
                    + p_sto_pos_total
                    + p_sto_neg_total
                    == 0
                )

        # Grid Constraints (Vectorized with Time-Varying Limits)
        # p_grid_pos <= max_from_grid[t] * D[t]
        constraints.append(p_grid_pos <= cp.multiply(max_power_from_grid_arr, D))

        # -p_grid_neg <= max_to_grid[t] * (1 - D[t])
        constraints.append(-p_grid_neg <= cp.multiply(max_power_to_grid_arr, (1 - D)))

    def _inverter_power_curve(self, parameter_name: str, direction: str, index: int | None = None):
        """Return the validated (ac_points, dc_points) of one inverter curve, or None.

        None (absent parameter or explicit empty list) means the scalar efficiency of
        that direction applies. Any other value is validated and a malformed one raises
        ValueError naming the parameter: it is a physical model, so silently falling
        back to the scalar would hide the error. With ``index`` (above one inverter) the
        parameter holds one curve, or an empty entry, per inverter: the entry of that
        inverter is read and validated, and named ``parameter[index]`` in any error.
        """
        raw = self.plant_conf.get(parameter_name, [])
        if index is not None and not utils.inverter_power_curve_is_unset(raw):
            if not isinstance(raw, list | tuple) or len(raw) != self.n_inv:
                raise ValueError(
                    f"{parameter_name} must be a list with one curve (or an empty entry) per "
                    f"inverter (number_of_inverters={self.n_inv} here)"
                )
            raw = raw[index]
            parameter_name = f"{parameter_name}[{index}]"
        elif index is not None:
            return None
        if utils.inverter_power_curve_is_unset(raw):
            return None
        points = utils.validate_inverter_power_curve(raw, parameter_name, direction)
        return [p[0] for p in points], [p[1] for p in points]

    def _add_inverter_pwl_transfer(self, constraints, name, dc_var, curve, gate, store=None):
        """Exact piecewise-linear transfer dc = f(ac) by the incremental method.

        The curve is indexed on the AC side, the power the user commands and
        measures; ``dc_var`` (p_dc_ac or p_ac_dc) is the DC-bus flow it implies.
        Segment k (k = 0..K-1) has width w_k = ac_{k+1} - ac_k and slope
        s_k = (dc_{k+1} - dc_k) / w_k. With fill fractions u_k in [0, 1]:

            ac = sum_k w_k u_k          dc = sum_k s_k w_k u_k

        and K-1 binaries b_k force the segments to fill in order
        (u_{k+1} <= b_k <= u_k), so dc is exactly f(ac) on every timestep, convex
        or not, and a flat segment (zero DC for positive AC) is just s_k = 0. The AC
        power is an expression of the fill fractions, not a free variable, so every
        watt of AC is accounted for. ``gate`` (the existing is_dc_sourcing direction
        binary, or its complement) bounds the first segment, so no extra on/off
        binary is needed and the direction cannot be active together with the
        opposite one. The curve's last AC point is the supported power domain: no
        extrapolation. Returns the AC-side power expression. The fill and ordering
        variables go into ``store`` (``self.vars`` unless one is given: above one
        inverter each inverter keeps its own dict).
        """
        store = self.vars if store is None else store
        ac_pts, dc_pts = curve
        n = self.num_timesteps
        n_seg = len(ac_pts) - 1
        widths = [ac_pts[k + 1] - ac_pts[k] for k in range(n_seg)]
        slopes = [(dc_pts[k + 1] - dc_pts[k]) / widths[k] for k in range(n_seg)]
        u = [cp.Variable(n, nonneg=True, name=f"{name}_u{k}") for k in range(n_seg)]
        b = [cp.Variable(n, boolean=True, name=f"{name}_b{k}") for k in range(n_seg - 1)]
        for u_k in u:
            constraints.append(u_k <= 1)
        constraints.append(
            dc_var == sum((s * w) * u_k for s, w, u_k in zip(slopes, widths, u, strict=True))
        )
        constraints.append(u[0] <= gate)
        for k in range(n_seg - 1):
            constraints.append(u[k + 1] <= b[k])
            constraints.append(b[k] <= u[k])
        store[f"{name}_u"] = u
        store[f"{name}_b"] = b
        return sum(w * u_k for w, u_k in zip(widths, u, strict=True))

    def _hybrid_inverter_ac_caps(self) -> tuple[float, float]:
        """AC output and input caps (W) of the one-inverter hybrid model.

        ``inverter_ac_output_max`` / ``inverter_ac_input_max``, with the legacy
        fallback of the output cap to the ``pv_inverter_model`` rating and of the
        input cap to the output cap. Shared by the hybrid builder and the
        battery-first import floor, so both read the same cap.
        """
        p_nom_inverter_output = self.plant_conf.get("inverter_ac_output_max", None)
        p_nom_inverter_input = self.plant_conf.get("inverter_ac_input_max", None)

        # (Legacy lookup logic preserved but runs once during setup)
        if p_nom_inverter_output is None:
            if "pv_inverter_model" in self.plant_conf:
                if isinstance(self.plant_conf["pv_inverter_model"], list):
                    p_nom_inverter_output = 0.0
                    for i in range(len(self.plant_conf["pv_inverter_model"])):
                        if isinstance(self.plant_conf["pv_inverter_model"][i], str):
                            with bz2.BZ2File(
                                self.emhass_conf["root_path"] / "data" / "cec_inverters.pbz2",
                                "rb",
                            ) as f:
                                cec_inverters = pickle.load(f)
                            inverter = cec_inverters[self.plant_conf["pv_inverter_model"][i]]
                            p_nom_inverter_output += inverter.Paco
                        else:
                            p_nom_inverter_output += self.plant_conf["pv_inverter_model"][i]
                else:
                    if isinstance(self.plant_conf["pv_inverter_model"], str):
                        with bz2.BZ2File(
                            self.emhass_conf["root_path"] / "data" / "cec_inverters.pbz2",
                            "rb",
                        ) as f:
                            cec_inverters = pickle.load(f)
                        inverter = cec_inverters[self.plant_conf["pv_inverter_model"]]
                        p_nom_inverter_output = inverter.Paco
                    else:
                        p_nom_inverter_output = self.plant_conf["pv_inverter_model"]

            if p_nom_inverter_output is None:
                p_nom_inverter_output = 0  # Fallback

        if p_nom_inverter_input is None:
            p_nom_inverter_input = p_nom_inverter_output

        return p_nom_inverter_output, p_nom_inverter_input

    def _battery_active_loss(self, batteries=None):
        """battery_active_power_loss of ``batteries`` (all if None) as one expression.

        None when none of them has a loss, so a balance without the option is
        built exactly as before.
        """
        batt_active = self.vars.get("batt_active")
        if batt_active is None:
            return None
        losses = self._battery_conf_as_lists()["active_power_loss"]
        if batteries is None:
            batteries = range(self.n_batt)
        terms = [losses[k] * batt_active[k] for k in batteries if batt_active[k] is not None]
        return sum(terms) if terms else None

    def _active_loss_min_efficiency(self) -> float:
        """Lowest AC-to-DC efficiency battery_active_power_loss can be fed through.

        A loss on the DC bus takes ``loss / efficiency`` from the AC side, so its price
        is divided by this. For a curve that is its least efficient segment; a flat one
        (AC in, no DC out) does not feed the loss.
        """
        if self.n_inv > 1:
            specs = [s for s in self.inverter_specs if s["batteries"]]
            inputs = [(s["curve_ac_dc"], s["eff_ac_dc"]) for s in specs]
        elif self.plant_conf["inverter_is_hybrid"]:
            curve = self._inverter_power_curve("inverter_power_curve_ac_dc", "ac_dc")
            inputs = [(curve, self.plant_conf.get("inverter_efficiency_ac_dc", 1.0))]
        else:
            inputs = []
        lowest = 1.0
        for curve, efficiency in inputs:
            if curve is not None:
                slopes = np.diff(curve[1]) / np.diff(curve[0])
                efficiency = float(slopes[slopes > 0].min(initial=1.0))
            lowest = min(lowest, efficiency)
        return lowest

    def _add_hybrid_inverter_constraints(self, constraints, inv_stress_conf):
        """Add the inverter constraints (Vectorized).

        Above one inverter this hands over to ``_add_per_inverter_constraints``; the
        rest is the one-inverter hybrid model.
        """
        if self.n_inv > 1:
            self._add_per_inverter_constraints(constraints, inv_stress_conf)
            return
        if not self.plant_conf["inverter_is_hybrid"]:
            return

        # Retrieve main interface variables
        p_hybrid_inverter = self.vars["p_hybrid_inverter"]
        p_pv_curtailment = self.vars["p_pv_curtailment"]
        # #610: fold every battery's power into the DC-bus balance the same
        # way the main balance does - sum over the actual list length so the
        # off-case single dummy entry contributes exactly zero.
        p_sto_pos_total = sum(self.vars["p_sto_pos"])
        p_sto_neg_total = sum(self.vars["p_sto_neg"])
        p_pv = self.param_pv_forecast

        p_nom_inverter_output, p_nom_inverter_input = self._hybrid_inverter_ac_caps()
        # The cap this problem is built with, read back by the battery-first import
        # floor on every solve, so the pv_inverter_model fallback (which reads the CEC
        # inverter table) runs once per build, not once per solve.
        self._hybrid_ac_output_cap = p_nom_inverter_output

        # Optional exact piecewise-linear AC<->DC transfer curves (issue #746). A
        # direction with a curve ignores its scalar efficiency entirely, so the scalar
        # (and any limit derived from it) is only read for a scalar direction.
        curve_dc_ac = self._inverter_power_curve("inverter_power_curve_dc_ac", "dc_ac")
        curve_ac_dc = self._inverter_power_curve("inverter_power_curve_ac_dc", "ac_dc")
        if curve_dc_ac is None:
            eff_dc_ac = self.plant_conf.get("inverter_efficiency_dc_ac", 1.0)
            p_dc_ac_max = p_nom_inverter_output / eff_dc_ac
        if curve_ac_dc is None:
            eff_ac_dc = self.plant_conf.get("inverter_efficiency_ac_dc", 1.0)
            p_ac_dc_max = p_nom_inverter_input * eff_ac_dc

        n = self.num_timesteps

        # Define Internal Variables
        # We define them here and attach to self.vars so they persist for result extraction
        p_dc_ac = cp.Variable(n, nonneg=True, name="p_dc_ac")
        p_ac_dc = cp.Variable(n, nonneg=True, name="p_ac_dc")
        is_dc_sourcing = cp.Variable(n, boolean=True, name="is_dc_sourcing")

        self.vars["p_dc_ac"] = p_dc_ac
        self.vars["p_ac_dc"] = p_ac_dc
        self.vars["is_dc_sourcing"] = is_dc_sourcing

        # Power Balance Constraints (Vectorized)

        # DC Bus Balance
        if self.plant_conf["compute_curtailment"]:
            e_dc_balance = (p_pv - p_pv_curtailment + p_sto_pos_total + p_sto_neg_total) - (
                p_dc_ac - p_ac_dc
            )
        else:
            e_dc_balance = (p_pv + p_sto_pos_total + p_sto_neg_total) - (p_dc_ac - p_ac_dc)

        # battery_active_power_loss comes off the DC bus, outside the inverter
        # curve: the curve only sees the net DC power, so it cannot tell PV alone
        # from PV plus a little battery.
        loss = self._battery_active_loss()
        if loss is not None:
            e_dc_balance = e_dc_balance - loss

        constraints.append(e_dc_balance == 0)

        # An empty/absent curve keeps the scalar efficiency of that direction, so
        # with both curves absent the expressions and constraints below are exactly
        # the legacy ones. A curve is an EQUALITY between the AC-side power and the
        # DC-side variable (p_dc_ac / p_ac_dc): never an inequality, which would let
        # the solver import extra AC that no DC power accounts for. A genuine
        # dead zone (AC input that reaches the DC bus as 0 W, e.g. 50 W -> 0 W) is a
        # flat segment of that equality: the AC is consumed as inverter losses.
        if curve_dc_ac is None:
            ac_out = p_dc_ac * eff_dc_ac
        else:
            ac_out = self._add_inverter_pwl_transfer(
                constraints, "inv_curve_dc_ac", p_dc_ac, curve_dc_ac, is_dc_sourcing
            )
        if curve_ac_dc is None:
            ac_in = p_ac_dc * (1.0 / eff_ac_dc)
        else:
            ac_in = self._add_inverter_pwl_transfer(
                constraints, "inv_curve_ac_dc", p_ac_dc, curve_ac_dc, 1 - is_dc_sourcing
            )

        # AC Bus Balance
        # p_hybrid == converted_DC_to_AC - converted_AC_to_DC
        constraints.append(p_hybrid_inverter == ac_out - ac_in)

        # Enforce Binary Logic (Cannot source and sink DC simultaneously).
        # A curved direction is limited on its AC side (the curve's last AC point
        # is enforced by the transfer segments); a scalar direction keeps the
        # legacy DC-side bound.
        if curve_ac_dc is None:
            constraints.append(p_ac_dc <= (1 - is_dc_sourcing) * p_ac_dc_max)
        else:
            constraints.append(ac_in <= (1 - is_dc_sourcing) * p_nom_inverter_input)
        if curve_dc_ac is None:
            constraints.append(p_dc_ac <= is_dc_sourcing * p_dc_ac_max)
        else:
            constraints.append(ac_out <= is_dc_sourcing * p_nom_inverter_output)

        # Stress Cost
        if inv_stress_conf and inv_stress_conf["active"]:
            seg_params = self._build_stress_segments(
                inv_stress_conf["max_power"],
                inv_stress_conf["unit_cost"],
                inv_stress_conf["segments"],
            )
            self._add_stress_constraints(
                constraints,
                p_hybrid_inverter,  # Power expression
                inv_stress_conf["vars"],  # Stress variable
                seg_params,
            )

    def _add_per_inverter_constraints(self, constraints, inv_stress_conf):
        """Add the DC bus, AC conversion and caps of every inverter above one (#1150).

        Reads only ``self.inverter_specs``. Per inverter: DC bus ``pv - curtailment +
        its batteries == p_dc_ac - p_ac_dc``, AC output ``p_inverter == ac_out - ac_in``
        (scalar efficiency or curve, the same expressions as the one-inverter builder),
        and per-direction caps gated by one direction binary: its own (hybrid, battery
        only with 2+ batteries), the direction binary of its single battery (battery
        only), or none (PV only: no AC input at all, and no first-segment gate). An
        inverter with nothing active is pinned to 0 W. The internal variables live
        under ``vars["inverter_internals"]`` so the relaxed retry snapshot covers them.
        """
        n = self.num_timesteps
        p_sto_pos = self.vars["p_sto_pos"]
        p_sto_neg = self.vars["p_sto_neg"]
        internals = []
        for i, spec in enumerate(self.inverter_specs):
            p_inv = self.vars["p_inverter"][i]
            store = {}
            internals.append(store)
            if spec["shape"] == "inert":
                constraints.append(p_inv == 0)
                continue
            has_batt = bool(spec["batteries"])
            curt = self.vars["p_pv_curtailment_inv"][i]
            spill = self.vars["p_pv_spill_inv"][i]
            p_dc_ac = cp.Variable(n, nonneg=True, name=f"p_dc_ac_{i}")
            store["p_dc_ac"] = p_dc_ac
            p_ac_dc = None
            if has_batt:
                p_ac_dc = cp.Variable(n, nonneg=True, name=f"p_ac_dc_{i}")
                store["p_ac_dc"] = p_ac_dc
            loss = self._battery_active_loss(spec["batteries"])
            gate = None
            # A battery discharging less than its battery_active_power_loss draws from the
            # AC side, so with a loss E[k] no longer tells the direction of the inverter.
            if spec["binary"] == "own" or loss is not None:
                gate = cp.Variable(n, boolean=True, name=f"is_dc_sourcing_{i}")
                store["is_dc_sourcing"] = gate
            elif spec["binary"] == "battery":
                # E[k] is 1 while battery k discharges, i.e. while DC flows to AC, so
                # it is the DC-to-AC gate of the inverter this battery is alone on.
                gate = self.vars["E"][spec["batteries"][0]]

            # DC bus: PV (less curtailment) and the batteries on this inverter
            dc_in = sum(p_sto_pos[k] + p_sto_neg[k] for k in spec["batteries"])
            if loss is not None:
                dc_in = dc_in - loss
            if spec["has_pv"]:
                dc_in = dc_in + self.param_pv_inv[i]
            if curt is not None:
                dc_in = dc_in - curt
                constraints.append(curt <= self.param_pv_inv[i])
            if spill is not None:
                dc_in = dc_in - spill
                constraints.append(spill <= self.param_pv_inv[i])
                # A battery on an inverter that is spilling PV never discharges: its output
                # would only displace PV that is being thrown away at the cap, so the plan
                # could otherwise cycle the battery to shrink the priced spill. E[k] is 1
                # while battery k discharges; no new binary.
                for k in spec["batteries"]:
                    constraints.append(
                        spill <= cp.multiply(self.param_pv_inv[i], 1 - self.vars["E"][k])
                    )
            constraints.append(dc_in == (p_dc_ac - p_ac_dc if has_batt else p_dc_ac))

            # AC conversion. A curve is an equality, as in the one-inverter builder.
            curve_dc_ac, curve_ac_dc = spec["curve_dc_ac"], spec["curve_ac_dc"]
            if curve_dc_ac is None:
                ac_out = p_dc_ac * spec["eff_dc_ac"]
            else:
                ac_out = self._add_inverter_pwl_transfer(
                    constraints,
                    f"inv_curve_dc_ac_{i}",
                    p_dc_ac,
                    curve_dc_ac,
                    1 if gate is None else gate,
                    store=store,
                )
            ac_in = 0
            if has_batt and curve_ac_dc is None:
                ac_in = p_ac_dc * (1.0 / spec["eff_ac_dc"])
            elif has_batt:
                ac_in = self._add_inverter_pwl_transfer(
                    constraints, f"inv_curve_ac_dc_{i}", p_ac_dc, curve_ac_dc, 1 - gate, store=store
                )
            constraints.append(p_inv == ac_out - ac_in)
            if has_batt:
                store["ac_in"] = ac_in  # read by the curtailment tie-break in the objective

            # Caps: a curved direction is limited on its AC side, a scalar one on its DC
            # side. Caps and efficiencies are Python constants, so everything stays DPP.
            if has_batt and curve_ac_dc is None:
                constraints.append(p_ac_dc <= (1 - gate) * (spec["cap_in"] * spec["eff_ac_dc"]))
            elif has_batt:
                constraints.append(ac_in <= (1 - gate) * spec["cap_in"])
            if curve_dc_ac is None:
                dc_limit = spec["cap_out"] / spec["eff_dc_ac"]
                constraints.append(p_dc_ac <= (dc_limit if gate is None else gate * dc_limit))
            else:
                constraints.append(
                    ac_out <= (spec["cap_out"] if gate is None else gate * spec["cap_out"])
                )

            stress_conf = inv_stress_conf[i] if inv_stress_conf else None
            if stress_conf and stress_conf["active"]:
                seg_params = self._build_stress_segments(
                    stress_conf["max_power"], stress_conf["unit_cost"], stress_conf["segments"]
                )
                self._add_stress_constraints(constraints, p_inv, stress_conf["vars"], seg_params)
        self.vars["inverter_internals"] = internals

    def _setup_inverter_stress_cost(self, i: int, spec: dict) -> dict:
        """Stress config of inverter ``i`` above one inverter (#1150).

        Like _setup_battery_stress_cost: the already-resolved per-inverter cost, the
        shared inverter_stress_segments knob and an index-qualified variable name. The
        full-load power is the larger cap for an inverter with a battery and the output
        cap for a PV-only one (its AC input is fixed to 0). An inert inverter is inactive.
        """
        max_power = max(spec["cap_out"], spec["cap_in"]) if spec["batteries"] else spec["cap_out"]
        active = spec["shape"] != "inert" and spec["stress_cost"] > 0 and max_power > 0
        stress_cost_var = None
        if active:
            stress_cost_var = cp.Variable(
                self.num_timesteps, nonneg=True, name=f"inv_stress_cost_{i}"
            )
        return {
            "active": active,
            "vars": stress_cost_var,
            "unit_cost": spec["stress_cost"],
            "max_power": max_power,
            "segments": self.plant_conf.get("inverter_stress_segments", 10),
        }

    @staticmethod
    def _inverter_max_efficiency(spec: dict) -> float:
        """Highest DC-to-AC efficiency of an inverter: the scalar, or the curve's best point."""
        curve = spec["curve_dc_ac"]
        if curve is None:
            return spec["eff_dc_ac"]
        return max(ac / dc for ac, dc in zip(*curve, strict=True) if dc > 0)

    def _inverter_pv_ac_output(self, pv_inv: list) -> np.ndarray:
        """The most AC power the PV of all inverters can deliver, per time step (#1150).

        Per PV inverter the AC output of its PV alone: ``pv * eff`` for a scalar
        efficiency, or the highest AC power on the DC-to-AC curve whose DC input does not
        exceed the PV (DC is non-decreasing along the curve, so a flat DC stretch gives
        its highest AC, and the value is capped at the last AC point), then at the AC
        output cap.
        """
        total = np.zeros(self.num_timesteps)
        for spec, pv in zip(self.inverter_specs, pv_inv, strict=True):
            if pv is None:
                continue
            total += self._inverter_ac_reach(spec, pv)
        return total

    def _multi_inverter_pv_recovery_power(
        self, pv_inv: list, low_batteries: list[int]
    ) -> tuple[
        np.ndarray,
        dict[int, np.ndarray] | None,
        list[tuple[list[int], np.ndarray]] | None,
        list[tuple[dict, np.ndarray]] | None,
    ]:
        """Maximum chargeable PV power through the inverter paths above one inverter.

        PV-only inverters contribute their converted AC output, which must then
        pass through the battery inverter's AC-to-DC path. A hybrid inverter's
        PV can instead charge its attached battery directly; PV needed to serve
        any load not covered by grid import or PV-only inverters is reserved for
        DC-to-AC conversion first. The result is an input-side DC power ceiling
        for the no-grid recovery feasibility check.
        """
        n = self.num_timesteps
        load = np.maximum(np.asarray(self.param_load_forecast.value, dtype=float), 0.0)
        grid = self._prepare_power_limit_array(
            self.plant_conf.get("maximum_power_from_grid", 9000),
            "maximum_power_from_grid",
            n,
        )
        pv_dc = [
            np.zeros(n) if pv is None else np.maximum(np.asarray(pv, dtype=float), 0.0)
            for pv in pv_inv
        ]
        active_inverter_paths = [
            (index, spec, pv_dc[index])
            for index, spec in enumerate(self.inverter_specs)
            if spec["shape"] != "inert"
        ]
        if not active_inverter_paths:
            return np.zeros(n), None, None, None

        if all(
            spec["curve_dc_ac"] is None or spec["shape"] in {"pv_only", "hybrid", "battery_only"}
            for _index, spec, _pv in active_inverter_paths
        ):
            # The recovery MILP can allocate scalar-efficiency inverter paths
            # directly, including curved AC-to-DC charger paths, direct hybrid
            # PV, and hybrid DC-to-AC curves.
            # Pass raw PV as a safe individual-reach upper bound; the joint
            # model applies conversion losses and shared inverter caps exactly.
            return (
                np.sum([pv for _index, _spec, pv in active_inverter_paths], axis=0),
                None,
                None,
                [(spec, pv) for _index, spec, pv in active_inverter_paths],
            )

        pv_only_ac = np.zeros(n)
        direct_hybrids = []
        recovery_batteries = set(low_batteries)
        battery_charge_power_limits = {k: np.zeros(n) for k in low_batteries}
        inverter_charge_power_limits = {}
        for inverter_index, (spec, pv) in enumerate(zip(self.inverter_specs, pv_dc, strict=True)):
            if spec["shape"] == "inert":
                continue
            if not spec["has_pv"]:
                continue
            if spec["shape"] == "hybrid" and recovery_batteries.intersection(spec["batteries"]):
                direct_hybrids.append((inverter_index, spec, pv))
            else:
                pv_only_ac += self._inverter_ac_reach(spec, pv)

        # Serve load from PV-only inverters and permitted grid imports first;
        # this leaves each hybrid's remaining PV available for direct battery
        # charging after accounting for the DC input needed for its AC load.
        ac_backed_load = pv_only_ac + grid
        ac_surplus = np.minimum(pv_only_ac, np.maximum(ac_backed_load - load, 0.0))
        remaining_load = np.maximum(load - ac_backed_load, 0.0)
        direct_hybrid_dc = np.zeros(n)
        direct_hybrids.sort(key=lambda item: self._inverter_max_efficiency(item[1]), reverse=True)
        for inverter_index, spec, pv in direct_hybrids:
            output = self._inverter_ac_reach(spec, pv)
            ac_to_load = np.minimum(remaining_load, output)
            if spec["curve_dc_ac"] is None:
                eff = float(spec["eff_dc_ac"])
                dc_for_load = np.divide(
                    ac_to_load,
                    eff,
                    out=np.zeros_like(ac_to_load),
                    where=eff > 0,
                )
            else:
                ac_points, dc_points = spec["curve_dc_ac"]
                dc_for_load = np.interp(ac_to_load, ac_points, dc_points)
            direct_charge = np.maximum(pv - dc_for_load, 0.0)
            direct_hybrid_dc += direct_charge
            inverter_charge_power_limits[inverter_index] = direct_charge.copy()
            for k in recovery_batteries.intersection(spec["batteries"]):
                battery_charge_power_limits[k] += direct_charge
            remaining_load = np.maximum(remaining_load - output, 0.0)

        chargers = []
        charger_indices = []
        for inverter_index, spec in enumerate(self.inverter_specs):
            if (
                not spec["batteries"]
                or not recovery_batteries.intersection(spec["batteries"])
                or spec["cap_in"] <= 0
            ):
                continue
            chargers.append(spec)
            charger_indices.append(inverter_index)
        battery_dc = self._inverter_ac_to_dc_fleet_reach(ac_surplus, chargers)
        for inverter_index, spec in zip(charger_indices, chargers, strict=True):
            battery_dc_for_inverter = self._inverter_ac_to_dc_fleet_reach(ac_surplus, [spec])
            inverter_charge_power_limits[inverter_index] = (
                inverter_charge_power_limits.get(inverter_index, np.zeros(n))
                + battery_dc_for_inverter
            )
            for k in recovery_batteries.intersection(spec["batteries"]):
                battery_charge_power_limits[k] += battery_dc_for_inverter

        battery_charge_group_limits = [
            (
                sorted(recovery_batteries.intersection(spec["batteries"])),
                inverter_charge_power_limits[inverter_index],
            )
            for inverter_index, spec in enumerate(self.inverter_specs)
            if inverter_index in inverter_charge_power_limits
            and recovery_batteries.intersection(spec["batteries"])
        ]
        return (
            direct_hybrid_dc + battery_dc,
            battery_charge_power_limits,
            battery_charge_group_limits,
            None,
        )

    def _inverter_ac_to_dc_fleet_reach(
        self, ac_available: np.ndarray, chargers: list
    ) -> np.ndarray:
        """Maximize DC battery input from shared AC across battery inverters.

        Scalar converters use their configured efficiency and input cap. Curved
        converters use the same ordered piecewise-linear transfer as the main
        optimizer, so an AC allocation at a high-efficiency segment is neither
        missed nor over-credited.
        """
        n_steps = len(ac_available)
        if not chargers:
            return np.zeros(n_steps)
        if len(chargers) == 1:
            spec = chargers[0]
            ac_input = np.minimum(ac_available, float(spec["cap_in"]))
            curve = spec["curve_ac_dc"]
            if curve is None:
                return ac_input * float(spec["eff_ac_dc"])
            return np.interp(ac_input, curve[0], curve[1])
        if all(spec["curve_ac_dc"] is None for spec in chargers):
            left = np.maximum(np.asarray(ac_available, dtype=float), 0.0)
            delivered = np.zeros(n_steps)
            for spec in sorted(chargers, key=lambda item: item["eff_ac_dc"], reverse=True):
                ac_input = np.minimum(left, float(spec["cap_in"]))
                delivered += ac_input * float(spec["eff_ac_dc"])
                left = np.maximum(left - ac_input, 0.0)
            return delivered

        # Curved converters can have increasing segment efficiency, so a greedy
        # split of shared AC is not exact. Solve one small sparse MILP for all
        # timesteps, with one ordered segment-fill sequence per inverter.
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix

        layouts = []
        n_vars = 0
        for spec in chargers:
            curve = spec["curve_ac_dc"]
            if curve is None:
                layouts.append({"spec": spec, "ac_start": n_vars})
                n_vars += n_steps
                continue
            n_segments = len(curve[0]) - 1
            layout = {"spec": spec, "u_start": n_vars, "segments": n_segments}
            n_vars += n_segments * n_steps
            layout["binary_start"] = n_vars
            n_vars += max(0, n_segments - 1) * n_steps
            layouts.append(layout)

        objective = np.zeros(n_vars)
        lower = np.zeros(n_vars)
        upper = np.ones(n_vars)
        integrality = np.zeros(n_vars, dtype=int)
        row_indices = []
        col_indices = []
        coefficients = []
        row_upper = []

        def add_upper_row(row: dict[int, float], limit: float) -> None:
            row_index = len(row_upper)
            for column, value in row.items():
                if value:
                    row_indices.append(row_index)
                    col_indices.append(column)
                    coefficients.append(value)
            row_upper.append(float(limit))

        for layout in layouts:
            spec = layout["spec"]
            if "ac_start" in layout:
                ac_start = layout["ac_start"]
                for t in range(n_steps):
                    upper[ac_start + t] = float(spec["cap_in"])
                    objective[ac_start + t] = -float(spec["eff_ac_dc"])
            else:
                ac_points, dc_points = spec["curve_ac_dc"]
                ac_widths = np.diff(ac_points)
                dc_widths = np.diff(dc_points)
                u_start = layout["u_start"]
                binary_start = layout["binary_start"]
                for segment in range(layout["segments"]):
                    for t in range(n_steps):
                        objective[u_start + segment * n_steps + t] = -float(dc_widths[segment])
                for segment in range(max(0, layout["segments"] - 1)):
                    for t in range(n_steps):
                        binary = binary_start + segment * n_steps + t
                        integrality[binary] = 1
                for t in range(n_steps):
                    add_upper_row(
                        {
                            u_start + segment * n_steps + t: float(ac_widths[segment])
                            for segment in range(layout["segments"])
                        },
                        float(spec["cap_in"]),
                    )
                    for segment in range(layout["segments"] - 1):
                        binary = binary_start + segment * n_steps + t
                        current = u_start + segment * n_steps + t
                        next_segment = u_start + (segment + 1) * n_steps + t
                        add_upper_row({next_segment: 1.0, binary: -1.0}, 0.0)
                        add_upper_row({binary: 1.0, current: -1.0}, 0.0)

        for t in range(n_steps):
            ac_row = {}
            for layout in layouts:
                spec = layout["spec"]
                if "ac_start" in layout:
                    ac_row[layout["ac_start"] + t] = 1.0
                else:
                    ac_points = spec["curve_ac_dc"][0]
                    for segment, width in enumerate(np.diff(ac_points)):
                        ac_row[layout["u_start"] + segment * n_steps + t] = float(width)
            add_upper_row(ac_row, max(0.0, float(ac_available[t])))

        matrix = coo_matrix(
            (coefficients, (row_indices, col_indices)), shape=(len(row_upper), n_vars)
        ).tocsr()
        timeout = utils.bounded_solver_option(
            "lp_solver_timeout", self.optim_conf.get("lp_solver_timeout", 180), 180, self.logger
        )
        result = milp(
            objective,
            integrality=integrality,
            bounds=Bounds(lower, upper),
            constraints=LinearConstraint(
                matrix, np.full(len(row_upper), -np.inf), np.asarray(row_upper)
            ),
            options={"mip_rel_gap": 0.0, "time_limit": min(float(timeout), 10.0)},
        )
        if result.x is None:
            self.logger.warning(
                "Could not determine curved battery-inverter PV reach; treating it as zero."
            )
            return np.zeros(n_steps)

        delivered = np.zeros(n_steps)
        for layout in layouts:
            spec = layout["spec"]
            if "ac_start" in layout:
                ac_start = layout["ac_start"]
                delivered += result.x[ac_start : ac_start + n_steps] * float(spec["eff_ac_dc"])
                continue
            dc_widths = np.diff(spec["curve_ac_dc"][1])
            for segment in range(layout["segments"]):
                start = layout["u_start"] + segment * n_steps
                delivered += result.x[start : start + n_steps] * float(dc_widths[segment])
        return delivered

    @staticmethod
    def _inverter_ac_reach(spec: dict, dc: np.ndarray | float) -> np.ndarray:
        """The most AC power an inverter can deliver from ``dc`` W on its DC bus.

        ``dc * eff`` for a scalar efficiency, or the highest AC power on the DC-to-AC
        curve whose DC input does not exceed ``dc`` (DC is non-decreasing along the
        curve, so a flat DC stretch gives its highest AC, and the value is capped at
        the last AC point), then at the AC output cap. ``spec`` needs ``curve_dc_ac``,
        ``eff_dc_ac`` and ``cap_out``.
        """
        dc = np.asarray(dc, dtype=float)
        curve = spec["curve_dc_ac"]
        ac = spec["eff_dc_ac"] * dc if curve is None else np.interp(dc, curve[1], curve[0])
        return np.minimum(ac, spec["cap_out"])

    def _battery_first_import_floor(self) -> np.ndarray:
        """Grid import per step that no schedule can avoid, for the battery-first penalty (#1253).

        The load above the most AC power PV and every battery at full discharge can
        put on the bus: ``max(0, load - reach)``. Battery k reaches
        ``min(discharge_power_max, availability ceiling)``, the bounds its
        discharge has in the model, less its battery_active_power_loss. That reach goes
        straight to the bus on an AC-coupled system, joins the PV on the DC bus of the one
        hybrid inverter (converted, then capped at ``inverter_ac_output_max``), and above
        one inverter joins the PV of the inverter it sits on, each inverter converted and
        capped on its own.

        Every term is an upper bound on what the plant can deliver, so the floor
        never exceeds the import the step needs and the penalty still prices any
        import the battery could have replaced. Deferrable loads (decision
        variables) and limits that depend on the plan (ramp rates, the discharge
        energy budget, a battery too empty to hold full power for the step) are
        left out: they can only make the floor smaller than exact, never larger.
        Reads this solve's Parameter values and the cap the hybrid builder used, so it
        runs after the build.
        """
        n = self.num_timesteps
        batt_conf = self._battery_conf_as_lists()
        reach = [
            np.maximum(
                np.minimum(
                    float(self.param_battery_discharge_power_max[k].value),
                    np.asarray(self.param_batt_discharge_ceiling[k].value, dtype=float),
                )
                - batt_conf["active_power_loss"][k],
                0.0,
            )
            for k in range(self.n_batt)
        ]
        if self.n_inv > 1:
            deliverable = np.zeros(n)
            for i, spec in enumerate(self.inverter_specs):
                if spec["shape"] == "inert":
                    continue
                dc = sum((reach[k] for k in spec["batteries"]), np.zeros(n))
                if spec["has_pv"]:
                    dc = dc + np.asarray(self.param_pv_inv[i].value, dtype=float)
                deliverable += self._inverter_ac_reach(spec, dc)
        else:
            dc = np.asarray(self.param_pv_forecast.value, dtype=float) + sum(reach, np.zeros(n))
            if self.plant_conf["inverter_is_hybrid"]:
                curve = self._inverter_power_curve("inverter_power_curve_dc_ac", "dc_ac")
                spec = {
                    "curve_dc_ac": curve,
                    "eff_dc_ac": self.plant_conf.get("inverter_efficiency_dc_ac", 1.0),
                    # The cap the problem was built with (the floor runs after the build).
                    "cap_out": self._hybrid_ac_output_cap,
                }
                deliverable = self._inverter_ac_reach(spec, dc)
            else:
                deliverable = dc
        p_load = np.asarray(self.param_load_forecast.value, dtype=float)
        return np.maximum(p_load - deliverable, 0.0)

    def _add_battery_constraints(self, constraints, batt_stress_conf):
        """Add all battery-related constraints (Vectorized).

        #610: replicated per battery, k in range(self.n_batt) - this method
        only runs when set_use_battery is True (the early return below), so
        every list read here (self.vars["p_sto_pos"], etc.) is the real
        per-battery list, never the off-case single dummy. batt_stress_conf is
        a list of one per-battery stress config dict (see
        _setup_battery_stress_cost), aligned index-for-index with the battery
        lists. Two things stay a SINGLE shared quantity across the whole
        fleet, not per-battery: "D" (grid direction - one grid connection)
        and the battery-first priority gate/penalty (#610: gates on
        AGGREGATE stored energy vs aggregate minimum).
        """
        if not self.optim_conf["set_use_battery"]:
            return

        p_sto_pos = self.vars["p_sto_pos"]
        p_sto_neg = self.vars["p_sto_neg"]
        E = self.vars["E"]  # Binary per battery: 1=Discharge, 0=Charge
        D = self.vars["D"]  # Binary: 1=Import, 0=Export (shared - one grid connection)
        p_pv = self.param_pv_forecast

        batt_conf = self._battery_conf_as_lists()
        cap_list = batt_conf["cap"]
        eff_dis_list = batt_conf["eff_dis"]
        eff_chg_list = batt_conf["eff_chg"]
        soc_min_list = batt_conf["soc_min"]
        soc_max_list = batt_conf["soc_max"]

        # Grid Interaction Constraints (shared: one grid connection for the
        # whole fleet, so these sum battery power over k).

        # No charge from grid: total battery charge power cannot exceed PV production
        if self.optim_conf.get("set_nocharge_from_grid", False):
            constraints.append(sum(p_sto_neg) + p_pv >= 0)

        # No discharge to grid: prevent battery energy from reaching the grid. Hybrid inverters
        # prioritise PV to the load, so the battery cannot discharge while PV exports (strict E<=D, #796).
        # AC-coupled systems can, so E<=D wrongly forbids battery-to-load during export and makes the
        # solve infeasible when a large SoC must be shed (#936). For them bound grid export to the PV
        # *surplus* (max(0, PV - load), param_export_ceiling), not raw PV: bounding by raw PV lets the
        # battery cover the entire load and free PV for export, i.e. battery-to-grid through a PV detour
        # (#795, reintroduced by #981). Bounding by the surplus blocks battery-to-grid while still
        # allowing battery-to-load.
        if self.optim_conf["set_nodischarge_to_grid"]:
            if self.n_inv > 1:
                # Above one inverter E<=D is not used (a hybrid may export PV while another
                # inverter's battery discharges): export is bounded by the AC the PV can
                # deliver less the load, as for AC-coupled systems.
                constraints.append(self.vars["p_grid_neg"] + self.param_export_ceiling >= 0)
                curt_vars = self.vars["p_pv_curtailment_inv"]
                spill_vars = self.vars["p_pv_spill_inv"]
                if any(c is not None for c in curt_vars + spill_vars):
                    # Curtailed or spilled PV cannot be exported either: through each
                    # inverter's best efficiency, so the bound never cuts an export that
                    # can happen.
                    pv_ac = 0
                    for spec, pv, curt, spill in zip(
                        self.inverter_specs, self.param_pv_inv, curt_vars, spill_vars, strict=True
                    ):
                        if pv is not None:
                            net = pv if curt is None else pv - curt
                            net = net if spill is None else net - spill
                            pv_ac = pv_ac + self._inverter_max_efficiency(spec) * net
                    constraints.append(self.vars["p_grid_neg"] + pv_ac >= 0)
            elif self.plant_conf["inverter_is_hybrid"]:
                for k in range(self.n_batt):
                    constraints.append(E[k] <= D)
            else:
                constraints.append(self.vars["p_grid_neg"] + self.param_export_ceiling >= 0)
                if self.plant_conf["compute_curtailment"]:
                    # Curtailed PV cannot be exported either. This stays a SEPARATE bound:
                    # folding p_pv_curtailment into the surplus ceiling would additionally
                    # cap curtailment itself at the surplus, an unrelated restriction that
                    # removes legitimate curtailment freedom (it may exceed the surplus)
                    # and breaks the #342 tie-break placement. Together the two bounds give
                    # export <= min(surplus, PV - curtailment), which is what we want.
                    constraints.append(
                        self.vars["p_grid_neg"] + p_pv - self.vars["p_pv_curtailment"] >= 0
                    )

        # Per-battery constraints. current_stored_energy_list is kept around
        # for the aggregate battery-first gate below. This SOC recursion is
        # hand-duplicated a second time in _build_results_dataframe (there in
        # numpy space over realized values, here as CVXPY expressions) and
        # must stay in lockstep with it.
        current_stored_energy_list = []
        for k in range(self.n_batt):
            cap = cap_list[k]
            eff_dis = eff_dis_list[k]
            eff_chg = eff_chg_list[k]
            max_dis = self.param_battery_discharge_power_max[k]
            max_chg = self.param_battery_charge_power_max[k]  # nonneg cp.Parameter
            soc_init_k = self.param_soc_init[k]
            soc_final_k = self.param_soc_final[k]
            soc_low_recovered_k = self.vars["soc_low_recovered"][k]
            soc_high_recovered_k = self.vars["soc_high_recovered"][k]
            min_energy = soc_min_list[k] * cap
            max_energy = soc_max_list[k] * cap
            recovery_margin = max(cap * 1e-6, 1e-3)
            recovery_big_m_low = cap - min_energy + recovery_margin
            recovery_big_m_high = max_energy + recovery_margin

            # Dynamic Power Limits (Ramp Rate) - each battery against ITS OWN power max
            if self.optim_conf["set_battery_dynamic"]:
                # Use slicing for vectorized ramp constraints: var[t+1] - var[t]
                # p_sto_pos ramp
                ramp_up_limit = self.time_step * self.optim_conf["battery_dynamic_max"] * max_dis
                ramp_down_limit = self.time_step * self.optim_conf["battery_dynamic_min"] * max_dis

                diff_pos = p_sto_pos[k][1:] - p_sto_pos[k][:-1]
                constraints.append(diff_pos <= ramp_up_limit)
                constraints.append(diff_pos >= ramp_down_limit)

                # p_sto_neg ramp (Note: p_sto_neg is negative, max_chg is positive magnitude)
                ramp_up_limit_neg = (
                    self.time_step * self.optim_conf["battery_dynamic_max"] * max_chg
                )
                ramp_down_limit_neg = (
                    self.time_step * self.optim_conf["battery_dynamic_min"] * max_chg
                )

                diff_neg = p_sto_neg[k][1:] - p_sto_neg[k][:-1]
                constraints.append(diff_neg <= ramp_up_limit_neg)
                constraints.append(diff_neg >= ramp_down_limit_neg)

            # battery_active_power_loss: battery k only charges or discharges in a
            # step where batt_active[k] is 1, and pays the loss in those steps.
            batt_active_k = self.vars.get("batt_active", [None] * self.n_batt)[k]
            if batt_active_k is not None:
                constraints.append(p_sto_pos[k] <= cp.multiply(max_dis, batt_active_k))
                constraints.append(-p_sto_neg[k] <= cp.multiply(max_chg, batt_active_k))

            # Power & Binary Constraints
            # Discharge limit based on binary E[k]
            constraints.append(p_sto_pos[k] <= max_dis * E[k])

            # Charge limit based on binary E[k] (1-E[k])
            # p_sto_neg[k] >= -max * (1-E[k])  --> (p_sto_neg is negative)
            constraints.append(p_sto_neg[k] >= -max_chg * (1 - E[k]))

            # Availability window (EV / V2G): per-timestep power ceilings.
            # Redundant at their defaults (the plain power limits); zero while
            # the battery is not connected, which freezes its SoC.
            constraints.append(p_sto_pos[k] <= self.param_batt_discharge_ceiling[k])
            constraints.append(p_sto_neg[k] >= -self.param_batt_charge_ceiling[k])
            # Energy delivered by this battery over the horizon (Wh, battery side)
            constraints.append(
                (
                    cp.sum(p_sto_pos[k]) * (self.time_step / eff_dis)
                    if self._shortened_hours is None
                    else self._step_energy_sum(p_sto_pos[k]) / eff_dis
                )
                <= self.param_batt_discharge_energy_max[k]
            )

            # SOC Constraints (Vectorized Accumulation)

            # Calculate Energy Change per timestep (kWh)
            # Energy out = p_sto_pos / eff_dis
            # Energy in  = p_sto_neg * eff_chg  (p_sto_neg is negative, so this adds negative energy)
            power_flow = (p_sto_pos[k] * (1 / eff_dis)) + (p_sto_neg[k] * eff_chg)
            energy_change = self._step_energy(power_flow)

            # Calculate Cumulative Energy used/added
            cumulative_energy = cp.cumsum(energy_change)

            # Battery-side self-discharge is a fixed drain (W * h = Wh). If it
            # cannot be covered by charging, allow a penalised SOC-minimum
            # shortfall bounded by cumulative self-discharge. The optimizer
            # recharges when that is preferable, while an unavailable battery
            # does not make the problem infeasible.
            self_discharge_power = float(batt_conf["self_discharge_power"][k] or 0)
            self_discharge_energy = None
            self_discharge_unserved = None
            self_discharge_depleted = None
            self_discharge_floor_shortfall = None
            if self_discharge_power > 0:
                # Per-step drain: a shortened first step drains only for its own duration.
                requested_drain_wh = np.broadcast_to(
                    self_discharge_power * self._step_hours(), (self.num_timesteps,)
                ).astype(float)
                self_discharge_energy = requested_drain_wh
                self_discharge_unserved = cp.Variable(
                    self.num_timesteps,
                    nonneg=True,
                    name=f"self_discharge_unserved_{k}",
                )
                self_discharge_depleted = cp.Variable(
                    self.num_timesteps,
                    boolean=True,
                    name=f"self_discharge_depleted_{k}",
                )
                self.vars.setdefault("battery_self_discharge_unserved", [None] * self.n_batt)
                self.vars["battery_self_discharge_unserved"][k] = self_discharge_unserved
                constraints.append(
                    self_discharge_unserved
                    <= cp.multiply(requested_drain_wh, self_discharge_depleted)
                )
                self_discharge_floor_shortfall = cp.Variable(
                    self.num_timesteps,
                    nonneg=True,
                    name=f"self_discharge_soc_min_shortfall_{k}",
                )
                self.vars.setdefault("battery_self_discharge_min_shortfall", [None] * self.n_batt)
                self.vars["battery_self_discharge_min_shortfall"][k] = (
                    self_discharge_floor_shortfall
                )
                constraints.append(
                    self_discharge_floor_shortfall <= np.cumsum(self_discharge_energy)
                )

            # SOC State (Wh) at every timestep t
            # SOC_t = SOC_init - Cumulative_Change
            # (Subtracting because positive flow is Discharge/Depletion)
            current_stored_energy = (soc_init_k * cap) - cumulative_energy
            if self_discharge_energy is not None:
                current_stored_energy -= cp.cumsum(self_discharge_energy - self_discharge_unserved)
                # If the requested draw would take stored energy below zero, the
                # empty-battery indicator permits only the unavailable part of the
                # draw. Otherwise the indicator is zero and the full draw applies.
                constraints.append(
                    current_stored_energy
                    <= (max_energy + self.param_soc_high_gap[k]) * (1 - self_discharge_depleted)
                )
            current_stored_energy_list.append(current_stored_energy)

            # SOC-dependent charge power ceiling (issue #807).
            # Each row is [soc_threshold, power_max], both percentage/100 and
            # ascending by SOC: above soc_threshold the charge power is capped at
            # that much of battery_charge_power_max. Below the first threshold
            # the flat maximum applies. Absent the parameter nothing changes.
            derating = batt_conf["charge_derating"][k]
            if derating:
                # The limit follows the SOC a step STARTS at: charging within a
                # step must not tighten that same step's own ceiling.
                soc_at_step_start = cp.hstack([soc_init_k * cap, current_stored_energy[:-1]])
                # One indicator row per derating step; above[i, t] is 1 iff the
                # battery is at or past threshold i when step t starts.
                above = cp.Variable(
                    (len(derating), self.num_timesteps),
                    boolean=True,
                    name=f"soc_above_{k}",
                )
                ceiling = max_chg
                max_below = 1.0
                for i, (soc_threshold, power_max) in enumerate(derating):
                    threshold = soc_threshold * cap
                    # Big-M pins each indicator to the SOC, the same form as the
                    # recovery block below: cap as M, recovery_margin so the two
                    # sides cannot both hold at once.
                    constraints.append(soc_at_step_start >= threshold - cap * (1 - above[i]))
                    constraints.append(
                        soc_at_step_start <= threshold - recovery_margin + cap * above[i]
                    )
                    # Crossing this threshold costs the step down from the max
                    # that applied below it.
                    ceiling = ceiling - max_chg * (max_below - power_max) * above[i]
                    max_below = power_max
                # p_sto_neg is negative, so this caps the charge magnitude.
                constraints.append(p_sto_neg[k] >= -ceiling)

            # Min/Max SOC bounds with a single recovery transition.
            # Before recovery the trajectory stays on the initial out-of-band side.
            # After recovery the usual hard SOC limits apply and cannot be violated again.
            constraints.append(
                current_stored_energy
                + (
                    self_discharge_floor_shortfall
                    if self_discharge_floor_shortfall is not None
                    else 0.0
                )
                >= min_energy - self.param_soc_low_gap[k] * (1 - soc_low_recovered_k)
            )
            constraints.append(
                current_stored_energy
                <= max_energy + self.param_soc_high_gap[k] * (1 - soc_high_recovered_k)
            )
            constraints.append(soc_low_recovered_k[1:] >= soc_low_recovered_k[:-1])
            constraints.append(soc_high_recovered_k[1:] >= soc_high_recovered_k[:-1])
            constraints.append(soc_low_recovered_k <= self.param_soc_low_required[k])
            constraints.append(soc_high_recovered_k <= self.param_soc_high_required[k])
            constraints.append(soc_low_recovered_k[-1] == self.param_soc_low_required[k])
            constraints.append(soc_high_recovered_k[-1] == self.param_soc_high_required[k])
            # Before recovery, commanded discharge is forbidden, but standby
            # drain can still reduce the stored energy between steps.
            served_drain = (
                self_discharge_energy[1:] - self_discharge_unserved[1:]
                if self_discharge_energy is not None
                else 0.0
            )
            constraints.append(
                current_stored_energy[1:] + served_drain
                >= current_stored_energy[:-1]
                - recovery_big_m_low
                * (soc_low_recovered_k[:-1] + (1 - self.param_soc_low_required[k]))
            )
            constraints.append(
                current_stored_energy[1:]
                <= current_stored_energy[:-1]
                + recovery_big_m_high
                * (soc_high_recovered_k[:-1] + (1 - self.param_soc_high_required[k]))
            )
            constraints.append(
                current_stored_energy
                <= min_energy
                - recovery_margin
                + recovery_big_m_low * soc_low_recovered_k
                + recovery_big_m_low * (1 - self.param_soc_low_required[k])
            )
            constraints.append(
                current_stored_energy
                >= max_energy
                + recovery_margin
                - recovery_big_m_high * soc_high_recovered_k
                - recovery_big_m_high * (1 - self.param_soc_high_required[k])
            )

            # Final SOC Constraint
            # The total energy change over the whole horizon should match init -> final:
            # Total Sum of power flow * dt == (Init - Final) * Capacity.
            # Enforced softly (see SOC_FINAL_DEVIATION_PENALTY_FACTOR): the two non-negative
            # slacks absorb any unreachable remainder and are charged in the objective, so
            # the equality still holds exactly whenever a schedule exists for it. Per
            # battery: each battery's own target relaxes independently.
            total_energy_change = cp.sum(energy_change)
            if self_discharge_energy is not None:
                total_energy_change += cp.sum(self_discharge_energy - self_discharge_unserved)
            constraints.append(
                total_energy_change
                == (soc_init_k - soc_final_k) * cap
                + self.vars["soc_final_under"][k]
                - self.vars["soc_final_over"][k]
            )

            # Intermediate SOC target (issue #553): require SoC >= target at the
            # requested timestep, leaving the battery free to discharge afterward.
            # Per-battery precomputed floor vector; zero = no-op, so behaviour is
            # unchanged unless a target is explicitly requested. The identical
            # target fraction is currently applied to every battery's own
            # capacity; param_soc_target_floor is already a per-battery
            # Parameter so a future per-battery target only needs a different
            # value per entry, not a model change.
            constraints.append(current_stored_energy >= self.param_soc_target_floor[k])

            # Soft per-step SoC floor (#1348): the shortfall takes up whatever the
            # plan cannot hold and is priced in the objective, so the floor never
            # makes the problem infeasible. Only for a battery with a floor this run.
            soc_floor_shortfall = self.vars.get("soc_floor_shortfall")
            if soc_floor_shortfall is not None and soc_floor_shortfall[k] is not None:
                constraints.append(
                    current_stored_energy + soc_floor_shortfall[k] >= self.param_soc_floor[k]
                )

            # Stress Cost (per battery: battery_stress_cost[k] gates this battery only)
            stress_conf_k = batt_stress_conf[k] if batt_stress_conf else None
            if stress_conf_k and stress_conf_k["active"]:
                seg_params = self._build_stress_segments(
                    stress_conf_k["max_power"],
                    stress_conf_k["unit_cost"],
                    stress_conf_k["segments"],
                )
                self._add_stress_constraints(
                    constraints,
                    p_sto_pos[k] - p_sto_neg[k],  # Total power magnitude expression
                    stress_conf_k["vars"],
                    seg_params,
                )

            # SOC Deficit Cost (per battery, own threshold/cost)
            soc_deficit_threshold = batt_conf["soc_deficit_threshold"][k]
            soc_deficit_cost_rate = batt_conf["soc_deficit_cost"][k] / 1000.0  # kWh to Wh
            if soc_deficit_threshold > 0 and soc_deficit_cost_rate > 0:
                threshold_energy = soc_deficit_threshold * cap
                soc_deficit_cost_k = self.vars["soc_deficit_cost"][k]
                constraints.append(
                    soc_deficit_cost_k
                    >= (threshold_energy - current_stored_energy)
                    * soc_deficit_cost_rate
                    * self.time_step
                )

            # SOC Surplus Cost (mirror of the deficit penalty above: penalize SoC
            # ABOVE a high threshold to discourage long dwell near full charge).
            soc_surplus_threshold = batt_conf["soc_surplus_threshold"][k]
            soc_surplus_cost_rate = batt_conf["soc_surplus_cost"][k] / 1000.0  # kWh to Wh
            if soc_surplus_threshold > 0 and soc_surplus_cost_rate > 0:
                threshold_energy = soc_surplus_threshold * cap
                soc_surplus_cost_k = self.vars["soc_surplus_cost"][k]
                constraints.append(
                    soc_surplus_cost_k
                    >= (current_stored_energy - threshold_energy)
                    * soc_surplus_cost_rate
                    * self.time_step
                )

        # Battery-first priority (issue #834): on a flat (non time-of-use)
        # tariff, "drain the battery before importing" and "interleave grid
        # import with discharge" are cost-equivalent, so the solver may plan
        # grid imports while the battery is still well above its minimum SoC.
        # When enabled, prefer to drain stored energy before importing. This uses
        # a dedicated binary gate, not the grid-direction binary D: with
        # set_nodischarge_to_grid the constraint E <= D would otherwise force the
        # battery to stop discharging, which is exactly what we want to avoid.
        #
        # This is a SOFT penalty, not a hard constraint (issue #1002). The gate is
        # forced to 0 in any slot where the battery is still above min SoC, and
        # any grid import in such a slot is charged battery_first_penalty and
        # penalized in the objective at BATTERY_FIRST_IMPORT_PENALTY_FACTOR times
        # the import tariff. That dwarfs any realistic tariff gradient, so the
        # solver still drains the battery before importing, but it can always fall
        # back to importing when that is the only feasible option (recharging to a
        # terminal SoC target with no PV) instead of returning infeasible as the old
        # hard bound `p_grid_pos <= max_from_grid * import_gate` did. Import that no
        # schedule can avoid (a load above what PV and the batteries can deliver)
        # is exempt from the penalty, see _battery_first_import_floor (#1253).
        #
        # #610: with N batteries there is one shared gate/penalty (not
        # per-battery), gated on AGGREGATE stored energy vs AGGREGATE minimum -
        # "is the fleet as a whole still above its combined floor". At N=1 the
        # sums below collapse to exactly the single-battery expressions.
        if self.optim_conf.get("set_battery_first_priority", False):
            import_gate = self.vars["battery_first_import_gate"]
            battery_first_penalty = self.vars["battery_first_penalty"]
            p_grid_pos = self.vars["p_grid_pos"]
            max_from_grid = self._prepare_power_limit_array(
                self.plant_conf.get("maximum_power_from_grid", 9000),
                "maximum_power_from_grid",
                self.num_timesteps,
            )
            aggregate_stored_energy = sum(current_stored_energy_list)
            aggregate_min_energy = sum(soc_min_list[k] * cap_list[k] for k in range(self.n_batt))
            aggregate_cap = sum(cap_list)
            # For a very lopsided fleet the 1% aggregate tolerance below can
            # exceed the smallest battery's entire usable SoC swing, so its
            # charge state barely moves the shared gate (see docs/config.md).
            if self.n_batt > 1:
                usable_swings = [
                    (soc_max_list[k] - soc_min_list[k]) * cap_list[k] for k in range(self.n_batt)
                ]
                min_swing = min(usable_swings)
                max_swing = max(usable_swings)
                if max_swing > 10 * min_swing:
                    ratio_txt = f"{max_swing / min_swing:.0f}x" if min_swing > 0 else "inf"
                    self.logger.warning(
                        "Batteries are very different in size (%s usable SoC swing); "
                        "the battery-first import gate tracks the fleet's aggregate "
                        "SoC, so the smaller battery may not be drained before grid "
                        "import is allowed. See docs/config.md.",
                        ratio_txt,
                    )
            # 1% aggregate-SoC tolerance so the gate opens cleanly once the
            # fleet has numerically reached its combined minimum, avoiding
            # chatter at the floor (mirrors the single-battery 1% tolerance).
            soc_tolerance_energy = 0.01 * aggregate_cap
            # import_gate = 1 (import unpenalized) is only possible once the
            # AGGREGATE stored energy is at/below the aggregate min + tolerance;
            # otherwise the gate is forced to 0 and any grid import in that slot
            # is penalized.
            constraints.append(
                aggregate_stored_energy - aggregate_min_energy - soc_tolerance_energy
                <= aggregate_cap * (1 - import_gate)
            )
            # battery_first_penalty >= import beyond the free (gated) allowance and
            # beyond the import no schedule can avoid in that step (#1253: a load
            # above what PV and the batteries can deliver); nonneg, so it equals
            # max(0, import above that floor while the fleet is charged). Without that
            # floor the unavoidable part was penalized too, and the cheapest way out
            # was to keep the battery near empty ahead of every such load.
            constraints.append(
                battery_first_penalty
                >= p_grid_pos
                - cp.multiply(max_from_grid, import_gate)
                - self.param_battery_first_import_floor
            )

    # ------------------------------------------------------------------
    # Shared thermal-comfort building blocks (used by the classic
    # thermal_config, the thermal_battery, and the shared-tank models, to
    # avoid re-implementing the same min/max bounds, overshoot indicator and
    # comfort penalty three times). Behaviour-preserving extraction.
    # ------------------------------------------------------------------
    def _add_temp_bound(self, constraints, predicted_temp, config_list, param, n, lower, start=1):
        """Per-step hard temperature bound (lower=True -> min, else max), skipping
        the steps before `start` (index 0 is pinned by start_temperature) and any
        None/nan entries (an unbounded step). Uses a cp.Parameter when given
        (warm-start), else the raw config values."""
        if not config_list:
            return
        valid = [
            i
            for i, v in enumerate(config_list)
            if v is not None and not np.isnan(v) and max(start, 1) <= i < n
        ]
        if not valid:
            return
        rhs = param[valid] if param is not None else np.array([config_list[i] for i in valid])
        constraints.append(predicted_temp[valid] >= rhs if lower else predicted_temp[valid] <= rhs)

    def _overshoot_indicator(self, constraints, predicted_temp, overshoot, sense, big_m, name, n):
        """Two-sided big-M indicator: is_overshoot[t] == 1 iff the temperature is
        past the overshoot threshold (above it for sense='heat'). The caller adds
        the model-specific power suppression that links it to the load."""
        is_overshoot = cp.Variable(n, boolean=True, name=name)
        if sense == "heat":
            constraints.append(predicted_temp - overshoot - big_m * is_overshoot <= 0)
            constraints.append(predicted_temp - overshoot + big_m * (1 - is_overshoot) >= 0)
        else:
            constraints.append(predicted_temp - overshoot + big_m * is_overshoot >= 0)
            constraints.append(predicted_temp - overshoot - big_m * (1 - is_overshoot) <= 0)
        return is_overshoot

    def _comfort_penalty(self, predicted_temp, desired_list, param, penalty_factor, sense_coeff, n):
        """Comfort-shortfall penalty toward a desired band: prices only deviation
        below desired (heat) / above (cool). Returns the summed penalty term, or
        None when there is no valid target."""
        valid = [
            i for i, v in enumerate(desired_list) if v is not None and not np.isnan(v) and 0 < i < n
        ]
        if not valid:
            return None
        target = param[valid] if param is not None else np.array([desired_list[i] for i in valid])
        deviation = (predicted_temp[valid] - target) * sense_coeff
        return cp.sum(-cp.pos(-deviation * penalty_factor))

    def _add_thermal_load_constraints(self, constraints, k, data_opt, def_init_temp):
        """
        Handle constraints for thermal deferrable loads (Vectorized).
        Includes thermal inertia (lag) logic.
        Uses cp.Parameter for runtime values to enable warm-starting on cache hits.
        """
        p_deferrable = self.vars["p_deferrable"][k]
        p_def_bin2 = self.vars["p_def_bin2"][k]

        # Config retrieval
        def_load_config = self.optim_conf["def_load_config"][k]
        hc = def_load_config["thermal_config"]
        required_len = self.num_timesteps

        # Use parameterized values if available (enables warm-start on cache hit)
        if k in self.param_thermal:
            params = self.param_thermal[k]
            start_temperature = params["start_temp"]
            outdoor_temp = params["outdoor_temp"]
            min_temps_param = params["min_temps"]
            max_temps_param = params["max_temps"]
            desired_temps_param = params["desired_temps"]

            # Update param value if def_init_temp override is provided
            if def_init_temp[k] is not None:
                params["start_temp"].value = float(def_init_temp[k])

            # Initialize outdoor temp from data_opt (will be updated on subsequent calls)
            outdoor_temp_arr = self._get_clean_outdoor_temp(data_opt, required_len)
            params["outdoor_temp"].value = outdoor_temp_arr

            # Initialize min/max/desired temps from config
            min_temps_list = hc.get("min_temperatures", [])
            max_temps_list = hc.get("max_temperatures", [])
            desired_temps_list = hc.get("desired_temperatures", [])
            params["min_temps"].value = self._pad_temp_array(min_temps_list, required_len, 18.0)
            params["max_temps"].value = self._pad_temp_array(max_temps_list, required_len, 26.0)
            params["desired_temps"].value = self._pad_temp_array(
                desired_temps_list, required_len, 22.0
            )
        else:
            # Fallback for loads not in param dict (shouldn't happen normally)
            start_temperature = (
                def_init_temp[k]
                if def_init_temp[k] is not None
                else hc.get("start_temperature", 20.0)
            )
            start_temperature = float(start_temperature) if start_temperature is not None else 20.0
            outdoor_temp = self._get_clean_outdoor_temp(data_opt, required_len)
            min_temps_param = None
            max_temps_param = None
            desired_temps_param = None

        # Constants (structural - don't change between MPC iterations)
        cooling_constant = hc["cooling_constant"]
        heating_rate = hc["heating_rate"]
        overshoot_temperature = hc.get("overshoot_temperature", None)
        sense = utils.normalize_heat_cool_mode(
            hc.get("sense") or "heat",
            field_name="sense",
            context=f"Load {k} thermal_config",
        )
        sense_coeff = 1 if sense == "heat" else -1
        nominal_power = self.optim_conf["nominal_power_of_deferrable_loads"][k]

        # Thermal Inertia Logic
        thermal_inertia = hc.get("thermal_inertia", 0.0)
        # Clamp to the horizon: a lag of required_len - 1 already puts every step
        # after t=0 in the dead zone below, and anything longer would build
        # mismatched slices that cvxpy rejects before any solve.
        L = max(0, min(int(thermal_inertia / self.time_step), required_len - 1))

        # Define Temperature State Variable
        predicted_temp = cp.Variable(required_len, name=f"temp_load_{k}")

        constraints.append(predicted_temp[0] == start_temperature)

        heat_factor = (heating_rate * self.time_step) / nominal_power
        cool_factor = cooling_constant * self.time_step

        # Main Dynamics (Delayed Power)
        # T[t+1] depends on T[t] and P[t-L]
        # At the top of the clamp (L == required_len - 1) this block spans zero rows:
        # the dead zone below already pins every remaining step, and building it
        # anyway is a cvxpy dimension error.
        if 1 + L < required_len:
            constraints.append(
                predicted_temp[1 + L :]
                == predicted_temp[L:-1]
                + (p_deferrable[: -1 - L] * sense_coeff * heat_factor)
                - (cool_factor * (predicted_temp[L:-1] - outdoor_temp[L:-1]))
            )

        # Startup "Dead Zone" Dynamics
        # This horizon's own power has not arrived yet, but heat committed before the
        # horizon still can: prior_heat is that in-flight input power (W, oldest
        # first), converted by the same heat_factor as p_deferrable. Zero when absent,
        # so a plain day-ahead solve keeps its cold-start assumption.
        prior_heat = self._resolve_prior_heat(
            hc.get("prior_heat"), L, f"Load {k}", full_lag=int(thermal_inertia / self.time_step)
        )
        if L > 0:
            constraints.append(
                predicted_temp[1 : 1 + L]
                == predicted_temp[:L]
                + (prior_heat * sense_coeff * heat_factor)
                - (cool_factor * (predicted_temp[:L] - outdoor_temp[:L]))
            )

        # Hard min/max temperature bounds (shared helper). Steps 1..L are fixed by
        # the start temperature, the in-flight heat and the cooling term: no decision
        # reaches them, so a bound there cannot be acted on and would only make the
        # solve infeasible when the fixed path grazes it (#1136). They are left
        # unbounded, and a crossing is logged instead.
        self._thermal_lag_window[k] = {
            "steps": L,
            "heat": np.asarray(prior_heat, dtype=float) * sense_coeff * heat_factor,
            "cool": cool_factor,
        }
        self._warn_lag_window_bounds(
            k,
            start_temperature.value if k in self.param_thermal else start_temperature,
            outdoor_temp.value if k in self.param_thermal else outdoor_temp,
            hc.get("min_temperatures", []),
            hc.get("max_temperatures", []),
        )
        self._add_temp_bound(
            constraints,
            predicted_temp,
            hc.get("min_temperatures", []),
            min_temps_param,
            required_len,
            lower=True,
            start=1 + L,
        )
        self._add_temp_bound(
            constraints,
            predicted_temp,
            hc.get("max_temperatures", []),
            max_temps_param,
            required_len,
            lower=False,
            start=1 + L,
        )

        # Soft comfort: shared overshoot indicator + load-specific power
        # suppression + shared comfort penalty.
        total_penalty = 0
        desired_temps_list = hc.get("desired_temperatures", [])
        if desired_temps_list and overshoot_temperature is not None:
            is_overshoot = self._overshoot_indicator(
                constraints,
                predicted_temp,
                overshoot_temperature,
                sense,
                100,
                f"is_overshoot_{k}",
                required_len,
            )
            # Suppress heating past the overshoot threshold: no heat at step t when
            # the temperature at t+1 is beyond it. p_def_bin2 only tracks power for
            # semi-continuous loads; a continuous load's p_def_bin2 is never linked
            # to its power, so bound the power itself, with the same timing. (Gating
            # on the temperature at t instead would forbid heating at t=0 whenever
            # the measured start is above the threshold, even when the floor at t+1
            # needs heat.)
            if self.optim_conf["treat_deferrable_load_as_semi_cont"][k]:
                constraints.append(is_overshoot[1:] + p_def_bin2[:-1] <= 1)
            else:
                constraints.append(p_deferrable[:-1] <= nominal_power * (1 - is_overshoot[1:]))
            pen = self._comfort_penalty(
                predicted_temp,
                desired_temps_list,
                desired_temps_param,
                hc.get("penalty_factor", 10),
                sense_coeff,
                required_len,
            )
            total_penalty = pen if pen is not None else 0

        # Semi-Continuous Constraint
        if self.optim_conf["treat_deferrable_load_as_semi_cont"][k]:
            constraints.append(p_deferrable == p_def_bin2 * nominal_power)

        return predicted_temp, None, total_penalty

    def _warn_lag_window_bounds(self, k, start_temperature, outdoor_temp, min_temps, max_temps):
        """Log each step of a thermal_config load's lag window where the fixed
        temperature path crosses a configured bound (#1136). Those steps are not
        bounded in the model, so this is the only signal that the plan starts
        outside the comfort band."""
        lag = self._thermal_lag_window.get(k)
        if not lag or lag["steps"] == 0:
            return

        def bound_at(values, step):
            if not values or step >= len(values):
                return None
            v = values[step]
            return None if v is None or np.isnan(v) else float(v)

        temp = float(start_temperature)
        crossings = []
        for t in range(lag["steps"]):
            temp = temp + lag["heat"][t] - lag["cool"] * (temp - float(outdoor_temp[t]))
            step = t + 1
            low, high = bound_at(min_temps, step), bound_at(max_temps, step)
            if low is not None and temp < low - 1e-6:
                crossings.append(f"step {step}: {temp:.2f} C under the minimum of {low:.2f} C")
            elif high is not None and temp > high + 1e-6:
                crossings.append(f"step {step}: {temp:.2f} C over the maximum of {high:.2f} C")
        if crossings:
            # One line per load and run: under rolling MPC this can recur every run.
            self.logger.warning(
                "Load %s: the first %d steps are set by the start temperature and the "
                "thermal_inertia lag, no decision reaches them, so their bounds are not "
                "enforced (%s).",
                k,
                lag["steps"],
                "; ".join(crossings),
            )

    @staticmethod
    def _tile_profile(profile, required_len):
        """Tile a daily profile (e.g. draw-off demand) to fill the optimization horizon."""
        arr = np.array(profile, dtype=float)
        if len(arr) < required_len:
            repeats = int(np.ceil(required_len / len(arr)))
            arr = np.tile(arr, repeats)
        return arr[:required_len]

    def _loss_kw_to_timestep_energy(self, loss_kw):
        """Convert a ``thermal_loss`` value from its public contract (a constant
        standby-loss RATE in kW) to the energy removed over one optimisation
        timestep (kWh/timestep).

        The temperature balance adds ``thermal_losses`` to the other, already
        timestep-scaled energy terms (heater input ``P/1000 * dt`` and the
        kWh/timestep ``heating_demand``/``draw_off_demand``), so the kW rate must
        be multiplied by the timestep duration here. This is the single
        authoritative conversion point; the public ``thermal_loss`` unit (kW) is
        unchanged. Accepts a scalar or a NumPy array.
        """
        return loss_kw * self.time_step

    def _resolve_prior_heat(self, raw, lag_steps, label, full_lag=None):
        """Return the length-`lag_steps` initial condition for a lagged thermal model.

        With `thermal_inertia` the heat produced at step t only reaches the store at
        t+1+L, so the first L steps of a fresh solve have no source term. That is
        self-consistent for a one-shot day-ahead plan (nothing precedes the horizon),
        but a rolling MPC re-solve starts mid-flight: heat committed by the previous
        runs is physically still on its way. Without it the model's temperature over
        that window is independent of any power choice, so the optimizer cannot see
        the effect of its own past actions and keeps re-injecting (#539).

        `raw` is that in-flight heat, oldest first, in the unit the caller's model
        speaks (thermal kWh per step for shared tanks, input W for the per-load
        path). A short list is right-aligned - it is the MOST RECENT steps that are
        still in flight - and a long one keeps its last `lag_steps` entries; either
        is logged. None or empty yields zeros, i.e. exactly the previous behaviour.
        With no lag the value is ignored, which is logged too.

        `full_lag` is the lag before it was clamped to the horizon. When it is
        longer than `lag_steps`, the list is aligned to the full lag and the
        OLDEST in-flight values are used: they are the ones that arrive within
        the horizon.
        """
        prior = np.zeros(max(int(lag_steps), 0))
        if raw is None:
            return prior
        if prior.size == 0:
            self.logger.info(
                "%s: prior_heat ignored, there is no thermal_inertia lag to seed", label
            )
            return prior
        if isinstance(raw, str) or not isinstance(raw, list | tuple | np.ndarray):
            raise ValueError(
                f"{label}: prior_heat must be a list of numbers, got {type(raw).__name__}"
            )
        if any(isinstance(v, bool | np.bool_) for v in raw):
            # float(True) would be 1.0: a boolean is not heat.
            raise ValueError(f"{label}: prior_heat entries must be numbers, not booleans")
        try:
            vals = [float(v) for v in raw]
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{label}: prior_heat entries must be numeric ({exc})") from exc
        if any(not np.isfinite(v) for v in vals):
            raise ValueError(f"{label}: prior_heat entries must be finite")
        if any(v < 0 for v in vals):
            raise ValueError(
                f"{label}: prior_heat entries must be >= 0 (magnitude of delivered heat; "
                "the tank's sense already sets the direction)"
            )
        # The heat in flight is a queue of the full lag; the horizon (clamped lag)
        # sees its oldest part.
        queue = np.zeros(max(int(full_lag or 0), prior.size))
        if len(vals) != queue.size:
            # Not an error (a short list is expected after a restart), but the
            # alignment must not be silent: a misjudged lag shifts the heat in flight.
            self.logger.info(
                "%s: prior_heat has %d values for a %d-step lag; %s",
                label,
                len(vals),
                queue.size,
                "using the most recent ones"
                if len(vals) > queue.size
                else "aligned to the most recent steps, earlier ones are 0",
            )
        vals = vals[-queue.size :]
        if vals:
            queue[queue.size - len(vals) :] = vals
        prior[:] = queue[: prior.size]
        return prior

    def _resolve_draw_off_demand(self, hc, base_loss, required_len):
        """Return (demand_arr, loss_arr) if hot-water-tank mode (draw_off_demand present), else None."""
        draw_off_profile = hc.get("draw_off_demand", None)
        if draw_off_profile is not None and len(draw_off_profile) > 0:
            demand_arr = self._tile_profile(draw_off_profile, required_len)
            # thermal_loss is a public kW rate; convert to kWh/timestep.
            loss_arr = np.full(required_len, self._loss_kw_to_timestep_energy(base_loss))
            return demand_arr, loss_arr
        return None

    def _apply_surface_solar_gain(self, hc, data_opt, heating_demand, required_len):
        """Subtract surface solar gain from `heating_demand` when configured.

        Single source of truth used by both the parameterized and fallback
        paths of `_add_thermal_battery_constraints`. No-op when
        `solar_absorption_area` is unset on `hc` or when `heating_demand` is
        None.
        """
        if heating_demand is None:
            return heating_demand
        ghi_arr = data_opt["ghi"].values if "ghi" in data_opt.columns else None
        solar_gain = utils.calculate_surface_solar_gain(
            hc,
            ghi_arr,
            optimization_time_step_minutes=int(self.freq.total_seconds() / 60),
            length=required_len,
        )
        if solar_gain is None:
            return heating_demand
        return heating_demand - solar_gain

    def _thermal_battery_bound_relief(
        self, k, hc, start_temperature, thermal_balance, thermal_losses, min_temps, max_temps, n
    ):
        """Room (deg C) the bound of a thermal_battery gets this run: 0.0 when a
        plan can keep it, THERMAL_FREE_GAIN_RELIEF when free gains or losses alone
        carry the store past it (the maximum when heating, the minimum when
        cooling). See _free_gain_breach."""
        sense = utils.normalize_heat_cool_mode(
            hc.get("sense") or "heat", field_name="sense", context=f"Load {k} thermal_battery"
        )
        conversion = 3600 / (hc.get("density", 2400) * hc.get("heat_capacity", 0.88) * hc["volume"])
        # Heat already in the inertia filter keeps arriving whatever the plan does.
        tail = None
        tau_hours = float(hc.get("thermal_inertia_time_constant", 0.0) or 0.0)
        if tau_hours > 0:
            q_start = self.param_thermal.get(k, {}).get("q_input_start", 0.0)
            q_start = float(getattr(q_start, "value", q_start) or 0.0)
            tail = q_start * (1.0 - min(self.time_step / tau_hours, 1.0)) ** np.arange(n)
        is_cool = sense == "cool"
        breach = self._free_gain_breach(
            start_temperature=start_temperature,
            conversion=conversion,
            net_out=np.asarray(thermal_balance, dtype=float)
            + np.asarray(thermal_losses, dtype=float),
            zone_loss=None,
            outdoor=None,
            hold=max_temps if is_cool else min_temps,
            limit=min_temps if is_cool else max_temps,
            n=n,
            sense=sense,
            source_tail=tail,
        )
        if breach <= 1e-6:
            return 0.0
        self.logger.info(
            "Load %s: free gains or losses alone carry the thermal_battery %.1f C past its "
            "%s - that bound is priced instead of hard this run",
            k,
            breach,
            "minimum" if is_cool else "maximum",
        )
        return max(THERMAL_FREE_GAIN_RELIEF, float(breach) * 1.5 + 10.0)

    def _add_thermal_battery_constraints(self, constraints, k, data_opt, p_load):
        """
        Handle constraints for thermal battery loads (Vectorized, Legacy Match).
        Uses cp.Parameter for runtime values to enable warm-starting on cache hits.
        """
        p_deferrable = self.vars["p_deferrable"][k]

        def_load_config = self.optim_conf["def_load_config"][k]
        hc = def_load_config["thermal_battery"]
        required_len = self.num_timesteps

        # Structural parameters (don't change between MPC iterations).
        # supply_temperature / efficiency / heating_curve requirement is
        # validated by resolve_thermal_battery_cop further down (single
        # source of truth).
        volume = hc["volume"]
        min_temperatures_list = hc["min_temperatures"]
        max_temperatures_list = hc["max_temperatures"]

        if not min_temperatures_list:
            raise ValueError(f"Load {k}: thermal_battery requires non-empty 'min_temperatures'")
        if not max_temperatures_list:
            raise ValueError(f"Load {k}: thermal_battery requires non-empty 'max_temperatures'")

        density = hc.get("density", 2400)  # kg/m^3 (default: concrete)
        heat_capacity = hc.get("heat_capacity", 0.88)  # kJ/(kg*degC) (default: concrete)
        base_loss = hc.get("thermal_loss", 0.045)  # kW (default: 0.045)
        if density <= 0 or heat_capacity <= 0 or volume <= 0:
            raise ValueError(
                f"Load {k}: thermal_battery requires positive density ({density}), "
                f"heat_capacity ({heat_capacity}), and volume ({volume})"
            )
        conversion = 3600 / (density * heat_capacity * volume)

        # Determine heat-flow direction: +1 for heating (pump adds heat), -1 for cooling (pump removes heat)
        sense = utils.normalize_heat_cool_mode(
            hc.get("sense") or "heat",
            field_name="sense",
            context=f"Load {k} thermal_battery",
        )
        sense_coeff = 1 if sense == "heat" else -1

        # With none of the three demand models configured the code below reaches the
        # degree-day call and dies on a bare KeyError('specific_heating_demand');
        # name the options instead. Unlike a shared tank, a single thermal_battery
        # with no demand model at all is never intentional, so this raises.
        physics_keys = ("u_value", "envelope_area", "ventilation_rate", "heated_volume")
        if not (
            len(hc.get("draw_off_demand") or []) > 0
            or all(key in hc for key in physics_keys)
            or ("specific_heating_demand" in hc and "area" in hc)
        ):
            raise ValueError(
                f"Load {k}: thermal_battery requires a demand model - 'draw_off_demand' "
                "(hot-water profile), the physics keys 'u_value' + 'envelope_area' + "
                "'ventilation_rate' + 'heated_volume', or 'specific_heating_demand' + "
                "'area' (degree-day model); none is configured completely"
            )

        # Use parameterized values if available (enables warm-start on cache hit)
        if k in self.param_thermal:
            params = self.param_thermal[k]
            start_temperature = params["start_temp"]
            heatpump_cops = params["heatpump_cops"]
            thermal_losses = params["thermal_losses"]
            heating_demand = params["heating_demand"]
            thermal_balance = params["thermal_balance"]
            min_temps_param = params["min_temps"]
            max_temps_param = params["max_temps"]

            # Initialize parameter values from data_opt and config
            outdoor_temp_arr = self._get_clean_outdoor_temp(data_opt, required_len)
            params["outdoor_temp"].value = outdoor_temp_arr
            start_temp_float = float(params["start_temp"].value)

            # Compute and set derived parameter values
            cops = utils.resolve_thermal_battery_cop(hc, outdoor_temp_arr, length=required_len)
            params["heatpump_cops"].value = np.array(cops)

            # Check for hot water tank mode (draw_off_demand present)
            # draw_off_demand units: kWh per timestep (same as heating_demand from
            # calculate_heating_demand / calculate_heating_demand_physics). This is
            # consistent with the thermal dynamics equation where all energy terms are
            # in kWh: conversion * (COP * P_kW * dt_hours - demand_kWh - loss_kWh)
            hot_water = self._resolve_draw_off_demand(hc, base_loss, required_len)
            if hot_water is not None:
                params["heating_demand"].value, params["thermal_losses"].value = hot_water
                params["thermal_balance"].value = params["heating_demand"].value
            else:
                losses = utils.calculate_thermal_loss_signed(
                    outdoor_temperature_forecast=outdoor_temp_arr.tolist(),
                    indoor_temperature=start_temp_float,
                    base_loss=base_loss,
                )
                # Signed kW magnitude -> kWh/timestep (see _loss_kw_to_timestep_energy).
                params["thermal_losses"].value = self._loss_kw_to_timestep_energy(
                    np.array(losses[:required_len])
                )

                # Compute heating demand
                if all(
                    key in hc
                    for key in ["u_value", "envelope_area", "ventilation_rate", "heated_volume"]
                ):
                    indoor_target_temp = hc.get(
                        "indoor_target_temperature",
                        min_temperatures_list[0] if min_temperatures_list else 20.0,
                    )
                    window_area = hc.get("window_area", None)
                    shgc = hc.get("shgc", 0.6)
                    internal_gains_factor = hc.get("internal_gains_factor", 0.0)

                    internal_gains_forecast = p_load if internal_gains_factor > 0 else None
                    solar_irradiance = None
                    if "ghi" in data_opt.columns and window_area is not None:
                        vals = data_opt["ghi"].values
                        if len(vals) < required_len:
                            vals = np.concatenate((vals, np.zeros(required_len - len(vals))))
                        solar_irradiance = vals[:required_len]

                    balance = utils.calculate_thermal_balance_physics(
                        u_value=hc["u_value"],
                        envelope_area=hc["envelope_area"],
                        ventilation_rate=hc["ventilation_rate"],
                        heated_volume=hc["heated_volume"],
                        indoor_target_temperature=indoor_target_temp,
                        outdoor_temperature_forecast=outdoor_temp_arr.tolist(),
                        optimization_time_step=int(self.freq.total_seconds() / 60),
                        solar_irradiance_forecast=solar_irradiance,
                        window_area=window_area,
                        shgc=shgc,
                        internal_gains_forecast=internal_gains_forecast,
                        internal_gains_factor=internal_gains_factor,
                        sense=sense,
                    )
                    params["thermal_balance"].value = np.array(balance[:required_len])

                    gains_info = []
                    if solar_irradiance is not None:
                        gains_info.append(f"solar (window_area={window_area:.1f}, shgc={shgc:.2f})")
                    if internal_gains_factor > 0:
                        gains_info.append(f"internal (factor={internal_gains_factor:.2f})")
                    gains_str = " with " + " and ".join(gains_info) if gains_info else ""
                    self.logger.debug(
                        "Load %s: Using physics-based heating demand%s "
                        "(u_value=%.2f, envelope_area=%.1f, ventilation_rate=%.2f, heated_volume=%.1f, "
                        "indoor_target_temp=%.1f)",
                        k,
                        gains_str,
                        hc["u_value"],
                        hc["envelope_area"],
                        hc["ventilation_rate"],
                        hc["heated_volume"],
                        indoor_target_temp,
                    )
                else:
                    base_temperature = hc.get("base_temperature", 18.0)
                    annual_reference_hdd = hc.get("annual_reference_hdd", 3000.0)
                    if sense == "cool":
                        self.logger.warning(
                            "Load %s: the degree-day (specific_heating_demand) "
                            "demand model is heating-only; sense='cool' will be "
                            "treated as heating. Configure the physics model "
                            "(u_value, envelope_area, ventilation_rate, "
                            "heated_volume) for cooling demand.",
                            k,
                        )
                    demand = utils.calculate_heating_demand(
                        specific_heating_demand=hc["specific_heating_demand"],
                        floor_area=hc["area"],
                        outdoor_temperature_forecast=outdoor_temp_arr.tolist(),
                        base_temperature=base_temperature,
                        annual_reference_hdd=annual_reference_hdd,
                        optimization_time_step=int(self.freq.total_seconds() / 60),
                    )
                    params["thermal_balance"].value = np.array(demand[:required_len])

            # Surface solar gain (pool, outdoor tank, solar-thermal). Subtracts
            # absorbed irradiance from the signed balance. No-op when
            # solar_absorption_area is unset.
            params["thermal_balance"].value = self._apply_surface_solar_gain(
                hc, data_opt, params["thermal_balance"].value, required_len
            )
            params["heating_demand"].value = (
                params["thermal_balance"].value
                if sense == "cool"
                else np.maximum(params["thermal_balance"].value, 0.0)
            )

            # Set min/max temperature parameters
            params["min_temps"].value = self._pad_temp_array(
                min_temperatures_list, required_len, 18.0
            )
            params["max_temps"].value = self._pad_temp_array(
                max_temperatures_list, required_len, 26.0
            )
            bound_relief = params["bound_relief"]
            bound_relief.value = np.full(
                required_len,
                self._thermal_battery_bound_relief(
                    k,
                    hc,
                    start_temp_float,
                    params["thermal_balance"].value,
                    params["thermal_losses"].value,
                    params["min_temps"].value,
                    params["max_temps"].value,
                    required_len,
                ),
            )
            if bound_relief.value[0] > 0:
                self._thermal_relief_loads.add(k)

        else:
            # Fallback for loads not in param dict (shouldn't happen normally)
            start_temperature = hc.get("start_temperature", 20.0)
            start_temperature = float(start_temperature) if start_temperature is not None else 20.0
            start_temp_float = start_temperature

            outdoor_temp_arr = self._get_clean_outdoor_temp(data_opt, required_len)

            heatpump_cops = np.array(
                utils.resolve_thermal_battery_cop(hc, outdoor_temp_arr, length=required_len)
            )

            # Check for hot water tank mode (draw_off_demand present)
            # draw_off_demand units: kWh per timestep (see parameterized path comment)
            hot_water = self._resolve_draw_off_demand(hc, base_loss, required_len)
            if hot_water is not None:
                raw_demand, thermal_losses = hot_water
                thermal_balance = raw_demand
            else:
                # Signed kW magnitude -> kWh/timestep (see _loss_kw_to_timestep_energy).
                thermal_losses = self._loss_kw_to_timestep_energy(
                    np.array(
                        utils.calculate_thermal_loss_signed(
                            outdoor_temperature_forecast=outdoor_temp_arr.tolist(),
                            indoor_temperature=start_temp_float,
                            base_loss=base_loss,
                        )[:required_len]
                    )
                )

                # Compute heating demand (simplified fallback)
                if all(
                    key in hc
                    for key in ["u_value", "envelope_area", "ventilation_rate", "heated_volume"]
                ):
                    indoor_target_temp = hc.get(
                        "indoor_target_temperature",
                        min_temperatures_list[0] if min_temperatures_list else 20.0,
                    )
                    window_area = hc.get("window_area", None)
                    shgc = hc.get("shgc", 0.6)
                    internal_gains_factor = hc.get("internal_gains_factor", 0.0)

                    internal_gains_forecast = p_load if internal_gains_factor > 0 else None
                    solar_irradiance = None
                    if "ghi" in data_opt.columns and window_area is not None:
                        vals = data_opt["ghi"].values
                        if len(vals) < required_len:
                            vals = np.concatenate((vals, np.zeros(required_len - len(vals))))
                        solar_irradiance = vals[:required_len]

                    balance = utils.calculate_thermal_balance_physics(
                        u_value=hc["u_value"],
                        envelope_area=hc["envelope_area"],
                        ventilation_rate=hc["ventilation_rate"],
                        heated_volume=hc["heated_volume"],
                        indoor_target_temperature=indoor_target_temp,
                        outdoor_temperature_forecast=outdoor_temp_arr.tolist(),
                        optimization_time_step=int(self.freq.total_seconds() / 60),
                        solar_irradiance_forecast=solar_irradiance,
                        window_area=window_area,
                        shgc=shgc,
                        internal_gains_forecast=internal_gains_forecast,
                        internal_gains_factor=internal_gains_factor,
                        sense=sense,
                    )
                    thermal_balance = balance
                else:
                    if sense == "cool":
                        self.logger.warning(
                            "Load %s: the degree-day (specific_heating_demand) "
                            "demand model is heating-only; sense='cool' will be "
                            "treated as heating. Configure the physics model "
                            "(u_value, envelope_area, ventilation_rate, "
                            "heated_volume) for cooling demand.",
                            k,
                        )
                    demand = utils.calculate_heating_demand(
                        specific_heating_demand=hc["specific_heating_demand"],
                        floor_area=hc["area"],
                        outdoor_temperature_forecast=outdoor_temp_arr.tolist(),
                        base_temperature=hc.get("base_temperature", 18.0),
                        annual_reference_hdd=hc.get("annual_reference_hdd", 3000.0),
                        optimization_time_step=int(self.freq.total_seconds() / 60),
                    )
                    thermal_balance = demand
                thermal_balance = np.array(thermal_balance[:required_len])
            # Surface solar gain (fallback path - mirrors parameterized path).
            thermal_balance = self._apply_surface_solar_gain(
                hc, data_opt, thermal_balance, required_len
            )
            heating_demand = (
                thermal_balance if sense == "cool" else np.maximum(thermal_balance, 0.0)
            )
            min_temps_param = None
            max_temps_param = None
            bound_relief = self._thermal_battery_bound_relief(
                k,
                hc,
                start_temp_float,
                thermal_balance,
                thermal_losses,
                min_temperatures_list,
                max_temperatures_list,
                required_len,
            )

        # Build constraints using parameters
        predicted_temp_thermal = cp.Variable(required_len, name=f"temp_thermal_batt_{k}")

        constraints.append(predicted_temp_thermal[0] == start_temperature)

        # Delivered-heat ceiling (issue #1324). `max_thermal_power` is the source's
        # rated thermal output; without this bound the only ceiling on the heat the
        # model may inject is cop * nominal_power, so a high mild-weather COP plans
        # more heat than the emitter can physically deliver. The field sits with the
        # other source-side fields (`thermal_source`, legacy fallback `thermal_battery`),
        # exactly where the shared-tank builder reads it.
        thermal_cap = self._get_load_source_config(k).get("max_thermal_power")
        if thermal_cap is not None:
            thermal_cap = float(thermal_cap)
            # A NaN cap would pass `<= 0` and then crash CVXPY when it reaches the
            # nonneg ON-level Parameter; an infinite one would silently mean "no
            # cap". The heat-topology compiler rejects both, so the standalone
            # path does too.
            if not np.isfinite(thermal_cap) or thermal_cap <= 0:
                raise ValueError(
                    f"Load {k}: 'max_thermal_power' must be a positive finite number, "
                    f"got {thermal_cap}"
                )
            # Same form, and the same DPP-safety argument, as
            # _add_shared_thermal_tank_constraints: `heatpump_cops` is a cp.Parameter
            # on a parameterised load and a constant array on the fallback path, so
            # parameter * variable <= const survives a cache hit unchanged.
            constraints.append(cp.multiply(heatpump_cops, p_deferrable) <= thermal_cap)
            cop_vals = np.asarray(
                heatpump_cops.value if hasattr(heatpump_cops, "value") else heatpump_cops,
                dtype=float,
            )
            # A semi-continuous member runs at p == ON_level * bin with the ON level
            # defaulting to nominal; a binding cap would leave OFF as the only feasible
            # state and the source would be silently abandoned. The level has to come
            # down to min(nominal, cap/COP) - but this builder runs before the load
            # loop creates that Parameter, so record the cap here and let the
            # semi-continuous block apply it. update_thermal_params re-applies it when
            # a cache hit re-values the COP.
            self._thermal_cap_by_load[k] = (thermal_cap, cop_vals)
            self._warn_capped_level_below_min_power(
                "Thermal battery load", k, cop_vals, thermal_cap, required_len
            )

        # Thermal inertia: first-order low-pass filter on heat input
        tau_hours = float(hc.get("thermal_inertia_time_constant", 0.0) or 0.0)

        if tau_hours < 0:
            raise ValueError(
                f"Load {k}: thermal_inertia_time_constant must be >= 0, got {tau_hours}"
            )
        if tau_hours > 6:
            self.logger.warning(
                "Load %s: thermal_inertia_time_constant=%.1f h is large. "
                "Ensure this value reflects your system's dynamics.",
                k,
                tau_hours,
            )

        if tau_hours > 0:
            alpha = self.time_step / tau_hours
            if alpha > 1.0:
                self.logger.warning(
                    "Load %s: thermal_inertia_time_constant (%.2f h) < time_step (%.2f h), "
                    "clamping filter coefficient to 1.0.",
                    k,
                    tau_hours,
                    self.time_step,
                )
                alpha = 1.0

            # Q_input variable: filtered heat energy per timestep (kWh)
            q_input = cp.Variable(required_len, nonneg=True, name=f"q_input_{k}")

            # Initialize Q_input[0] from CVXPY Parameter (enables warm-start updates)
            params = self.param_thermal.get(k, {})
            q_input_start = params.get("q_input_start", 0.0)

            # Extract scalar values for the feasibility guard.
            q_start_val = 0.0
            if hasattr(q_input_start, "value") and q_input_start.value is not None:
                q_start_val = float(q_input_start.value)
            elif isinstance(q_input_start, int | float):
                q_start_val = float(q_input_start)

            # min_temperatures_list is guaranteed non-empty by the validator above.
            min_temp_0 = float(min_temperatures_list[0])

            if q_start_val < 1e-6 and start_temp_float <= min_temp_0:
                # When q_input_start is near zero AND temperature is at/below the
                # minimum, fixing q_input[0]=0 makes the problem infeasible because
                # the temperature would drop below min at the next timestep.
                # Let the solver choose a feasible initial heat input instead.
                self.logger.debug(
                    "Load %s: releasing q_input[0] constraint "
                    "(q_start=%.4f, start_temp=%.1f, min_temp=%.1f)",
                    k,
                    q_start_val,
                    start_temp_float,
                    min_temp_0,
                )
            else:
                constraints.append(q_input[0] == q_input_start)

            # Raw heat input: COP * P_hp / 1000 * dt (kWh thermal per timestep)
            raw_heat = cp.multiply(heatpump_cops[:-1], p_deferrable[:-1]) / 1000 * self.time_step

            # First-order low-pass filter
            constraints.append(q_input[1:] == q_input[:-1] + alpha * (raw_heat - q_input[:-1]))

            # Temperature uses filtered Q_input instead of raw heat
            # sense_coeff: +1 for heating (pump adds heat), -1 for cooling (pump removes heat)
            # Sign convention: heating-mode demand is kept non-negative for reporting,
            # while thermal_balance is signed for temperature dynamics. Subtracting
            # a negative balance warms the zone when gains exceed losses.
            constraints.append(
                predicted_temp_thermal[1:]
                == predicted_temp_thermal[:-1]
                + conversion
                * (sense_coeff * q_input[:-1] - thermal_balance[:-1] - thermal_losses[:-1])
            )

            # Store reference for auto-persistence on cache hit
            if k in self.param_thermal:
                self.param_thermal[k]["q_input_var"] = q_input
        else:
            q_input = None
            # Original Langer & Volling equation (backward compatible)
            # sense_coeff: +1 for heating (pump adds heat), -1 for cooling (pump removes heat)
            constraints.append(
                predicted_temp_thermal[1:]
                == predicted_temp_thermal[:-1]
                + conversion
                * (
                    sense_coeff
                    * (cp.multiply(heatpump_cops[:-1], p_deferrable[:-1]) / 1000 * self.time_step)
                    - thermal_balance[:-1]
                    - thermal_losses[:-1]
                )
            )

        # Min/Max Temperature Constraints using parameters. Free gains or losses
        # can force one of them (the maximum when heating, the minimum when
        # cooling); for a load where that has happened, that bound gives way by
        # `bound_relief` (zero on a run where a plan can keep it) and what lies
        # beyond it is priced. Every other bound keeps its hard form.
        relieved = k in self._thermal_relief_loads if k in self.param_thermal else bound_relief > 0
        relief_term = None
        for lower, param, values in (
            (True, min_temps_param, min_temperatures_list),
            (False, max_temps_param, max_temperatures_list),
        ):
            if param is not None:
                temp, limit = predicted_temp_thermal[1:], param[1:]
            else:
                valid_indices = [
                    i for i, v in enumerate(values) if v is not None and i < required_len and i > 0
                ]
                if not valid_indices:
                    continue
                temp = predicted_temp_thermal[valid_indices]
                limit = np.array([values[i] for i in valid_indices])
            if relieved and lower == (sense == "cool"):
                beyond = (limit - temp) if lower else (temp - limit)
                relief_term = cp.sum(cp.pos(beyond))
                # A cached problem keeps the bound, with room that follows each
                # run; the uncached form is rebuilt every run and needs none.
                if param is not None:
                    constraints.append(beyond <= bound_relief[1:])
            else:
                constraints.append(temp >= limit if lower else temp <= limit)

        # Return heating_demand array for result building
        heating_demand_arr = (
            self.param_thermal[k]["heating_demand"].value
            if k in self.param_thermal
            else heating_demand
        )

        # Soft constraints (overshoot/desired/penalty) - same pattern as thermal_config
        penalty_expr = 0
        desired_temps_list = hc.get("desired_temperatures", [])
        overshoot_temperature = hc.get("overshoot_temperature", None)
        sense_coeff = 1 if sense == "heat" else -1

        if desired_temps_list and overshoot_temperature is not None:
            is_overshoot = self._overshoot_indicator(
                constraints,
                predicted_temp_thermal,
                overshoot_temperature,
                sense,
                100,
                f"is_overshoot_tb_{k}",
                required_len,
            )
            # Prevent heating when in overshoot - p_def_bin2 if semi-cont, else bound power.
            if self.optim_conf["treat_deferrable_load_as_semi_cont"][k]:
                p_def_bin2 = self.vars["p_def_bin2"][k]
                constraints.append(is_overshoot[1:] + p_def_bin2[:-1] <= 1)
            else:
                nominal_power = self.optim_conf["nominal_power_of_deferrable_loads"][k]
                if isinstance(nominal_power, list):
                    nominal_power = max(nominal_power)
                constraints.append(p_deferrable <= nominal_power * (1 - is_overshoot))

            desired_param = (
                self.param_thermal[k]["desired_temps"]
                if k in self.param_thermal and "desired_temps" in self.param_thermal[k]
                else None
            )
            pen = self._comfort_penalty(
                predicted_temp_thermal,
                desired_temps_list,
                desired_param,
                hc.get("penalty_factor", 10),
                sense_coeff,
                required_len,
            )
            penalty_expr = pen if pen is not None else 0

        penalty_term = None if isinstance(penalty_expr, int) else cp.sum(penalty_expr)
        if relief_term is not None:
            relief_term = -SHARED_TANK_START_RECOVERY_PENALTY * relief_term
            penalty_term = relief_term if penalty_term is None else penalty_term + relief_term
        return predicted_temp_thermal, heating_demand_arr, q_input, penalty_term

    def _get_shared_thermal_tanks(self) -> list[dict]:
        """Return the configured shared_thermal_tanks list (or empty)."""
        return list(self.optim_conf.get("shared_thermal_tanks", []) or [])

    def _get_tank_transfers(self) -> list[dict]:
        """Return tank->tank heat transfers (e.g. a buffer feeding a room through
        emitters). Each: {from, to, transfer_coefficient (kW/K), max_transfer_power (W)}."""
        return list(self.optim_conf.get("tank_transfers", []) or [])

    def _load_shared_tank_membership(self) -> dict[int, int]:
        """Map load index -> shared_thermal_tanks index (-1 if standalone)."""
        membership: dict[int, int] = {}
        for tank_idx, tank in enumerate(self._get_shared_thermal_tanks()):
            for k in tank.get("load_ids", []) or []:
                membership[int(k)] = tank_idx
        return membership

    def _get_load_source_config(self, k: int) -> dict:
        """Extract source-side fields for load k.

        Backward compat: reads from 'thermal_source' first, then falls back to
        'thermal_battery' (the legacy single-source location for these fields).
        """
        cfg = self.optim_conf["def_load_config"][k]
        return cfg.get("thermal_source") or cfg.get("thermal_battery") or {}

    @staticmethod
    def _free_gain_breach(
        start_temperature,
        conversion,
        net_out,
        zone_loss,
        outdoor,
        hold,
        limit,
        n,
        sense,
        source_tail=None,
    ):
        """How far (deg C) free gains or losses alone carry a store past a hard bound.

        Steps the store forward with every source off. When heating, that is the
        lowest path any plan can follow, held up only by the hard minimums
        (`hold`): where it lies above a hard maximum (`limit`), no plan can keep
        that maximum. When cooling it is the highest path, held down by the hard
        maximums (`hold`) and compared with the hard minimums (`limit`).

        `net_out` is the heat leaving the store per step with the sources off
        (demand plus flat loss, kWh, negative for a net gain); `zone_loss` is
        UA * dt (kWh/K per step) for a state-dependent loss, else None;
        `source_tail` is source heat already on its way (kWh per step, from the
        first step; steps past its end get none). Returns
        the largest excess, 0.0 when the bound can be kept.
        """

        def _hard(values, t):
            if values is None or t >= len(values) or values[t] is None:
                return None
            v = float(values[t])
            return None if np.isnan(v) else v

        is_cool = sense == "cool"
        temp = float(start_temperature)
        breach = 0.0
        for t in range(n - 1):
            heat = -float(net_out[t])
            if zone_loss is not None:
                heat -= zone_loss * (temp - float(outdoor[t]))
            if source_tail is not None and t < len(source_tail):
                heat += (-1.0 if is_cool else 1.0) * float(source_tail[t])
            temp += conversion * heat
            held = _hard(hold, t + 1)
            if held is not None:
                temp = min(temp, held) if is_cool else max(temp, held)
            bound = _hard(limit, t + 1)
            if bound is not None:
                breach = max(breach, (bound - temp) if is_cool else (temp - bound))
        return breach

    def _shared_tank_temp_range(self, tank_id):
        """(lowest, highest) temperature a shared tank can reach this run (see
        _shared_tank_reachable_range). Used to size big-M terms."""
        reach = getattr(self, "_shared_tank_reach", {}).get(tank_id)
        if reach is not None:
            return reach
        return -SHARED_TANK_CAP_BIG_M_TEMP, 2 * SHARED_TANK_CAP_BIG_M_TEMP

    @staticmethod
    def _shared_tank_reachable_range(
        start_temperature,
        conversion,
        source_heat,
        sense,
        lag,
        transfer_heat,
        demand,
        flat_loss,
        zone_loss,
        outdoor,
        min_temperatures,
        max_temperatures,
        n,
    ):
        """(lowest, highest) temperature a shared tank can physically reach.

        Steps the same dynamics forward with the most heat in and the most heat
        out each step (sources at full power, every transfer at its maximum, the
        demand and the loss), and clips to the hard bounds where a step has one.
        A step without a hard bound (a short or null list, a floor priced for
        recovery or in the lag dead zone) stays open, so a big-M built from this
        range is valid at any temperature the plan can produce. Heat quantities
        are kWh per step; zone_loss is UA * dt (kWh/K per step).
        """

        def _hard(values, t):
            if not values or t >= len(values) or values[t] is None:
                return None
            v = float(values[t])
            return None if np.isnan(v) else v

        lo = hi = float(start_temperature)
        low, high = lo, hi
        for t in range(n - 1):
            heat = source_heat if t >= lag else 0.0
            gain = transfer_heat + max(-float(demand[t]), 0.0)
            drain = transfer_heat + max(float(demand[t]), 0.0)
            if sense == "heat":
                gain += heat
            else:
                drain += heat
            if flat_loss is not None:
                gain += max(-float(flat_loss[t]), 0.0)
                drain += max(float(flat_loss[t]), 0.0)
                next_lo, next_hi = lo, hi
            else:
                # T + a * (outdoor - T) is linear in T: its extremes lie at the
                # ends of the current range (a > 1 flips them).
                a = conversion * zone_loss
                ends = [(1 - a) * v + a * float(outdoor[t]) for v in (lo, hi)]
                next_lo, next_hi = min(ends), max(ends)
            lo = next_lo - conversion * drain
            hi = next_hi + conversion * gain
            floor, ceiling = _hard(min_temperatures, t + 1), _hard(max_temperatures, t + 1)
            if floor is not None:
                lo = max(lo, floor)
            if ceiling is not None:
                hi = min(hi, ceiling)
            hi = max(hi, lo)
            low, high = min(low, lo), max(high, hi)
        return low, high

    def _warn_bound_beyond_every_overshoot(
        self, tank_id, load_ids, source_overshoots, sense, min_temperatures, max_temperatures
    ):
        """Warn when a resolved bound lies beyond every source's threshold.

        A continuous source does not heat (or cool) in a step that would end
        beyond its overshoot_temperature, so when every source of the tank is
        continuous and has one, a floor above all of them (a ceiling below them
        when cooling) can only be held by a tank that already starts there. The
        compiler checks the static list; this checks the bound the solver uses,
        including a weather-resolved min_temperature_curve.
        """
        if not source_overshoots or any(o is None for o in source_overshoots):
            return
        if any(self.optim_conf["treat_deferrable_load_as_semi_cont"][k] for k in load_ids):
            return
        is_cool = sense == "cool"
        limit = min(source_overshoots) if is_cool else max(source_overshoots)
        bounds = max_temperatures if is_cool else min_temperatures
        name = "max_temperatures" if is_cool else "min_temperatures"
        for t, val in enumerate(bounds):
            if t == 0 or val is None:
                continue
            if (float(val) < limit) if is_cool else (float(val) > limit):
                self.logger.warning(
                    "Shared tank %s: %s[%s]=%s lies beyond the overshoot_temperature "
                    "(%s) of every source feeding it; overshoot_temperature stops a "
                    "continuous source in any step that would end beyond it, so only "
                    "a tank that already starts there can hold that bound.",
                    tank_id,
                    name,
                    t,
                    val,
                    limit,
                )
                return

    def _warn_capped_level_below_min_power(
        self, store_label, k, cop_vals, thermal_cap, n_steps, after_dp=False, when=""
    ):
        """Warn when a capped source cannot run at some steps.

        `store_label` names the storage in the message ("Shared tank 'x'",
        "Thermal battery load"): the same cap applies to a source feeding a
        shared tank and to a standalone thermal_battery load.

        Where cap/COP < min_power, `cop * p <= cap` and `p >= min_power * bin` leave
        OFF as the only feasible state, whether the source is semi-continuous (its
        ON level is min(nominal, cap/COP)) or continuous, so the source is dropped
        at those steps. That is physically right (the unit cannot modulate below
        its floor), but it must not happen silently: warn rather than lower the
        floor. `when` names a later re-derivation of the level ("after a COP
        refresh"); the DP refinement (`after_dp`) and the relaxed-LP rebuild
        repeat the warning only when the number of affected steps changed.
        Returns that number.
        """
        cap_over_cop = float(thermal_cap) / np.maximum(np.asarray(cop_vals, dtype=float), 1e-9)
        min_powers = getattr(self, "_min_power_of_deferrable_loads", None)
        if min_powers is None:
            min_powers = self.optim_conf.get("minimum_power_of_deferrable_loads") or []
        min_power_k = float(min_powers[k]) if k < len(min_powers) and min_powers[k] else 0.0
        below_min = int(np.count_nonzero(cap_over_cop < min_power_k)) if min_power_k > 0 else 0
        counts = self.__dict__.setdefault("_capped_below_min_counts", {})
        repeat = after_dp or bool(when) or getattr(self, "_relaxed_rebuild", False)
        if repeat and counts.get(k) == below_min:
            return below_min
        counts[k] = below_min
        if below_min > 0:
            self.logger.warning(
                "%s: deferrable load %s cannot run at %s/%s steps%s; its "
                "min_power (%s W) exceeds the level max_thermal_power allows "
                "(cap/COP), so those steps are forced off.",
                store_label,
                k,
                below_min,
                n_steps,
                f" {when}" if when else (" after the DP COP refinement" if after_dp else ""),
                min_power_k,
            )
        return below_min

    @staticmethod
    def _has_building_demand(tank):
        """Whether the tank carries the fields of the physics building demand."""
        return all(
            key in tank for key in ("u_value", "envelope_area", "ventilation_rate", "heated_volume")
        )

    def _zone_internal_gains(self, tank, tank_id, p_load, required_len):
        """Internal gains of a building zone (kWh/step): the share of the household
        load forecast (W) that ends up as heat inside. Zero without a factor, and for
        a building_demand tank, which already gets them inside its physics demand.

        heat_topology already checks the range; a shared_thermal_tanks list sent at
        runtime does not go through it, so the factor is checked here too.
        """
        raw = tank.get("internal_gains_factor")
        if tank.get("loss_coefficient") is None or raw is None:
            return np.zeros(required_len)
        try:
            factor = np.nan if isinstance(raw, bool) else float(raw)
        except (TypeError, ValueError, OverflowError):
            factor = np.nan
        if not 0 <= factor <= 1:  # also refuses NaN
            raise ValueError(
                f"Shared tank {tank_id}: internal_gains_factor must be a number "
                f"between 0 and 1, got {raw!r}"
            )
        if factor == 0 or self._has_building_demand(tank):
            return np.zeros(required_len)
        load_w = np.asarray(p_load, dtype=float).reshape(-1)[:required_len]
        return load_w * factor / 1000.0 * self.time_step

    def _add_shared_thermal_tank_constraints(
        self, constraints, tank_idx, data_opt, p_load, transfer_vars=None
    ):
        """Build dynamics for ONE shared thermal tank fed by MULTIPLE sources.

        Each source `k` in `tank['load_ids']` contributes
            cop_k[t] * p_deferrable[k][t] / 1000 * dt  (kWh thermal)
        where cop_k is resolved via utils.resolve_thermal_battery_cop (Carnot
        for heat pumps, flat for constant-efficiency sources like gas). A tank may
        also exchange heat with another tank via `transfer_vars` (e.g. a buffer
        feeding a room) - the matching transfer power is added/subtracted here.

        Returns: (predicted_temp_var, heating_demand_arr, penalty_term) where
        penalty_term is the signed comfort penalty (<= 0, added to the Maximize
        objective) or None when no desired_temperatures are configured.
        """
        tank = self._get_shared_thermal_tanks()[tank_idx]
        tank_id = tank.get("id", f"tank{tank_idx}")
        required_len = self.num_timesteps
        load_ids = [int(k) for k in tank.get("load_ids", [])]
        # A tank with no sources is still real if another tank feeds it (a room
        # heated only by the buffer) - build it when it is a transfer endpoint.
        is_transfer_endpoint = any(
            tr["from"] == tank_id or tr["to"] == tank_id for tr in self._get_tank_transfers()
        )
        if not load_ids and not is_transfer_endpoint:
            return None, None, None

        # Tank physics. A building zone can declare its heat capacity directly via
        # `thermal_mass` (kWh/K); a water store derives it from volume/density/cp.
        # conversion is degC gained per kWh of net heat (== 1 / heat_capacity).
        thermal_mass = tank.get("thermal_mass")
        if thermal_mass is not None:
            thermal_mass = float(thermal_mass)
            if thermal_mass <= 0:
                raise ValueError(f"Shared tank {tank_id}: thermal_mass must be > 0 kWh/K")
            conversion = 1.0 / thermal_mass
        else:
            volume = tank.get("volume")
            density = tank.get("density", 1000)
            heat_capacity = tank.get("heat_capacity", 4.186)
            if volume is None or volume <= 0 or density <= 0 or heat_capacity <= 0:
                raise ValueError(
                    f"Shared tank {tank_id}: positive volume/density/heat_capacity "
                    "(or a thermal_mass) required"
                )
            conversion = 3600 / (density * heat_capacity * volume)

        # Optional building-zone behaviour. None/0 keeps the existing fixed-loss,
        # zero-lag water-tank dynamics unchanged.
        #   loss_coefficient (kW/K) -> state-dependent loss UA*(T-outdoor)
        #   thermal_inertia  (h)    -> heat input lags the temperature by L steps
        loss_coefficient = tank.get("loss_coefficient")
        if loss_coefficient is not None:
            loss_coefficient = float(loss_coefficient)
            if loss_coefficient < 0:
                raise ValueError(f"Shared tank {tank_id}: loss_coefficient must be >= 0 kW/K")
        # Same whole-step convention as the per-load thermal_config path (truncate),
        # clamped to the horizon so the lagged window never runs past it.
        lag_steps = max(
            0,
            min(
                int(float(tank.get("thermal_inertia", 0.0)) / self.time_step),
                required_len - 1,
            ),
        )
        if lag_steps > 0 and not load_ids:
            # The lag applies to this storage's own sources; tank-to-tank transfers
            # are not lagged, so on a storage fed only by transfers it does nothing.
            self.logger.warning(
                "Shared tank '%s': thermal_inertia has no effect on a storage fed only "
                "by tank-to-tank transfers (transfers are not lagged)",
                tank_id,
            )
            lag_steps = 0

        start_temperature = float(tank.get("start_temperature", 20.0))
        max_temperatures_list = tank.get("max_temperatures", [])
        if not max_temperatures_list:
            raise ValueError(f"Shared tank {tank_id}: requires non-empty max_temperatures")

        base_loss = tank.get("thermal_loss", 0.045)

        # Outdoor temperature - needed for COP, demand, and the optional
        # weather-compensated min_temperature_curve.
        outdoor_temp_arr = self._get_clean_outdoor_temp(data_opt, required_len)

        # Weather-compensated minimum temperature: if `min_temperature_curve` is set,
        # the tank floor follows the heating curve (radiator emission floor). Combined
        # with any static `min_temperatures` via element-wise max so the more
        # conservative floor wins.
        min_temperatures_list = utils.resolve_min_temperatures(tank, outdoor_temp_arr, required_len)
        if not min_temperatures_list:
            raise ValueError(
                f"Shared tank {tank_id}: requires non-empty min_temperatures "
                "or min_temperature_curve"
            )
        self._shared_tank_min_floors[tank_idx] = list(min_temperatures_list)

        # Heating demand resolution: demand models are ADDITIVE (issue #539).
        # The heat_topology compiler folds a `profile` consumer AND a
        # `building_demand` consumer into the same storage, so a tank may
        # serve hot-water draw-off and space heating at once. Standing losses
        # are counted exactly once: the flat hot-water loss when a draw-off
        # profile is present (the tank is then a hot-water store), the signed
        # indoor/outdoor loss otherwise - single-model configs keep their
        # previous behaviour. The two building models (explicit physics vs
        # HDD) stay mutually exclusive: a building is modelled one way.
        thermal_balance = np.zeros(required_len)
        hot_water = self._resolve_draw_off_demand(tank, base_loss, required_len)
        if hot_water is not None:
            draw_off_demand, thermal_losses = hot_water
            thermal_balance = thermal_balance + np.asarray(draw_off_demand)[:required_len]
        else:
            # Signed kW magnitude -> kWh/timestep (see _loss_kw_to_timestep_energy).
            thermal_losses = self._loss_kw_to_timestep_energy(
                np.array(
                    utils.calculate_thermal_loss_signed(
                        outdoor_temperature_forecast=outdoor_temp_arr.tolist(),
                        indoor_temperature=start_temperature,
                        base_loss=base_loss,
                    )[:required_len]
                )
            )
        if self._has_building_demand(tank):
            # Without an explicit target, a building-only store is assumed to be
            # the room itself (its floor is the indoor target). A combi tank with
            # a draw-off profile is a hot-water store, whose floor is far above
            # room temperature, so it falls back to 20 C instead.
            if hot_water is not None or not min_temperatures_list:
                default_indoor = 20.0
            else:
                default_indoor = min_temperatures_list[0]
            indoor_target_temp = tank.get("indoor_target_temperature", default_indoor)
            # Window solar and internal gains belong INSIDE the physics demand
            # model, exactly as the per-load thermal_battery path passes them.
            # The heat_topology compiler folds window_area / shgc /
            # internal_gains_factor from a building_demand consumer onto the
            # tank; dropping them here left the demand at the raw envelope
            # loss (U*A*dT + ventilation).
            window_area = tank.get("window_area", None)
            # An explicit JSON null means "use the default", as elsewhere.
            shgc = float(tank.get("shgc") if tank.get("shgc") is not None else 0.6)
            internal_gains_factor = float(tank.get("internal_gains_factor") or 0.0)
            solar_irradiance = None
            if "ghi" in data_opt.columns and window_area is not None:
                vals = np.asarray(data_opt["ghi"].values, dtype=float)
                if len(vals) < required_len:
                    vals = np.concatenate((vals, np.zeros(required_len - len(vals))))
                solar_irradiance = vals[:required_len]
            internal_gains_forecast = p_load if internal_gains_factor > 0 else None
            demand = utils.calculate_thermal_balance_physics(
                u_value=tank["u_value"],
                envelope_area=tank["envelope_area"],
                ventilation_rate=tank["ventilation_rate"],
                heated_volume=tank["heated_volume"],
                indoor_target_temperature=indoor_target_temp,
                outdoor_temperature_forecast=outdoor_temp_arr.tolist(),
                optimization_time_step=int(self.freq.total_seconds() / 60),
                solar_irradiance_forecast=solar_irradiance,
                window_area=window_area,
                shgc=shgc,
                internal_gains_forecast=internal_gains_forecast,
                internal_gains_factor=internal_gains_factor,
                sense=tank.get("sense") or "heat",
            )
            thermal_balance = thermal_balance + np.array(demand[:required_len])
        elif "specific_heating_demand" in tank and "area" in tank:
            if str(tank.get("sense") or "heat").strip().lower() == "cool":
                self.logger.warning(
                    "Shared tank %s: the degree-day (specific_heating_demand) "
                    "demand model is heating-only; sense='cool' will be treated "
                    "as heating. Configure the physics model (u_value, "
                    "envelope_area, ventilation_rate, heated_volume) for cooling "
                    "demand.",
                    tank_id,
                )
            demand = utils.calculate_heating_demand(
                specific_heating_demand=tank["specific_heating_demand"],
                floor_area=tank["area"],
                outdoor_temperature_forecast=outdoor_temp_arr.tolist(),
                base_temperature=tank.get("base_temperature", 18.0),
                annual_reference_hdd=tank.get("annual_reference_hdd", 3000.0),
                optimization_time_step=int(self.freq.total_seconds() / 60),
            )
            thermal_balance = thermal_balance + np.array(demand[:required_len])

        # Apply surface solar gain if configured at the tank level
        solar_gain = utils.calculate_surface_solar_gain(
            tank,
            data_opt["ghi"].values if "ghi" in data_opt.columns else None,
            optimization_time_step_minutes=int(self.freq.total_seconds() / 60),
            length=required_len,
        )
        if solar_gain is not None:
            thermal_balance = thermal_balance - solar_gain

        # Window solar gain for a building zone (kWh/step): sunlight transmitted
        # through glazing (window_area m2 * SHGC) offsets the heat the zone needs,
        # so on a sunny day the plan coasts instead of heating. Reuses the GHI
        # forecast already fetched for PV. Only for zone tanks (loss_coefficient):
        # a building_demand tank receives its window solar and internal gains inside
        # the physics demand call above.
        if (
            tank.get("loss_coefficient") is not None
            and tank.get("window_area")
            and "ghi" in data_opt.columns
        ):
            ghi = np.asarray(data_opt["ghi"].values)[:required_len]
            shgc = float(tank.get("shgc", 0.6))
            dt_h = self.freq.total_seconds() / 3600.0
            window_gain = ghi * float(tank["window_area"]) * shgc / 1000.0 * dt_h
            thermal_balance = thermal_balance - window_gain

        # Internal gains of a building zone, as for the windows above.
        thermal_balance = thermal_balance - self._zone_internal_gains(
            tank, tank_id, p_load, required_len
        )

        tank_sense_norm = utils.normalize_heat_cool_mode(
            tank.get("sense") or "heat",
            field_name="sense",
            context=f"shared tank {tank_id}",
        )
        heating_demand = (
            thermal_balance if tank_sense_norm == "cool" else np.maximum(thermal_balance, 0.0)
        )

        # Per-source COP arrays (HP uses Carnot, gas / oil / district use flat
        # efficiency). Resolve each source's conversion factor from its config.
        cop_arrays: list = []
        # Optional per-source temperature ceiling (e.g. a heat pump capped at its
        # supply temperature). None = no cap (e.g. an electric booster).
        source_caps: list[float | None] = []
        # Optional per-source thermal-output ceiling (W): caps cop * p_deferrable
        # so a high COP cannot deliver more heat than the unit's rated output.
        # None = uncapped.
        source_thermal_caps: list[float | None] = []
        # Optional per-source soft threshold: the source is switched off while
        # the tank sits beyond it (used with the tank's desired_temperatures).
        # A source without its own value inherits the tank-level
        # overshoot_temperature, matching the compiler's storage-level field.
        source_overshoots: list[float | None] = []
        tank_overshoot = tank.get("overshoot_temperature")
        # The heat pump - the source whose COP depends on the achieved tank
        # temperature - is held as a cp.Parameter so the post-solve DP refinement
        # (see _refine_cop_with_dp) can correct it to the value consistent with the
        # globally-optimal temperature and re-solve. Other sources
        # (flat-efficiency gas/oil/district) stay constant numpy arrays.
        dp_hp_info = None
        for k in load_ids:
            src_cfg = self._get_load_source_config(k)
            cops = np.asarray(
                utils.resolve_thermal_battery_cop(
                    src_cfg, outdoor_temp_arr.tolist(), length=required_len
                )
            )
            # Only a HEATING-CURVE heat pump is DP-refinable: its supply (hence COP)
            # tracks the achieved tank temperature, so driving the tank above the curve
            # makes the static COP optimistic. A fixed supply_temperature source is
            # physically capped at its supply - its COP is constant by design and the
            # static value is already exact - so it is left as a constant array.
            is_hp = src_cfg.get("efficiency") is None and bool(
                src_cfg.get("heating_curve") or src_cfg.get("cooling_curve")
            )
            # With cop_solver 'static' the refinement never runs, so the COP stays a
            # constant array and the problem is exactly the one without this feature.
            refinable = is_hp and self._cop_solver != "static"
            if refinable and dp_hp_info is None:
                cop_param = cp.Parameter(
                    required_len, nonneg=True, value=cops, name=f"cop_{tank_id}_{k}"
                )
                cop_arrays.append(cop_param)
                dp_hp_info = {
                    "load_idx": k,
                    "sense": utils.normalize_heat_cool_mode(
                        src_cfg.get("sense") or "heat", field_name="sense", context="thermal_source"
                    ),
                    "cop_param": cop_param,
                    "cop_static": cops,
                    "carnot": float(src_cfg.get("carnot_efficiency", 0.4)),
                    "source_temperature": src_cfg.get("source_temperature"),
                    "approach": float(self.optim_conf.get("cop_hx_approach", 5.0)),
                    "nominal_power": float(src_cfg.get("nominal_power", 0.0))
                    or float(
                        max(np.atleast_1d(self.optim_conf["nominal_power_of_deferrable_loads"][k]))
                    ),
                    # Rated thermal ceiling (W, None = uncapped): forwarded to the DP so
                    # its trajectories respect the same physical limit the LP's
                    # max_thermal_power constraint enforces on cop * p_deferrable.
                    "max_thermal_power": src_cfg.get("max_thermal_power"),
                }
            else:
                if refinable:
                    # A second curve-driven heat pump on the same tank: only the
                    # first is DP-refined (one COP Parameter per tank), so this one
                    # keeps its pre-solve static COP. Say so - a silently mispriced
                    # source is invisible to the user.
                    self.logger.warning(
                        "Shared tank '%s': load %s is a second curve-driven heat pump; "
                        "only the first is DP-refined, this one keeps its static COP.",
                        tank_id,
                        k,
                    )
                cop_arrays.append(cops)
            # scalar, per-step list, or None (uncapped)
            source_caps.append(src_cfg.get("max_supply_temperature"))
            # scalar W, or None (uncapped thermal output)
            source_thermal_caps.append(src_cfg.get("max_thermal_power"))
            # null on the source means "not set": inherit the storage's threshold.
            own_overshoot = src_cfg.get("overshoot_temperature")
            source_overshoots.append(own_overshoot if own_overshoot is not None else tank_overshoot)

        # Comfort sense (heat vs cool). The compiler propagates the destination
        # storage's comfort_sense onto tank["sense"]; default to heat for legacy
        # configs. sense_coeff = +1 for heating (source adds heat), -1 for cooling
        # (source removes heat) — mirrors the per-load thermal paths.
        tank_sense = utils.normalize_heat_cool_mode(
            tank.get("sense") or "heat",
            field_name="sense",
            context=f"shared tank {tank_id}",
        )
        sense_coeff = 1 if tank_sense == "heat" else -1

        # Build CVXPY tank temperature variable
        predicted_temp = cp.Variable(required_len, name=f"temp_shared_{tank_id}")
        constraints.append(predicted_temp[0] == start_temperature)

        # Per-step loss (kWh). With a loss_coefficient the loss is STATE-dependent
        # - UA*(T[t]-outdoor[t]) - so a building-zone tank's temperature is free to
        # drift inside its comfort band (the term is linear in the temperature
        # variable, so the problem stays DPP/affine). Otherwise the precomputed
        # fixed-reference standing loss is used, unchanged.
        if loss_coefficient is not None:
            loss_vec = loss_coefficient * (predicted_temp - outdoor_temp_arr) * self.time_step
        else:
            loss_vec = thermal_losses

        # Heat input is the SUM of contributions from all member sources
        # raw_heat[t] = sum_k(cop_k[t] * p_deferrable[k][t] / 1000 * dt). With
        # thermal_inertia the heat from L steps earlier is what moves T[t+1].
        L = lag_steps

        def _raw_heat(upper):
            total = 0
            for k, cops in zip(load_ids, cop_arrays):
                p_k = self.vars["p_deferrable"][k]
                total = total + cp.multiply(cops[:upper], p_k[:upper]) / 1000 * self.time_step
            return total

        # Net tank->tank transfer per step (kWh): +inflow (this tank is a 'to'),
        # -outflow (this tank is a 'from'). Length required_len-1; zeros if none.
        xfer_net = np.zeros(required_len - 1)
        # The same for the last step, whose end lies past the horizon (used only
        # by the overshoot gate below), and a bound on how far it can move.
        xfer_last = 0.0
        xfer_last_span = 0.0
        for tr in self._get_tank_transfers() if transfer_vars else []:
            q_var = transfer_vars.get((tr["from"], tr["to"]))
            if q_var is None:
                continue
            if tr["to"] == tank_id:
                xfer_net = xfer_net + q_var[:-1] * self.time_step
                xfer_last = xfer_last + q_var[-1] * self.time_step
            if tr["from"] == tank_id:
                xfer_net = xfer_net - q_var[:-1] * self.time_step
                xfer_last = xfer_last - q_var[-1] * self.time_step
            if tank_id in (tr["to"], tr["from"]):
                # A passive flow has no power limit: bound it as an unset limit is.
                max_w = 1e6 if tr.get("passive") else float(tr["max_transfer_power"])
                xfer_last_span += max_w / 1000 * self.time_step

        # First-order thermal dynamics: T[t+1] = T[t] + conversion*(heat - demand - loss).
        # sense_coeff flips the SOURCE term so a cool-sense tank's sources remove heat
        # (a reversible heat pump in cooling mode lowers the tank temperature); the
        # tank->tank transfers, demand and losses keep their physical signs.
        prior_heat = self._resolve_prior_heat(
            tank.get("prior_heat"),
            L,
            f"Shared tank {tank_id}",
            full_lag=int(float(tank.get("thermal_inertia", 0.0)) / self.time_step),
        )
        if L <= 0:
            constraints.append(
                predicted_temp[1:]
                == predicted_temp[:-1]
                + conversion
                * (sense_coeff * _raw_heat(-1) + xfer_net - thermal_balance[:-1] - loss_vec[:-1])
            )
        else:
            # Dead zone: the first L steps receive no heat from THIS horizon's own
            # sources yet (transfers still apply - they are not subject to the source
            # lag). They do receive heat committed BEFORE the horizon that is still in
            # flight: prior_heat (thermal kWh per step, oldest first). Zero when absent,
            # which reproduces the previous cold-start behaviour exactly.
            constraints.append(
                predicted_temp[1 : 1 + L]
                == predicted_temp[:L]
                + conversion
                * (sense_coeff * prior_heat + xfer_net[:L] - thermal_balance[:L] - loss_vec[:L])
            )
            # At the top of the clamp (L == required_len - 1) the dead zone above
            # already covers the whole remaining horizon, so this block spans zero
            # rows: there is nothing left for it to constrain, and building it anyway
            # is a cvxpy dimension error.
            if 1 + L < required_len:
                constraints.append(
                    predicted_temp[1 + L :]
                    == predicted_temp[L:-1]
                    + conversion
                    * (
                        sense_coeff * _raw_heat(-1 - L)
                        + xfer_net[L:]
                        - thermal_balance[L:-1]
                        - loss_vec[L:-1]
                    )
                )

        # Recovery grace: if the tank STARTS below a hard minimum it must satisfy
        # soon (a momentary out-of-band sensor read - e.g. a zone dips below its
        # comfort floor on a cold morning), demanding the full min from t=1 is
        # infeasible for a rate-limited tank that cannot jump back into band in one
        # step, and the relaxed-LP fallback cannot rescue that conflict. Instead the
        # tank's floors are priced for this run (see below). Index 0 is the pinned
        # live start and is never bounded (see _add_temp_bound), so only the
        # constrained floors at t >= 1 drive the trigger - a setback floor that
        # rises only at t >= 1 (where min_temperatures[0] may sit below the start)
        # is caught too. Only near-term floors (the first
        # SHARED_TANK_START_RECOVERY_STEPS steps) trigger it: a floor that steps up
        # later (e.g. a scheduled legionella cycle) can be reached by planning
        # ahead and stays hard.
        constrained_floors = [
            v
            for t, v in enumerate(min_temperatures_list)
            if 1 <= t <= SHARED_TANK_START_RECOVERY_STEPS and v is not None
        ]
        max_deficit = max((v - start_temperature for v in constrained_floors), default=0.0)
        recovery_idx, recovery_floor = [], []
        if max_deficit > 1e-6:
            # Every floor from t=1 on is priced instead of hard: how long recovery
            # takes depends on the sources, the losses (which grow as the tank
            # warms) and any heat arriving through transfers, and no estimate of
            # that is safe. The penalty dominates energy prices, so the floor is
            # still met wherever the tank can reach it.
            min_temperatures_list = list(min_temperatures_list)
            for t in range(1, min(len(min_temperatures_list), required_len)):
                cfg = min_temperatures_list[t]
                if cfg is None:
                    continue
                recovery_idx.append(t)
                recovery_floor.append(cfg)
                min_temperatures_list[t] = None
            if recovery_idx:
                self.logger.info(
                    "Shared tank '%s': start %.1f C below a near-term floor (max shortfall "
                    "%.1f C) - its floors are priced instead of hard this run so it can "
                    "recover as fast as its sources allow",
                    tank_id,
                    start_temperature,
                    max_deficit,
                )

        # Thermal-inertia dead zone: over the first L steps no source heat arrives,
        # so the temperature there does not depend on this run's source decisions.
        # A hard floor at those steps would make a zone that sits on its floor
        # (where the optimizer parks it) infeasible on the next run; price the
        # shortfall instead, like the recovery window above.
        if L > 0:
            min_temperatures_list = list(min_temperatures_list)
            recovered = set(recovery_idx)
            for t in range(1, min(L, required_len - 1) + 1):
                if t < len(min_temperatures_list) and min_temperatures_list[t] is not None:
                    if t not in recovered:
                        recovery_idx.append(t)
                        recovery_floor.append(min_temperatures_list[t])
                    min_temperatures_list[t] = None

        # Free gains or losses past a bound: sun through the windows can carry a
        # heated zone past its maximum with every source off (a cold night does
        # the same to a cooled store and its minimum). No plan can then keep that
        # bound, so the run would be infeasible; it is priced for this run
        # instead, like a store that starts below its minimum. The check only
        # fires on a store no plan could keep in band: a transfer that could
        # carry the heat away, or a zone whose loss per step exceeds its
        # capacity (where the stepped path is not monotone), is left alone.
        relief_idx, relief_limit = [], []
        is_cool = tank_sense == "cool"
        transfers = self._get_tank_transfers() if transfer_vars else []
        sheds_by_transfer = any(tr["to" if is_cool else "from"] == tank_id for tr in transfers)
        zone_step = None if loss_coefficient is None else loss_coefficient * self.time_step
        if not sheds_by_transfer and (zone_step is None or conversion * zone_step <= 1.0):
            breach = self._free_gain_breach(
                start_temperature=start_temperature,
                conversion=float(conversion),
                net_out=np.asarray(thermal_balance, dtype=float)
                + (0.0 if loss_coefficient is not None else np.asarray(thermal_losses)),
                zone_loss=zone_step,
                outdoor=outdoor_temp_arr,
                hold=max_temperatures_list if is_cool else min_temperatures_list,
                limit=min_temperatures_list if is_cool else max_temperatures_list,
                n=required_len,
                sense=tank_sense,
                # Heat committed by earlier runs still arrives in the lag's dead
                # zone, whatever this run decides.
                source_tail=prior_heat,
            )
            if breach > 1e-6:
                if is_cool:
                    min_temperatures_list = list(min_temperatures_list)
                    priced = set(recovery_idx)
                    for t in range(1, min(len(min_temperatures_list), required_len)):
                        if min_temperatures_list[t] is not None and t not in priced:
                            recovery_idx.append(t)
                            recovery_floor.append(min_temperatures_list[t])
                        min_temperatures_list[t] = None
                else:
                    max_temperatures_list = list(max_temperatures_list)
                    for t in range(1, min(len(max_temperatures_list), required_len)):
                        if max_temperatures_list[t] is not None:
                            relief_idx.append(t)
                            relief_limit.append(max_temperatures_list[t])
                            max_temperatures_list[t] = None
                self.logger.info(
                    "Shared tank '%s': free gains or losses alone carry it %.1f C past its "
                    "%s - that bound is priced instead of hard this run",
                    tank_id,
                    breach,
                    "minimum" if is_cool else "maximum",
                )

        # A passive flow cannot be switched off, so the storage it feeds has no say
        # in the heat it gets: a cold slab can let the room fall below its minimum
        # and a hot one push it past its maximum, whatever the plan does. Price the
        # receiver's bounds instead of making the run infeasible; the penalty
        # dominates energy prices, so they hold wherever a plan can hold them. The
        # hard limit moves out by THERMAL_FREE_GAIN_RELIEF to keep big-M terms finite.
        # A storage that passes the heat on through a passive flow of its own (a slab
        # between the heating water and the room) keeps its hard bounds. The DP COP
        # refinement knows nothing of the priced bounds: it keeps the configured band.
        dp_min_temperatures, dp_max_temperatures = min_temperatures_list, max_temperatures_list
        bound_penalty = SHARED_TANK_START_RECOVERY_PENALTY
        passive_flows = [tr for tr in self._get_tank_transfers() if tr.get("passive")]
        passive_receiver = any(tr["to"] == tank_id for tr in passive_flows) and not any(
            tr["from"] == tank_id for tr in passive_flows
        )
        if passive_receiver:
            # Under self-consumption grid import costs SELF_CONSUMPTION_BIGM times the
            # tariff: scale the penalty alike, so the bounds still win against it.
            if self.costfun == "self-consumption":
                bound_penalty *= SELF_CONSUMPTION_BIGM
            min_temperatures_list = list(min_temperatures_list)
            max_temperatures_list = list(max_temperatures_list)
            for t in range(1, required_len):
                low = min_temperatures_list[t] if t < len(min_temperatures_list) else None
                if low is not None and not np.isnan(low):
                    recovery_idx.append(t)
                    recovery_floor.append(low)
                    min_temperatures_list[t] = low - THERMAL_FREE_GAIN_RELIEF
                high = max_temperatures_list[t] if t < len(max_temperatures_list) else None
                if high is not None and not np.isnan(high):
                    relief_idx.append(t)
                    relief_limit.append(high)
                    max_temperatures_list[t] = high + THERMAL_FREE_GAIN_RELIEF

        # Hard min/max temperature bounds (shared helper; index 0 already pinned).
        self._add_temp_bound(
            constraints, predicted_temp, min_temperatures_list, None, required_len, lower=True
        )
        self._add_temp_bound(
            constraints, predicted_temp, max_temperatures_list, None, required_len, lower=False
        )
        source_heat = sum(
            _cop_upper_bound(cops)
            * float(np.max(np.atleast_1d(self.optim_conf["nominal_power_of_deferrable_loads"][k])))
            / 1000
            * self.time_step
            for k, cops in zip(load_ids, cop_arrays)
        )
        self._shared_tank_reach[tank_id] = self._shared_tank_reachable_range(
            start_temperature=start_temperature,
            conversion=float(conversion),
            source_heat=source_heat,
            sense=tank_sense,
            lag=L,
            transfer_heat=xfer_last_span,
            demand=np.asarray(thermal_balance, dtype=float),
            flat_loss=None if loss_coefficient is not None else np.asarray(thermal_losses),
            zone_loss=None
            if loss_coefficient is None
            else float(loss_coefficient) * self.time_step,
            outdoor=np.asarray(outdoor_temp_arr, dtype=float),
            min_temperatures=min_temperatures_list,
            max_temperatures=max_temperatures_list,
            n=required_len,
        )

        # Per-source temperature ceiling. A source with `max_supply_temperature`
        # (e.g. a heat pump that cannot raise water above its supply/condenser
        # temperature) may only inject heat while the tank is at or below that
        # ceiling; a source without a cap (e.g. an electric booster) can drive the
        # tank up to the tank's own max_temperatures. Big-M gate: allow_k[t] == 1
        # permits source k at step t, and is only allowed while temp[t] <= cap.
        # The gate is a physical limit, so it is kept (booleans included) in the
        # relaxed-LP fallback rebuild too - same treatment as the tank's hard
        # min/max temperatures; the fallback must not publish a plan the
        # hardware cannot execute.
        finite_max_temps = [v for v in max_temperatures_list if v is not None]
        tank_temp_ub = max(finite_max_temps) if finite_max_temps else None
        if relief_idx:
            # The maximum is priced this run: size big-M terms from what the
            # store can physically reach instead.
            tank_temp_ub = self._shared_tank_reach[tank_id][1]
        # The ceiling is a heating limit: on a cooling storage the gate would keep
        # a capped source off exactly while the storage is warm and needs cooling.
        if tank_sense == "cool" and any(cap is not None for cap in source_caps):
            self.logger.warning(
                "Shared tank %s cools: max_supply_temperature is a heating ceiling "
                "and is ignored for its sources.",
                tank_id,
            )
            source_caps = [None] * len(source_caps)
        for k, cap in zip(load_ids, source_caps):
            if cap is None:
                continue
            # cap may be a scalar or a per-step list (e.g. a weather-dependent
            # supply temperature). Broadcast / pad to the horizon length.
            if isinstance(cap, list | tuple | np.ndarray):
                cap_list = [float(x) for x in cap]
                if len(cap_list) < required_len:
                    cap_list += [cap_list[-1]] * (required_len - len(cap_list))
                cap_arr = np.array(cap_list[:required_len])
            else:
                cap_arr = np.full(required_len, float(cap))
            # M must dominate (max feasible tank temperature - cap), otherwise
            # allow_k = 0 would wrongly bound the tank temperature itself.
            # The start temperature counts too: index 0 is never bounded by the
            # tank's own maximum, so it can sit above every configured limit.
            big_m_temp = SHARED_TANK_CAP_BIG_M_TEMP
            temp_ub = max(v for v in (tank_temp_ub, float(start_temperature)) if v is not None)
            big_m_temp = max(big_m_temp, temp_ub - float(cap_arr.min()))
            nominal_k = self.optim_conf["nominal_power_of_deferrable_loads"][k]
            if isinstance(nominal_k, list | np.ndarray):
                nominal_k = max(nominal_k)
            allow_k = cp.Variable(required_len, boolean=True, name=f"src_below_cap_{tank_id}_{k}")
            p_k = self.vars["p_deferrable"][k]
            # A capped source may only inject heat at step t when the tank stays at or
            # below its ceiling BOTH at the start of the step (it cannot heat water
            # already hotter than its supply temperature) AND at t+1 (it must not push
            # the tank past the cap). Both ends are held to step t's ceiling: the heat
            # of step t is delivered under cap[t], even when cap[t+1] is higher.
            # allow_k[t] == 0 forces p_k[t] == 0; an uncapped source (e.g. an
            # electric booster) has no such gate and can go higher. Under
            # thermal_inertia the heat of step t reaches the tank L steps later, so
            # both ends are those of the step it arrives in; heat that arrives
            # past the horizon is not checked here.
            n_arrive = required_len - L
            constraints.append(
                predicted_temp[L:] - cap_arr[:n_arrive] <= big_m_temp * (1 - allow_k[:n_arrive])
            )
            if n_arrive > 1:
                constraints.append(
                    predicted_temp[L + 1 :] - cap_arr[: n_arrive - 1]
                    <= big_m_temp * (1 - allow_k[: n_arrive - 1])
                )
            constraints.append(p_k <= nominal_k * allow_k)

        # The temperature at the end of the last step lies past the horizon. It is
        # modelled here for the overshoot gate of continuous sources (their rule is
        # "no heat in a step that would end beyond the threshold") and for the
        # last-step bound of tank-to-tank transfers. end_step_span bounds how far
        # one step can move it.
        def _nominal(j):
            nom = self.optim_conf["nominal_power_of_deferrable_loads"][j]
            return max(nom) if isinstance(nom, list | np.ndarray) else nom

        # Same terms as the dynamics above: the source heat that arrives in
        # the last step (from L steps earlier under thermal_inertia), the
        # transfers, the demand and the (state-dependent, for a zone) loss.
        arrive = required_len - 1 - L
        heat_last = 0
        end_step_span = 0.0
        for j, cops in zip(load_ids, cop_arrays):
            # A DP-refinable heat pump's COP is a cp.Parameter that the
            # refinement re-values, so it stays symbolic here.
            if arrive >= 0:
                heat_last = (
                    heat_last
                    + cops[arrive] * self.vars["p_deferrable"][j][arrive] / 1000 * self.time_step
                )
            end_step_span += float(_nominal(j)) * _cop_upper_bound(cops) / 1000 * self.time_step
        if loss_coefficient is not None:
            loss_last = (
                loss_coefficient * (predicted_temp[-1] - outdoor_temp_arr[-1]) * self.time_step
            )
            temps = [v for v in (tank_temp_ub, float(start_temperature)) if v is not None]
            temps += [v for v in min_temperatures_list if v is not None]
            loss_span = (
                loss_coefficient
                * max(
                    abs(t - o)
                    for t in temps
                    for o in (min(outdoor_temp_arr), max(outdoor_temp_arr))
                )
                * self.time_step
            )
        else:
            loss_last = thermal_losses[-1]
            loss_span = abs(float(thermal_losses[-1]))
        temp_end = predicted_temp[-1] + conversion * (
            sense_coeff * heat_last + xfer_last - thermal_balance[-1] - loss_last
        )
        end_step_span = conversion * (
            end_step_span + xfer_last_span + abs(float(thermal_balance[-1])) + loss_span
        )

        self._shared_tank_end[tank_id] = (temp_end, end_step_span)

        # Per-source thermal-output ceiling. A source with `max_thermal_power`
        # caps its delivered heat (cop * electrical power) so a high COP - e.g. a
        # small mild-weather Carnot lift - cannot make the model deliver more heat
        # than the physical unit's rated thermal output. Unlike the temperature
        # ceiling above this is a straight linear power bound (no big-M gate) and
        # is DPP-safe: `cops` is either a cp.Parameter (a DP-refinable heat pump,
        # re-valued by _refine_cop_with_dp) or a constant array, and
        # parameter/const * variable <= const is affine - so the cap re-applies
        # with the refined COP on any DP re-solve.
        for k, thermal_cap, cops in zip(load_ids, source_thermal_caps, cop_arrays):
            if thermal_cap is None:
                continue
            p_k = self.vars["p_deferrable"][k]
            constraints.append(cp.multiply(cops, p_k) <= float(thermal_cap))
            source_id = self._get_load_source_config(k).get("source_id")
            if source_id is not None:
                self._thermal_cap_flows.setdefault(source_id, (float(thermal_cap), []))[1].append(
                    cp.multiply(cops, p_k)
                )
            # A semi-continuous member's ON level must come down with the cap:
            # its convention is the strict p == ON_level * bin equality, so with
            # the plain nominal a binding cap (cap/COP < nominal) leaves OFF as
            # the only feasible state and the source is silently abandoned.
            # Lower the ON level to min(nominal, cap/COP) per step - the unit
            # runs flat-out against whichever limit binds.
            on_level = getattr(self, "_semi_cont_on_level", {}).get(k)
            cop_vals = np.asarray(cops.value if hasattr(cops, "value") else cops, dtype=float)
            if on_level is not None:
                on_level.value = np.minimum(
                    on_level.value, float(thermal_cap) / np.maximum(cop_vals, 1e-9)
                )
            self._warn_capped_level_below_min_power(
                f"Shared tank '{tank_id}'", k, cop_vals, thermal_cap, required_len
            )

        # Soft comfort constraints (issue #539): the tank's desired_temperatures
        # set a comfort target whose shortfall is penalized in the objective
        # (same pattern as thermal_config / thermal_battery loads), and each
        # source with an overshoot_temperature is switched off while the tank
        # sits beyond its threshold - e.g. the heat pump stops at 55 C while
        # the electric element keeps going to 75 C. The desired temperature is
        # soft; the threshold is a hard stop for its source, like thermal_config's
        # overshoot_temperature (the compiler warns when it sits below a floor
        # every feeding source would need to reach).
        penalty_term = None
        desired_raw = tank.get("desired_temperatures")
        if isinstance(desired_raw, int | float):
            desired_temps_list = [float(desired_raw)] * required_len
        else:
            desired_temps_list = list(desired_raw or [])
        if desired_temps_list:
            sense = utils.normalize_heat_cool_mode(
                tank.get("sense") or "heat",
                field_name="sense",
                context=f"Shared tank {tank_id}",
            )
            sense_coeff = 1 if sense == "heat" else -1
            finite_min_temps = [v for v in min_temperatures_list if v is not None]

            self._warn_bound_beyond_every_overshoot(
                tank_id,
                load_ids,
                source_overshoots,
                sense,
                min_temperatures_list,
                max_temperatures_list,
            )
            for k, overshoot in zip(load_ids, source_overshoots):
                if overshoot is None:
                    continue
                overshoot = float(overshoot)
                # The indicator is two-sided, so M must dominate the distance
                # from the threshold to BOTH feasible temperature extremes,
                # including the pinned start temperature (index 0 is not bounded
                # by the configured band).
                big_m_os = SHARED_TANK_CAP_BIG_M_TEMP
                upper = [v for v in (tank_temp_ub, float(start_temperature)) if v is not None]
                big_m_os = max(big_m_os, max(upper) - overshoot)
                lower = [*finite_min_temps, float(start_temperature)]
                big_m_os = max(big_m_os, overshoot - min(lower))
                is_overshoot = self._overshoot_indicator(
                    constraints,
                    predicted_temp,
                    overshoot,
                    sense,
                    big_m_os,
                    f"is_overshoot_shared_{tank_id}_{k}",
                    required_len,
                )
                # Suppress THIS source beyond its threshold. A continuous source
                # can modulate, so it may heat at t as long as the tank at t+1
                # stays at or below the threshold; that also lets it heat from a
                # start above the threshold when the floor needs it. A
                # semi-continuous source runs at full power, so gating it on t+1
                # would forbid it from ever crossing the threshold (infeasible
                # when one full-power step lifts the tank past it); it is switched
                # off while the tank is beyond the threshold at the start of the
                # step instead.
                nominal_k = self.optim_conf["nominal_power_of_deferrable_loads"][k]
                if isinstance(nominal_k, list | np.ndarray):
                    nominal_k = max(nominal_k)
                p_k = self.vars["p_deferrable"][k]
                # Under thermal_inertia the heat of step t reaches the tank at
                # t+L+1, so each gate looks L steps further ahead.
                if self.optim_conf["treat_deferrable_load_as_semi_cont"][k]:
                    if L > 0:
                        constraints.append(p_k[:-L] <= nominal_k * (1 - is_overshoot[L:]))
                        constraints.append(p_k[-L:] <= nominal_k * (1 - is_overshoot[-1]))
                    else:
                        constraints.append(p_k <= nominal_k * (1 - is_overshoot))
                else:
                    # Steps whose heat lands inside the horizon are gated on the
                    # temperature it lands at; the rest on the modelled end
                    # temperature, so their heat cannot cross the threshold either.
                    cut = required_len - 1 - L
                    if cut > 0:
                        constraints.append(p_k[:cut] <= nominal_k * (1 - is_overshoot[1 + L :]))
                    allow_end = cp.Variable(boolean=True, name=f"os_end_{tank_id}_{k}")
                    big_m_end = big_m_os + end_step_span
                    if sense == "heat":
                        constraints.append(temp_end - overshoot <= big_m_end * (1 - allow_end))
                    else:
                        constraints.append(temp_end - overshoot >= -big_m_end * (1 - allow_end))
                    constraints.append(p_k[max(cut, 0) :] <= nominal_k * allow_end)

            # Comfort-shortfall penalty toward the desired band (shared helper):
            # only deviation below desired (heat) / above (cool) is priced.
            penalty_term = self._comfort_penalty(
                predicted_temp,
                desired_temps_list,
                None,
                tank.get("penalty_factor", 10),
                sense_coeff,
                required_len,
            )

        # Inside the recovery window the configured floor is soft: price every
        # degree below it so the tank recovers as fast as its sources allow.
        if recovery_idx:
            shortfall = cp.pos(np.array(recovery_floor) - predicted_temp[recovery_idx])
            recovery_term = -bound_penalty * cp.sum(shortfall)
            if passive_receiver:
                self._passive_bound_misses.append(cp.sum(shortfall))
            penalty_term = recovery_term if penalty_term is None else penalty_term + recovery_term
        if relief_idx:
            excess = cp.pos(predicted_temp[relief_idx] - np.array(relief_limit))
            relief_term = -bound_penalty * cp.sum(excess)
            if passive_receiver:
                self._passive_bound_misses.append(cp.sum(excess))
            penalty_term = relief_term if penalty_term is None else penalty_term + relief_term

        # Register a heat-pump tank for the post-solve DP COP refinement. We capture
        # the handles needed to (a) test COP consistency after the solve and (b) run
        # the buffer DP on the tank's realised demand. Constant-efficiency-only tanks
        # (no heat pump) are never registered - the static COP is already exact there.
        # A tank is registered when it has a curve-driven (refinable) heat-pump source,
        # heating OR cooling (thermal_dp runs in the matching mode; sense is carried in
        # dp_hp_info). A fixed-supply source has a constant COP (is_hp is False above,
        # so dp_hp_info stays None) and keeps its exact static COP. The one cooling
        # exception - a cool tank with a COUPLED store - is skipped at registration
        # below (thermal_dp does not support that combination yet).
        _dp_active = dp_hp_info is not None and self._cop_solver != "static"
        if _dp_active:
            if not hasattr(self, "_dp_tank_entries"):
                self._dp_tank_entries = []
            backup = None
            for k in load_ids:
                if k == dp_hp_info["load_idx"]:
                    continue
                bcfg = self._get_load_source_config(k)
                if bcfg.get("efficiency") is not None:  # a flat-efficiency backup (gas/oil)
                    bnom = max(
                        np.atleast_1d(self.optim_conf["nominal_power_of_deferrable_loads"][k])
                    )
                    backup = {
                        "load_idx": k,
                        "efficiency": float(bcfg["efficiency"]),
                        "nominal_power": float(bnom),
                    }
                    break
            # Optional coupled store: the largest-capacity tank this tank feeds (e.g. a
            # pool). The DP refines the two jointly so super-heating accounts for what
            # the coupled store can bank. Its hard floor is the raw min (see below) so
            # the DP stays as feasible as the LP; comfort toward target is left to the LP.
            coupled = None
            for tr in self._get_tank_transfers() if transfer_vars else []:
                if tr["from"] != tank_id:
                    continue
                tgt = next(
                    (s for s in self._get_shared_thermal_tanks() if s.get("id") == tr["to"]), None
                )
                if tgt is None:
                    continue
                tm = tgt.get("thermal_mass")
                if tm is not None:
                    hc = float(tm)
                elif tgt.get("volume"):
                    hc = (
                        float(tgt.get("density", 1000))
                        * float(tgt.get("heat_capacity", 4.186))
                        * float(tgt["volume"])
                        / 3600.0
                    )
                else:
                    continue
                if hc < 20.0 or (coupled is not None and hc <= coupled["heat_capacity"]):
                    continue  # couple only to a substantial banking store, the largest one
                des = tgt.get("desired_temperatures")
                des_v = min(np.atleast_1d(des)) if des is not None else None
                cmins = [v for v in (tgt.get("min_temperatures") or []) if v is not None]
                cmaxs = [v for v in (tgt.get("max_temperatures") or []) if v is not None]
                # Hard floor = the coupled store's RAW min, matching the LP's hard
                # constraint. Using desired-1 here (to keep the pool near target) makes
                # the coupled DP STRICTER than the LP, so it declares infeasible - and
                # skips COP refinement entirely - on configs the LP solves by letting the
                # pool drain softly. Comfort toward `desired` is still enforced by the LP
                # re-solve; the DP only needs the true bankable capacity (down to min).
                floor = (
                    float(min(cmins))
                    if cmins
                    else (
                        (float(des_v) - 1.0)
                        if des_v is not None
                        else float(tgt.get("start_temperature", 26.0)) - 1.0
                    )
                )
                coupled = {
                    "to": tr["to"],
                    "heat_capacity": hc,
                    "loss_coefficient": float(tgt.get("loss_coefficient") or 0.0),
                    "min_temp": floor,
                    "max_temp": float(max(cmaxs))
                    if cmaxs
                    else float(tgt.get("start_temperature", 30.0)) + 3.0,
                    "start_temperature": float(tgt.get("start_temperature", floor + 0.5)),
                    "coupling_coeff": float(tr.get("transfer_coefficient", 1.0)),
                    "coupling_max_power": float(tr.get("max_transfer_power", 20000.0)),
                    "q_var": transfer_vars.get((tr["from"], tr["to"])),
                }
            # Non-coupled receivers: every OTHER downstream store this tank feeds (the
            # coupled store above is excluded). At refinement time their draw on this tank
            # is replaced by their own comfort need (the loss to hold their target), not
            # the realised transfer - which scales with this tank's banked temperature and
            # would poison the DP's demand.
            coupled_to = coupled["to"] if coupled is not None else None
            non_coupled_receivers = []
            for tr in self._get_tank_transfers() if transfer_vars else []:
                if tr["from"] != tank_id or tr["to"] == coupled_to:
                    continue
                rq = transfer_vars.get((tr["from"], tr["to"]))
                if rq is None:
                    continue
                rtgt = next(
                    (s for s in self._get_shared_thermal_tanks() if s.get("id") == tr["to"]), None
                )
                if rtgt is None or rtgt.get("loss_coefficient") is None:
                    # Only a zone's need can be estimated independently of this tank
                    # (loss to hold its target). For another receiver (e.g. a hot-water
                    # tank with a draw-off profile) keep the realised transfer in the
                    # demand rather than dropping it to zero.
                    continue
                rdes = rtgt.get("desired_temperatures")
                rdes_v = (
                    float(np.mean(np.atleast_1d(rdes)))
                    if rdes is not None
                    else float(rtgt.get("start_temperature", 20.0))
                )
                non_coupled_receivers.append(
                    {
                        "q_var": rq,
                        "loss_coefficient": float(rtgt.get("loss_coefficient") or 0.0),
                        "desired": rdes_v,
                        "internal_gains": self._zone_internal_gains(
                            rtgt, tr["to"], p_load, required_len
                        ),
                    }
                )
            if coupled is not None and dp_hp_info.get("sense") == "cool":
                # thermal_dp does not support a coupled store in cooling mode yet -
                # solving it would raise NotImplementedError deep inside the
                # refinement, where the generic failure handler swallows the reason
                # into an opaque warning. Skip registration with a clear message
                # instead; the tank keeps its static cooling COP (docs promise this).
                self.logger.info(
                    "Shared tank '%s': cool-sense with a coupled store ('%s') is not "
                    "yet DP-refined; keeping its static cooling COP.",
                    tank_id,
                    coupled["to"],
                )
            else:
                self._dp_tank_entries.append(
                    {
                        "coupled": coupled,
                        "non_coupled_receivers": non_coupled_receivers,
                        "tank_id": tank_id,
                        "predicted_temp": predicted_temp,
                        "conversion": float(conversion),
                        "heating_demand": np.asarray(thermal_balance, dtype=float),
                        "xfer_net": xfer_net,  # cvxpy expr or zeros, length required_len-1
                        "loss_coefficient": loss_coefficient,
                        "thermal_losses": (
                            None
                            if loss_coefficient is not None
                            else np.asarray(thermal_losses, dtype=float)
                        ),
                        "outdoor": np.asarray(outdoor_temp_arr, dtype=float),
                        "start_temperature": float(start_temperature),
                        "min_temp": min(
                            (v for v in dp_min_temperatures if v is not None), default=20.0
                        ),
                        "max_temp": max(
                            (v for v in dp_max_temperatures if v is not None), default=65.0
                        ),
                        "hp": dp_hp_info,
                        "backup": backup,
                        # The LP's comfort term prices predicted_temp[1..n-1]; the
                        # DP's step t ends at index t+1.
                        "comfort_target": np.array(
                            [
                                np.nan if v is None else float(v)
                                for v in desired_temps_list[1:required_len]
                            ],
                            dtype=float,
                        ),
                        "comfort_penalty": (
                            float(tank.get("penalty_factor", 10)) if desired_temps_list else 0.0
                        ),
                        # The heat pump's max_supply_temperature: the DP must not
                        # plan it to heat the tank past what the LP allows.
                        "hp_max_temp": dict(zip(load_ids, source_caps)).get(dp_hp_info["load_idx"]),
                    }
                )

        return predicted_temp, heating_demand, penalty_term

    @staticmethod
    def _dp_marginal_price(tariff, p_grid_neg, export_price):
        """Marginal cost of heat-pump electricity per step for the DP.

        Where the system imports, the heat pump's marginal cost is the import
        ``tariff``. Where PV is in surplus, running the heat pump instead forgoes the
        export revenue, so its true marginal cost is the (lower) ``export_price``.
        Feeding this to the DP makes it super-heat into free solar rather than just
        the cheapest tariff hour.

        ``p_grid_neg`` is the export power, non-positive by convention
        (``cp.Variable(nonpos=True)``): a surplus shows up as ``p_grid_neg < 0``. The
        ``< -1.0`` threshold (W) ignores numerically negligible export.
        """
        tariff = np.asarray(tariff, dtype=float)
        p_exp = np.asarray(p_grid_neg, dtype=float)
        export_price = np.asarray(export_price, dtype=float)
        return np.where(p_exp < -1.0, export_price, tariff)

    def _refine_cop_with_dp(self, selected_solver, solver_opts):
        """Post-solve COP refinement via the thermal DP.

        For each registered heat-pump tank, test whether the COP the solve used
        matches COP(achieved tank temperature). If it does, the static solve is
        already self-consistent and nothing happens (the DP never runs - the
        automatic skip when it is not needed). If it does not, the temperature
        decision was made on a wrong COP: run the exact DP on the tank's realised
        demand to find the globally-optimal temperature trajectory, correct the COP
        parameter to the value consistent with that optimum, cap the tank to the DP
        optimum (so the re-solve cannot exploit the now-fixed favourable COP by
        super-heating past it), and re-solve once. The DP is exact in a single pass.
        """
        entries = getattr(self, "_dp_tank_entries", [])
        mode = self._cop_solver
        if not entries or mode == "static" or self.prob is None or self.prob.value is None:
            return
        feasible_incumbent = self.prob.status == "user_limit" and self._has_feasible_incumbent(
            self.prob
        )
        if self._needs_relaxed_retry(self.prob.status, self.prob.value, feasible_incumbent):
            return  # a failed solve, or a time-out without a solution, has nothing to refine
        from emhass.thermal_dp import ThermalDPParams, solve_thermal_dp

        # The refinement re-values Parameters of the cached problem (the heat
        # pump's COP, a capped source's ON level). Keep the static values, so a
        # rejected re-solve leaves the problem exactly as the static solve had it.
        saved_params = [
            (p, None if p.value is None else np.copy(p.value)) for p in self.prob.parameters()
        ]

        def _restore_static_solve(saved_values):
            for v, val in saved_values:
                v.value = val
            for p, val in saved_params:
                p.value = val

        tol = float(self.optim_conf.get("cop_solver_tolerance", 0.5))
        dt = self.time_step
        n = self.num_timesteps
        # Marginal cost of heat-pump electricity per step: the import tariff where the
        # system buys from the grid, and the (much lower) foregone export price where PV
        # is in surplus. Feeding this to the DP instead of the raw tariff makes it
        # super-heat into free solar, not just the cheapest tariff hour. Taken from the
        # first solve's grid position; the re-solve then places the load against PV.
        tariff = np.asarray(self.param_load_cost.value, dtype=float)[:n]
        try:
            price = self._dp_marginal_price(
                tariff,
                np.asarray(self.vars["p_grid_neg"].value, dtype=float)[:n],
                np.asarray(self.param_prod_price.value, dtype=float)[:n],
            )
        except Exception:
            price = tariff
        self.logger.info(
            "DP COP solver (mode=%s): eligible heating-curve heat-pump tanks %s",
            mode,
            [e.get("tank_id") for e in entries],
        )
        extra_constraints = []
        refined = False
        for e in entries:
            # Isolate each tank: a bad config or solve on one tank must not abort the
            # refinement of the others (it degrades to that tank's static COP).
            try:
                temp = e["predicted_temp"].value
                if temp is None:
                    continue
                hp = e["hp"]
                sense = hp.get("sense", "heat")
                sense_sign = -1.0 if sense == "cool" else 1.0
                cop_now = np.asarray(hp["cop_param"].value, dtype=float)
                cop_consistent = utils.cop_from_tank_temperature(
                    temp[:n],
                    hp["carnot"],
                    e["outdoor"][:n],
                    approach=hp["approach"],
                    mode=sense,
                    source_temperature=hp["source_temperature"],
                )
                max_err = float(np.max(np.abs(cop_now - cop_consistent)))
                if mode == "auto" and max_err <= tol:
                    self.logger.info(
                        "DP COP solver: tank '%s' COP already consistent (err %.2f <= %.2f) - skipped",
                        e["tank_id"],
                        max_err,
                        tol,
                    )
                    continue  # static solve already self-consistent: DP not needed here
                # External demand (kW) the buffer must supply: draw-off + net outflow.
                # Standing loss is left to the DP so it captures the loss-vs-temperature
                # trade-off that drives the super-heating decision.
                xfer = e["xfer_net"]
                xfer_val = np.asarray(getattr(xfer, "value", xfer), dtype=float)
                ext = e["heating_demand"][:n].astype(float).copy()
                ext[: len(xfer_val)] -= xfer_val  # xfer_net = inflow - outflow
                # A tank without loss_coefficient loses a flat thermal_losses per
                # step (kWh), which the LP subtracts like a demand; the DP only
                # models the temperature-dependent loss, so add the flat one here.
                if e.get("thermal_losses") is not None:
                    flat = np.asarray(e["thermal_losses"], dtype=float)[:n]
                    ext[: len(flat)] += flat
                coupled = e.get("coupled")
                if coupled is not None and coupled.get("q_var") is not None:
                    # ext currently = draw-off + outflow-to-coupled + other outflow. The
                    # flow to the coupled store is the DP's coupling decision (re-optimised),
                    # not a fixed demand, so subtract it back out of the demand.
                    pool_xfer = np.asarray(coupled["q_var"].value, dtype=float) * dt
                    m = min(len(xfer_val), len(pool_xfer))
                    ext[:m] -= pool_xfer[:m]
                # Non-coupled receivers (e.g. the house): the realised transfer folded into
                # `ext` was inflated by the first solve banking this tank hot. Swap it for
                # the receiver's own comfort need (loss to hold its target), which does NOT
                # depend on this tank's temperature - so the DP is not poisoned by the very
                # over-banking it exists to correct.
                outdoor_full = np.asarray(e["outdoor"], dtype=float)[:n]
                for rcv in e.get("non_coupled_receivers", []):
                    if rcv.get("q_var") is None:
                        continue
                    realised = np.asarray(rcv["q_var"].value, dtype=float) * dt
                    mb = min(len(ext), len(realised))
                    ext[:mb] -= realised[:mb]  # back out the banking-inflated realised flow
                    need = np.maximum(
                        rcv["loss_coefficient"] * (rcv["desired"] - outdoor_full) * dt
                        - rcv["internal_gains"][: len(outdoor_full)],
                        0.0,
                    )
                    mn = min(len(ext), len(need))
                    ext[:mn] += need[:mn]  # add the receiver's true comfort demand
                # ext is the LP heating_demand (signed): a positive heat draw for a heat
                # tank, a negative signed gain for a cool tank. sense_sign maps either to
                # the DP's load convention; negative values (net solar/window gain beyond
                # losses) pass through as free heat - the LP's own dynamics credit them,
                # so clamping them to zero would make the DP over-provision exactly the
                # sunny steps. The DP sheds any surplus its grid cannot absorb at zero
                # cost, so gains never force a purchase or an infeasibility.
                demand_kw = sense_sign * ext / dt
                outdoor_arr = np.asarray(e["outdoor"], dtype=float)[:n]
                backup = e["backup"]
                backup_price = 1e6
                if backup is not None and getattr(self, "param_cost_per_load", None):
                    idx = backup["load_idx"]
                    if (
                        idx < len(self.param_cost_per_load)
                        and self.param_cost_per_load[idx].value is not None
                    ):
                        backup_price = float(np.mean(self.param_cost_per_load[idx].value))
                coupled_kwargs = {}
                if coupled is not None:
                    coupled_kwargs = {
                        "coupled_heat_capacity": coupled["heat_capacity"],
                        "coupled_loss_coeff": coupled["loss_coefficient"],
                        "coupled_min_temp": coupled["min_temp"],
                        "coupled_max_temp": coupled["max_temp"],
                        "coupling_coeff": coupled["coupling_coeff"],
                        "coupling_max_power": coupled["coupling_max_power"] / 1000.0,
                    }
                params = ThermalDPParams(
                    heat_capacity=1.0 / e["conversion"],
                    loss_coeff=(e["loss_coefficient"] or 0.0),
                    min_temp=e["min_temp"],
                    max_temp=e["max_temp"],
                    carnot_efficiency=hp["carnot"],
                    hx_approach=hp["approach"],
                    hp_max_power=hp["nominal_power"] / 1000.0,
                    max_thermal_power=(
                        float(hp["max_thermal_power"]) / 1000.0
                        if hp.get("max_thermal_power")
                        else None
                    ),
                    backup_efficiency=(backup["efficiency"] if backup else 0.95),
                    backup_max_power=(backup["nominal_power"] / 1000.0 if backup else 0.0),
                    backup_price=backup_price,
                    demand_kw=demand_kw,
                    comfort_target=e.get("comfort_target"),
                    comfort_penalty=e.get("comfort_penalty", 0.0),
                    hp_max_temp=e.get("hp_max_temp"),
                    mode=sense,
                    # Per-step: EMHASS tanks lose to outdoor, and the LP prices that
                    # loss per step - a horizon mean would misprice diurnal swings.
                    ambient_temperature=outdoor_arr,
                    source_temperature=hp["source_temperature"],
                    **coupled_kwargs,
                )
                res = solve_thermal_dp(
                    price,
                    outdoor_arr,
                    params,
                    time_step=dt,
                    tank_start=e["start_temperature"],
                    coupled_start=(coupled["start_temperature"] if coupled else 26.5),
                )
                if res.meta.get("infeasible"):
                    # The DP found no feasible trajectory, so it cannot refine this
                    # tank's COP. Falling back to the RAW static COP is optimistic: that
                    # COP is computed at the heating-curve supply, so it does not
                    # penalise driving the tank ABOVE that supply (where the real COP is
                    # far lower) - which lets the solver bank heat into the un-priced
                    # high-temperature region. Keep the static COP but conservatively cap
                    # the tank at the temperature that COP is valid for - each step's
                    # curve supply minus the heat-exchanger approach - so it cannot be
                    # driven into the optimistic region the DP would otherwise have
                    # priced down.
                    if sense == "cool":
                        # Cool-mode DP infeasible (rare): keep the static cooling COP rather
                        # than applying a heating-shaped temperature cap.
                        self.logger.warning(
                            "DP COP solver: cool tank '%s' DP infeasible - keeping its static COP",
                            e["tank_id"],
                        )
                        continue
                    src_cfg = self._get_load_source_config(hp["load_idx"])
                    curve = src_cfg.get("heating_curve") or {}
                    valid_temp = (
                        np.asarray(utils.apply_heating_curve(curve, outdoor_arr), dtype=float)
                        - float(hp["approach"])
                    )[:n]
                    extra_constraints.append(e["predicted_temp"][1:] <= valid_temp[:-1] + 1.0)
                    self.logger.warning(
                        "DP COP solver: tank '%s' demand exceeds deliverable heat - cannot "
                        "refine; capping it at up to %.0f C (the static-COP-valid "
                        "temperature) instead of trusting the optimistic static COP",
                        e["tank_id"],
                        float(valid_temp.max()),
                    )
                    continue
                traj = np.asarray(res.tank_trajectory, dtype=float)  # length n + 1
                # Set the MILP COP at each step's TARGET (end) temperature, matching how
                # the DP priced the charge (the HP runs at the supply needed to reach
                # T[t+1]), so the re-solve is consistent with the trajectory the DP found.
                end_temp = traj[1 : n + 1]
                hp["cop_param"].value = utils.cop_from_tank_temperature(
                    end_temp,
                    hp["carnot"],
                    outdoor_arr,
                    approach=hp["approach"],
                    mode=sense,
                    source_temperature=hp["source_temperature"],
                )
                # The semi-continuous ON level follows the COP: re-derive
                # min(nominal, cap/COP) with the refined values, else the
                # re-solve's strict p == ON_level * bin equality would pin the
                # ON state to a power the (new) thermal cap no longer allows.
                cap_w = hp.get("max_thermal_power")
                on_level = getattr(self, "_semi_cont_on_level", {}).get(hp["load_idx"])
                if cap_w:
                    new_cop = np.asarray(hp["cop_param"].value, dtype=float)[:n]
                    if on_level is not None:
                        base = np.broadcast_to(
                            np.asarray(
                                self.optim_conf["nominal_power_of_deferrable_loads"][
                                    hp["load_idx"]
                                ],
                                dtype=float,
                            ),
                            on_level.shape,
                        )
                        on_level.value = np.minimum(
                            base, float(cap_w) / np.maximum(new_cop[: on_level.size], 1e-9)
                        )
                    self._warn_capped_level_below_min_power(
                        f"Shared tank '{e['tank_id']}'",
                        hp["load_idx"],
                        new_cop,
                        cap_w,
                        n,
                        after_dp=True,
                    )
                # Bound the re-solve to the range the DP priced: at most 1 C above its
                # peak (below its trough when cooling). A per-step bound at the DP's
                # trajectory would keep the COP exact, but the DP models a receiver
                # fed through a gradient-limited transfer (e.g. a house) only as a
                # fixed demand, so a per-step bound starves it. The trade-off: a step
                # the re-solve takes hotter than the DP priced it keeps a COP that is
                # optimistic there.
                if sense == "cool":
                    dp_level = float(traj[:n].min())  # coldest temperature the DP priced
                    extra_constraints.append(e["predicted_temp"][1:] >= dp_level - 1.0)
                else:
                    dp_level = float(traj[:n].max())  # hottest temperature the DP priced
                    extra_constraints.append(e["predicted_temp"][1:] <= dp_level + 1.0)
                refined = True
                self.logger.info(
                    "DP COP refinement on tank '%s': COP inconsistency %.2f > %.2f - "
                    "re-optimised to %.0f C, gas %.1f kWh",
                    e["tank_id"],
                    max_err,
                    tol,
                    dp_level,
                    float(np.sum(res.backup_input_per_step) * dt),
                )
            except Exception as exc:
                self.logger.warning(
                    "DP COP refinement failed for tank '%s' (%s); skipping it, keeping its static COP",
                    e.get("tank_id"),
                    exc,
                )
                continue
        # Re-solve if any tank was refined OR a conservative cap was added for a tank
        # the DP could not refine (the cap must be applied to take effect).
        if not refined and not extra_constraints:
            return
        prob2 = cp.Problem(self.prob.objective, self.prob.constraints + extra_constraints)
        # prob2 shares the static solve's CVXPY variables, so prob2.solve() OVERWRITES
        # their .value - and CVXPY nulls every variable to None on an infeasible/failed
        # solve. self.prob.value stays cached-good (so the downstream status guard would
        # NOT catch it), yet the published plan is read from the variables' .value, which
        # would then be None: a silently corrupted/empty plan. Snapshot the good static
        # values and restore them whenever the re-solve is rejected.
        saved_values = [(v, v.value) for v in self.prob.variables()]
        bound_misses = getattr(self, "_passive_bound_misses", [])
        static_miss = sum(float(m.value) for m in bound_misses)
        try:
            # Half the time budget: the main solve may already have spent the full
            # limit. prob2 is a new cp.Problem, so the solver starts cold; the
            # warm_start flag only helps solvers that seed from variable values.
            prob2.solve(
                solver=selected_solver, warm_start=True, **self._dp_resolve_opts(solver_opts)
            )
            # Accept with EXACTLY the main path's policy (shared predicate): any
            # result the main path would discard for the relaxed fallback
            # (infeasible, unbounded, no value, or time-limited without a feasible
            # solution) restores the static solve instead.
            if self._accept_dp_resolve(
                prob2.status,
                prob2.value,
                prob2.status == "user_limit" and self._has_feasible_incumbent(prob2),
            ):
                # The temperature cap from the DP can starve a room fed by a passive
                # flow. Hard bounds would make that re-solve infeasible; the priced
                # ones let it through, so reject it here.
                if sum(float(m.value) for m in bound_misses) > static_miss + 0.1:
                    _restore_static_solve(saved_values)
                    self.logger.warning(
                        "DP COP refinement would push a passively fed storage further past "
                        "its temperature bounds; keeping static solve"
                    )
                    return
                return prob2  # hand it to the caller; never replace the cached self.prob (#1048)
            else:
                _restore_static_solve(saved_values)
                self.logger.warning(
                    "DP COP refinement re-solve status %s; keeping static solve", prob2.status
                )
        except Exception as exc:
            _restore_static_solve(saved_values)
            self.logger.warning("DP COP refinement re-solve failed (%s); keeping static solve", exc)

    def _resolve_deferrable_overheads(self, num_deferrable_loads, min_powers):
        """The on-state overhead (W) each deferrable load's energy target leaves out (#1254).

        ``overhead_power_of_deferrable_loads`` is the power a load draws whenever it is
        ON that does not count toward its energy target (an EV charger's electronics).
        It applies only to a plain continuous electric load whose minimum power of this
        call is above the overhead: that load already has an ON binary, and every ON
        step still delivers at least ``min_power - overhead``. It only changes the plan
        while the load has an energy target (hours or timesteps). Any other load gets
        0, with a warning the first time a reason applies to it. Read
        once per call from the configuration as given, so the relaxed retry, which
        switches semi-continuous and single-constant loads off, cannot revive an
        overhead that was ignored.
        """
        overheads = [0.0] * num_deferrable_loads
        raw = self.optim_conf.get("overhead_power_of_deferrable_loads")
        if raw is None:
            return overheads
        not_a_list = not isinstance(raw, list)
        if not_a_list:
            raw = [raw]
        nominals = self.optim_conf["nominal_power_of_deferrable_loads"]
        semi_cont = self.optim_conf.get("treat_deferrable_load_as_semi_cont") or []
        single_const = self.optim_conf.get("set_deferrable_load_single_constant") or []
        electric = self.optim_conf.get("is_electric_load") or []
        configs = self.optim_conf.get("def_load_config") or []
        shared_tank_membership = self._load_shared_tank_membership()

        def as_number(value):
            # A JSON true/false is not a power, even though float(True) is 1.0
            if isinstance(value, bool):
                return float("nan")
            try:
                return float(value)
            except (TypeError, ValueError, OverflowError):
                return float("nan")

        for k in range(min(num_deferrable_loads, len(raw))):
            entry = raw[k]
            overhead = as_number(entry)
            if entry is None or overhead == 0.0:
                continue
            load_config = configs[k] if k < len(configs) and configs[k] else {}
            nominal = nominals[k] if k < len(nominals) else None
            min_power = as_number(min_powers[k] or 0.0) if k < len(min_powers) else 0.0
            # (code, text): warned once per load and code, so a minimum power that
            # changes from call to call does not log again every time
            if not_a_list:
                reason = ("list", "it must be a list with one entry per load")
            elif not (isfinite(overhead) and overhead > 0):
                reason = ("value", f"{entry!r} is not a power above 0 W")
            elif isinstance(nominal, list):
                reason = ("sequence", "it is a sequence load")
            elif (
                "thermal_config" in load_config
                or "thermal_battery" in load_config
                or k in shared_tank_membership
            ):
                reason = ("thermal", "it is a thermal load")
            elif k < len(semi_cont) and semi_cont[k]:
                reason = ("semi_cont", "it is semi-continuous")
            elif k < len(single_const) and single_const[k]:
                reason = ("single_constant", "it is set as single constant")
            elif k < len(electric) and not electric[k]:
                reason = ("electric", "it is not an electric load")
            elif not overhead < as_number(nominal):
                reason = (
                    "nominal",
                    f"it is not below the nominal power ({as_number(nominal):g} W)",
                )
            elif not min_power > overhead:
                reason = (
                    "min_power",
                    f"the minimum power of this load ({min_power:g} W) is not above it, "
                    "see minimum_power_of_deferrable_loads",
                )
            else:
                overheads[k] = overhead
                continue
            if (k, reason[0]) not in self._overhead_warned:
                self._overhead_warned.add((k, reason[0]))
                self.logger.warning(
                    f"Deferrable load {k}: overhead_power_of_deferrable_loads is ignored "
                    f"because {reason[1]}."
                )
        return overheads

    def _has_remainder_step(self, k, shared_tank_membership=None):
        """Whether load ``k`` is a standard semi-continuous load with an energy target.

        Only such a load may carry the fractional remainder step (issue #1105): sequence,
        thermal and thermal-battery loads have no operating-hours energy constraint.
        Structural (config only), so the build and the per-solve parameter update, which
        runs before the first build, agree.
        """
        optim_conf = self.optim_conf
        semi_cont = optim_conf["treat_deferrable_load_as_semi_cont"]
        nominal = optim_conf["nominal_power_of_deferrable_loads"]
        configs = optim_conf.get("def_load_config") or []
        load_config = configs[k] if 0 <= k < len(configs) else {}
        if shared_tank_membership is None:
            shared_tank_membership = self._load_shared_tank_membership()
        return bool(
            k < len(semi_cont)
            and semi_cont[k]
            and not isinstance(nominal[k], list)
            and "thermal_config" not in load_config
            and "thermal_battery" not in load_config
            and k not in shared_tank_membership
            and k not in self.param_thermal
            and k < len(self.param_rem_active)
            and k < len(self.param_target_energy)
        )

    def _required_steps_for_hours(self, k, hours, shared_tank_membership=None):
        """Whole timesteps a load needs for ``hours``: the ceiling, except that a load
        with a remainder step takes a requirement within FRACTIONAL_STEP_RESOLUTION of a
        whole number of steps as that number. Shared by the build-time window check and
        the per-solve update so both see the same requirement."""
        steps = hours / self.time_step
        if self._has_remainder_step(k, shared_tank_membership):
            whole_steps = _snap_to_whole_steps(steps)
            if whole_steps is not None:
                return whole_steps
        return ceil(steps)

    def _add_semi_cont_remainder(self, constraints, k, on_level, bin1, bin2):
        """Semi-continuous power with at most one fractional remainder step (#1105).

        ``bin2`` is the ON state (startups, min on/off time, groups); ``bin1`` marks
        the steps at the full ON level. ``bin2 - bin1`` is the remainder step, whose
        power is the ``param_rem_level`` (``r * nominal`` for ``N = f + r`` steps of
        energy), so the energy equality delivers exactly ``f`` full steps plus one
        remainder step. ``param_rem_active`` is 0 unless the (remaining) energy is
        not a whole number of steps, which collapses to ``bin1 == bin2`` and the
        previous strict ON/OFF model: all other loads and cases are unchanged.

        The remainder step is the last operating step of the load: no full step
        follows it. A rolling-MPC caller counts completed *steps*
        (``def_current_operating_timesteps``), so a remainder executed early would be
        counted as a whole step and under-deliver energy. The price is a possibly
        dearer plan: a free remainder would take the dearest of the chosen steps.

        ``r * nominal`` is the INTERVAL AVERAGE; the model does not place the ON time
        inside the step. An executor that can only switch ON/OFF realises it as ``r``
        of the step at the full level. Full steps of an ordinary load need not be
        contiguous (only single-constant, minimum on-time and startup rules shape
        them); the remainder step merely follows all of them.
        """
        n = self.num_timesteps
        remainder = bin2 - bin1
        constraints.append(bin1 <= bin2)
        if self._shortened_hours is not None:
            # The remaining duration changes the size of the final partial step
            # depending on whether step 0 runs. The weighted energy equality
            # determines that level; all other ON steps still run at nominal W.
            constraints.append(cp.sum(remainder) <= 1)
            # Without an energy target nothing would fix that step's level, so a
            # load forced ON (def_current_power) could be planned at 0 W.
            constraints.append(remainder <= self.param_energy_active[k])
            constraints.append(self.vars["p_deferrable"][k] >= cp.multiply(on_level, bin1))
            constraints.append(self.vars["p_deferrable"][k] <= cp.multiply(on_level, bin2))
        else:
            constraints.append(cp.sum(remainder) <= self.param_rem_active[k])
            # Implied by the row above; stated per step so presolve reduces whole-step
            # requirements (rem_active == 0) to bin1 == bin2 instead of a sum row.
            constraints.append(remainder <= self.param_rem_active[k])
            constraints.append(
                self.vars["p_deferrable"][k]
                == cp.multiply(on_level, bin1) + self.param_rem_level[k] * remainder
            )
        # done[t] = 1 once the remainder step has happened by t; no full step after it.
        # (A scalar rem_pos ordering row was benchmarked at 48/96/288 steps: same
        # objective, 7% fewer variables, but 2-10x slower solves from the weaker big-M
        # relaxation, so the recurrence is kept.)
        done = cp.Variable(n, nonneg=True, name=f"semi_cont_rem_done_{k}")
        constraints.append(done[0] == remainder[0])
        constraints.append(done[1:] == done[:-1] + remainder[1:])
        constraints.append(bin1[1:] + done[:-1] <= 1)
        # A run that still owes minimum on-time (running_lb from min-on) is full steps.
        constraints.append(bin1 >= self.param_min_on_full_lb[k])

    def _add_deferrable_load_constraints(
        self,
        constraints,
        data_opt,
        def_total_hours,
        def_total_timestep,
        def_start_timestep,
        def_end_timestep,
        def_init_temp,
        min_power_of_deferrable_loads,
        p_load,
    ):
        """Master helper for all deferrable load constraints (Vectorized)."""
        p_deferrable = self.vars["p_deferrable"]
        p_def_bin1 = self.vars["p_def_bin1"]
        p_def_start = self.vars["p_def_start"]
        p_def_bin2 = self.vars["p_def_bin2"]
        p_def_stop = self.vars["p_def_stop"]

        predicted_temps = {}
        heating_demands = {}
        q_inputs = {}
        penalty_terms_total = 0
        n = self.num_timesteps
        # Per-step semi-continuous ON level per load (a cp.Parameter defaulting to
        # nominal). The shared-tank builder lowers it for thermal-capped sources,
        # and the DP COP refinement re-derives it when it re-values the COP.
        self._semi_cont_on_level: dict[int, cp.Parameter] = {}
        # Thermal cap recorded by the standalone thermal_battery builder, keyed by
        # load: (max_thermal_power in W, COP array). The ON-level Parameter does not
        # exist yet when that builder runs, so it is applied here and re-applied by
        # update_thermal_params when a cache hit re-values the COP.
        self._thermal_cap_by_load: dict[int, tuple[float, np.ndarray]] = {}
        # Semi-continuous loads that may carry one fractional remainder step (#1105).
        self._semi_cont_remainder: set[int] = set()

        # Compute shared-tank membership once. Used by the per-load loop to
        # skip loads that belong to a shared tank (handled after the loop)
        # and again by the is_thermal_battery check below.
        shared_tank_membership = self._load_shared_tank_membership()

        # Initialize max cost vector
        max_cost = self.optim_conf.get(
            "deferrable_load_max_cost", [0.0] * self.optim_conf["number_of_deferrable_loads"]
        )
        self.deferrable_with_max_cost = {}
        # Placement binaries of the sequence loads that still have to start, for the
        # startup penalty in the objective.
        self._sequence_starts: dict[int, cp.Variable] = {}

        for k in range(self.optim_conf["number_of_deferrable_loads"]):
            self.logger.debug(f"Processing deferrable load {k}")

            # Determine Load Type & Dynamic Big-M
            # Calculate a tight Big-M value for this specific load.
            # M must be >= max possible power to allow the binary variable to work.
            # Using a dynamic tight M significantly speeds up the solver (HiGHS/CBC).
            if isinstance(self.optim_conf["nominal_power_of_deferrable_loads"][k], list):
                # Sequence load: M = max peak of the sequence
                M = np.max(self.optim_conf["nominal_power_of_deferrable_loads"][k])
                is_sequence_load = True
            else:
                # Standard load: M = nominal power
                M = self.optim_conf["nominal_power_of_deferrable_loads"][k]
                is_sequence_load = False

            # Safety fallback if M is 0 (e.g., mock load)
            if M <= 0:
                M = 10.0

            # Check if this load has a max cost
            has_max_cost = max_cost[k] > 0

            # Load Specific Constraints

            # Sequence-based Deferrable Load
            if is_sequence_load:
                power_sequence = self.optim_conf["nominal_power_of_deferrable_loads"][k]

                # Truncate power sequence if current_operating_timesteps>0
                # (this also implies that the load is currently running,
                # so self.param_def_current_state[k].value should be True)
                elapsed_steps = int(self.param_current_operating_timesteps[k].value)
                if elapsed_steps > 0:
                    power_sequence = power_sequence[elapsed_steps:]
                sequence_length = len(power_sequence)

                # Binary variable y: which sequence to choose?
                # We essentially slice the sequence over the horizon
                # if the load is currently running, we can only start it now
                if self.param_def_current_state[k].value:
                    y_len = 1
                else:
                    y_len = n - sequence_length + 1

                # Handle case where Horizon < Sequence Length
                if y_len < 1:
                    self.logger.warning(
                        f"Deferrable load {k}: Sequence length ({sequence_length}) is longer than "
                        f"optimization horizon ({n}). The sequence will be truncated."
                    )
                    y_len = 1

                y = cp.Variable(y_len, boolean=True, name=f"y_seq_{k}")
                if sequence_length > 0 and not self.param_def_current_state[k].value:
                    self._sequence_starts[k] = y

                if has_max_cost and self.param_def_current_state[k].value == 0:
                    # Choose *at most* one start time if max cost exists and the
                    # load is not currently running
                    constraints.append(cp.sum(y) <= 1)

                    # Create binary variable that tracks whether load is actually scheduled
                    load_is_scheduled = cp.Variable(boolean=True, name=f"load_is_scheduled_{k}")

                    # Constraint: if any y[k] = 1, then load_is_scheduled must = 1
                    constraints.append(cp.sum(y) == load_is_scheduled)

                    # Store for later use in objective function
                    self.deferrable_with_max_cost[k] = (max_cost[k], load_is_scheduled)

                    self.logger.debug(f"Deferrable sequence load {k}: max cost constraint added")
                else:
                    # Constraint: Choose exactly one start time
                    constraints.append(cp.sum(y) == 1)

                # Detailed power shape constraint (Convolution-like): one row
                # per placement, shared with the def_availability check.
                mat_np = self._sequence_placements(k, n)  # Shape (y_len, n)

                constraints.append(p_deferrable[k] == cp.matmul(y, mat_np))

            # Thermal Deferrable Load
            elif (
                "def_load_config" in self.optim_conf.keys()
                and len(self.optim_conf["def_load_config"]) > k
                and "thermal_config" in self.optim_conf["def_load_config"][k]
            ):
                pred_temp, _, penalty_term = self._add_thermal_load_constraints(
                    constraints, k, data_opt, def_init_temp
                )
                predicted_temps[k] = pred_temp
                if penalty_term is not None:
                    penalty_terms_total += penalty_term

            # Thermal Battery Load - skip if this load is a member of a shared
            # thermal tank. Shared tanks are handled once per-tank after the
            # load loop.
            elif (
                "def_load_config" in self.optim_conf.keys()
                and len(self.optim_conf["def_load_config"]) > k
                and "thermal_battery" in self.optim_conf["def_load_config"][k]
                and k not in shared_tank_membership
            ):
                pred_temp, heat_demand, q_input_var, penalty_term = (
                    self._add_thermal_battery_constraints(constraints, k, data_opt, p_load)
                )
                predicted_temps[k] = pred_temp
                heating_demands[k] = heat_demand
                if q_input_var is not None:
                    q_inputs[k] = q_input_var
                if penalty_term is not None:
                    penalty_terms_total += penalty_term

            # Detect special load types that have their own energy/operation constraints
            is_thermal_load = (
                "def_load_config" in self.optim_conf.keys()
                and len(self.optim_conf["def_load_config"]) > k
                and "thermal_config" in self.optim_conf["def_load_config"][k]
            )
            is_thermal_battery = (
                "def_load_config" in self.optim_conf.keys()
                and len(self.optim_conf["def_load_config"]) > k
                and "thermal_battery" in self.optim_conf["def_load_config"][k]
            ) or (k in shared_tank_membership)

            # Standard Deferrable Load - Energy Constraint
            # Now using parameterized Big-M formulation to allow changing operating hours
            # without rebuilding the problem. The constraint is always added but relaxed
            # via Big-M when param_energy_active = 0.
            #
            # When active=1: sum(p) * dt >= target_energy AND sum(p) * dt <= target_energy
            #                (equivalent to equality constraint)
            # When active=0: sum(p) * dt >= target_energy - M AND sum(p) * dt <= target_energy + M
            #                (effectively unconstrained)
            #
            # Skip this constraint for special load types that have their own energy constraints:
            # - Sequence loads (defined by power profile)
            # - Thermal loads (controlled by temperature targets)
            # - Thermal battery loads (controlled by heat demand)

            # Now add the energy constraint (with optional relaxation if max cost exists)
            if (
                k < len(self.param_target_energy)
                and not is_sequence_load
                and not is_thermal_load
                and not is_thermal_battery
            ):
                if has_max_cost:
                    # Create binary variable that tracks whether load is actually scheduled
                    load_is_scheduled = cp.Variable(boolean=True, name=f"load_is_scheduled_{k}")

                    # Constraint: if any p_def_bin2[k] = 1, then load_is_scheduled must = 1
                    # This is enforced by: sum(p_def_bin2[k]) <= n * load_is_scheduled AND sum(p_def_bin2[k]) >= load_is_scheduled
                    constraints.append(cp.sum(p_def_bin2[k]) >= load_is_scheduled)
                    constraints.append(cp.sum(p_def_bin2[k]) <= n * load_is_scheduled)

                    # Store for later use in objective function
                    self.deferrable_with_max_cost[k] = (max_cost[k], load_is_scheduled)

                    self.logger.debug(f"Deferrable load {k}: max cost constraint added")

                # Big-M value: maximum possible energy consumption
                # = max_power * num_timesteps * time_step
                nominal_power = self.optim_conf["nominal_power_of_deferrable_loads"][k]
                if isinstance(nominal_power, list):
                    nominal_power = max(nominal_power)
                M_energy = nominal_power * n * self.time_step * 2  # 2x for safety margin

                # Energy constraint: sum(p) * dt == target_energy (when active)
                # Relaxed to: target_energy - M*(1-active) <= sum(p)*dt <= target_energy + M*(1-active)
                total_energy_expr = self._step_energy_sum(p_deferrable[k])
                # An on-state overhead (#1254) is metered but does not count toward
                # the target. It is only set for a load whose minimum power is above
                # it, so p_def_bin2 is that load's ON binary (p > 0 exactly when ON).
                overheads = self._deferrable_overhead
                if k < len(overheads) and overheads[k] > 0:
                    total_energy_expr = self._step_energy_sum(
                        p_deferrable[k] - overheads[k] * p_def_bin2[k]
                    )

                if has_max_cost:
                    # Make energy constraint conditional on load being on
                    # When load_is_scheduled = 0: energy constraint is relaxed (Big-M)
                    # When load_is_scheduled = 1: energy constraint is enforced
                    constraints.append(
                        total_energy_expr
                        >= self.param_target_energy[k] * load_is_scheduled
                        - M_energy * (1 - load_is_scheduled * self.param_energy_active[k])
                    )
                    constraints.append(
                        total_energy_expr
                        <= self.param_target_energy[k] * load_is_scheduled
                        + M_energy * (1 - load_is_scheduled * self.param_energy_active[k])
                    )
                else:
                    # No-max-cost energy constraint
                    constraints.append(
                        total_energy_expr
                        >= self.param_target_energy[k]
                        - M_energy * (1 - self.param_energy_active[k])
                    )
                    constraints.append(
                        total_energy_expr
                        <= self.param_target_energy[k]
                        + M_energy * (1 - self.param_energy_active[k])
                    )

            # Generic Constraints (Window)

            # Time Window Logic
            # Calculate Valid Window
            if is_sequence_load:
                # A sequence load is placed in one piece, so the window must fit the
                # whole sequence. Operating hours/timesteps play no role for sequence
                # loads (their energy constraint is skipped above), so they must not
                # drive this check either. Clamped to the horizon: a sequence longer
                # than the horizon is truncated to n steps (warned above), so n is
                # all the window ever needs to fit.
                min_steps = min(sequence_length, n)
            elif def_total_timestep and def_total_timestep[k] > 0:
                min_steps = ceil(def_total_timestep[k])
            else:
                min_steps = self._required_steps_for_hours(
                    k, def_total_hours[k], shared_tank_membership
                )
            def_start, def_end, warning = Optimization.validate_def_timewindow(
                def_start_timestep[k],
                def_end_timestep[k],
                min_steps,
                n,
                is_sequence=is_sequence_load,
            )
            if warning is not None:
                self.logger.warning(f"Deferrable load {k} : {warning}")

            # Apply Window Constraints using Parameterized Mask
            # This allows changing time windows without rebuilding the problem
            # The mask is set in perform_optimization() before solving
            # mask[t] = 0 forces p_deferrable[k][t] <= 0 (must be off)
            # mask[t] = 1 allows p_deferrable[k][t] <= nominal_power (can operate)
            if k < len(self.param_window_masks):
                nominal_power = self.optim_conf["nominal_power_of_deferrable_loads"][k]
                if isinstance(nominal_power, list):
                    # For time-series nominal power, use the max value for the constraint
                    nominal_power = max(nominal_power)
                constraints.append(p_deferrable[k] <= nominal_power * self.param_window_masks[k])

            # Optimization: Skip Binary Logic if Possible
            # If a load is:
            # 1. Not Sequence (handled above)
            # 2. Not Semi-Continuous (variable power allowed)
            # 3. No Min Power (min=0)
            # 4. No Startup Penalty
            # 5. Not Single Constant Start
            # Then it is a pure Continuous Variable. We can skip creating/linking binary variables.
            # This dramatically speeds up solving for thermal loads which are often continuous.

            is_semi_cont = self.optim_conf["treat_deferrable_load_as_semi_cont"][k]
            is_single_const = self.optim_conf["set_deferrable_load_single_constant"][k]
            has_min_power = min_power_of_deferrable_loads[k] > 0
            has_startup_penalty = (
                "set_deferrable_startup_penalty" in self.optim_conf
                and self.optim_conf["set_deferrable_startup_penalty"][k] > 0
            )

            # Check if we MUST use binary logic
            use_binary_logic = (
                is_sequence_load
                or is_semi_cont
                or is_single_const
                or has_min_power
                or has_startup_penalty
            )
            # A standard semi-continuous load with an energy target may need one
            # fractional remainder step (issue #1105). Sequence and thermal loads have
            # no operating-hours energy constraint, so they keep strict ON/OFF.
            has_remainder = self._has_remainder_step(k, shared_tank_membership)
            if has_remainder:
                self._semi_cont_remainder.add(k)

            if use_binary_logic:
                # Standard Binary/Mixed-Integer Constraints

                # Load deactivation: when param_load_active[k] = 0, force all binary
                # variables to 0. The solver's presolve eliminates these variables
                # instantly, avoiding expensive branching on inactive loads.
                if k < len(self.param_load_active):
                    constraints.append(p_def_bin2[k] <= self.param_load_active[k])
                    constraints.append(p_def_start[k] <= self.param_load_active[k])

                # Minimum Power (if active)
                if has_min_power:
                    # The remainder step runs at the ON level for part of the step; its
                    # step average may be below the minimum power, so only full steps count.
                    min_power_bin = p_def_bin1[k] if has_remainder else p_def_bin2[k]
                    constraints.append(
                        p_deferrable[k] >= min_power_of_deferrable_loads[k] * min_power_bin
                    )

                # Status consistency: P_def <= M * Bin2
                # Use the Dynamic M calculated above (Critical for performance)
                constraints.append(p_deferrable[k] <= M * p_def_bin2[k])

                # Startup Detection: Start[t] >= Bin[t] - Bin[t-1]
                # Uses parameterized current state to allow warm-starting
                constraints.append(
                    p_def_start[k][0] >= p_def_bin2[k][0] - self.param_def_current_state[k]
                )
                constraints.append(p_def_start[k][1:] >= p_def_bin2[k][1:] - p_def_bin2[k][:-1])
                # A start also needs the load on: without this upper bound a
                # negative price turns the startup penalty into a reward for starts
                # in steps where the load stays off. Only a priced start needs it:
                # without a penalty it leaves the optimum unchanged, and on problems
                # with many semi-continuous loads it can slow the solver down a lot.
                if has_startup_penalty:
                    constraints.append(p_def_start[k] <= p_def_bin2[k])

                # Startup Limit: Start[t] + Bin[t-1] <= 1
                constraints.append(p_def_start[k][0] + self.param_def_current_state[k] <= 1)
                constraints.append(p_def_start[k][1:] + p_def_bin2[k][:-1] <= 1)

                # Max Startups Limit
                if "set_deferrable_max_startups" in self.optim_conf and k < len(
                    self.optim_conf["set_deferrable_max_startups"]
                ):
                    max_starts = self.optim_conf["set_deferrable_max_startups"][k]
                    # 0 or None means disabled/unlimited. Only apply if > 0.
                    if max_starts and max_starts > 0:
                        # The sum of all start events across the horizon cannot exceed the limit
                        constraints.append(cp.sum(p_def_start[k]) <= max_starts)

                # Minimum ON-time (min-up-time) constraint (issue #952).
                # Primary target: treat_deferrable_load_as_semi_cont loads (heat pump /
                # AC / pump) where bin2=1 forces full nominal power, making min-on
                # fully meaningful. Also works for has_min_power loads (bin2=1 implies
                # power >= min_power). For plain/default loads bin2=1 means power is in
                # [0, nominal]; min-on holds the binary ON but power may be fractional.
                # Does NOT apply to sequence loads (shaped by convolution, not bin2).
                # N == 0 -> no constraint added -> exact byte-identical no-op (default).
                # def_minimum_on_time lives in optim_conf (build-time int), so changing
                # it auto-invalidates the solver cache and triggers a full rebuild.
                # Excluded for single-constant loads: those already run as one
                # continuous block (their own currently-running pin), so a separate
                # min-on-time is redundant and could over-constrain their
                # sum(p_def_bin2) == required_timesteps equality.
                if (
                    not is_sequence_load
                    and not is_single_const
                    and "def_minimum_on_time" in self.optim_conf
                    and k < len(self.optim_conf["def_minimum_on_time"])
                ):
                    min_on_n = self._coerce_nonneg_timesteps(
                        self.optim_conf["def_minimum_on_time"][k], k, "def_minimum_on_time"
                    )
                    if min_on_n > 0:
                        # For every timestep t where p_def_start[k][t] fires (1 = rising
                        # edge), keep bin2 ON for the next min_on_n steps. Clamped to
                        # the horizon end so the constraint is never trivially infeasible.
                        # Self-protecting vs window: if a start can't fit N on-steps
                        # within its operating window, the solver simply won't start the
                        # load -> stays Optimal. (Tested by FEASIBILITY test.)
                        # With a remainder step the run must be made of FULL steps
                        # (bin1): a fractional step is not a whole step of on-time.
                        min_on_bin = p_def_bin1[k] if has_remainder else p_def_bin2[k]
                        for t in range(n):
                            window_end = min(t + min_on_n, n)
                            constraints.append(
                                cp.sum(min_on_bin[t:window_end])
                                >= (window_end - t) * p_def_start[k][t]
                            )

                # Minimum OFF-time (min-down-time) constraint (#952 follow-on).
                # Symmetric to the min-on constraint above but for the falling edge.
                # Primary target: treat_deferrable_load_as_semi_cont loads (heat pump /
                # AC / compressor) where rapid restart after stopping causes wear.
                # N == 0 -> no constraint added, no new variables -> exact no-op (default).
                # def_minimum_off_time lives in optim_conf (build-time int), so changing
                # it auto-invalidates the solver cache and triggers a full rebuild.
                # Excluded for single-constant and sequence loads (same gating as min-on).
                if (
                    not is_sequence_load
                    and not is_single_const
                    and "def_minimum_off_time" in self.optim_conf
                    and k < len(self.optim_conf["def_minimum_off_time"])
                ):
                    min_off_n = self._coerce_nonneg_timesteps(
                        self.optim_conf["def_minimum_off_time"][k], k, "def_minimum_off_time"
                    )
                    if min_off_n > 0:
                        # Declare p_def_stop[k]: falling-edge binary.
                        # stop[t] = 1 iff the load was ON at t-1 and OFF at t.
                        # Three constraints pin it tightly to the falling edge (no free DOF):
                        #   (a) stop[t] >= bin2[t-1] - bin2[t]   (lower: fires on falling edge)
                        #   (b) stop[t] <= bin2[t-1]              (upper: only fires if was ON)
                        #   (c) stop[t] <= 1 - bin2[t]            (upper: only fires if now OFF)
                        # The two upper bounds are required: without them a price-tie could
                        # force a spurious stop event, creating phantom min-off windows.
                        # At t=0 we use param_def_current_state[k] as bin2[-1].
                        stop_var = cp.Variable(n, boolean=True, name=f"p_def_stop_{k}")
                        p_def_stop[k] = stop_var

                        # t=0: edge from before-horizon state
                        constraints.append(
                            stop_var[0] >= self.param_def_current_state[k] - p_def_bin2[k][0]
                        )
                        constraints.append(stop_var[0] <= self.param_def_current_state[k])
                        constraints.append(stop_var[0] <= 1 - p_def_bin2[k][0])

                        # t=1..n-1: edge from within-horizon state
                        constraints.append(stop_var[1:] >= p_def_bin2[k][:-1] - p_def_bin2[k][1:])
                        constraints.append(stop_var[1:] <= p_def_bin2[k][:-1])
                        constraints.append(stop_var[1:] <= 1 - p_def_bin2[k][1:])

                        # Forward min-off: when load stops at t, it must stay OFF for
                        # the next min_off_n steps. Clamped to horizon end so starts
                        # near the end are self-protecting.
                        for t in range(n):
                            window_end = min(t + min_off_n, n)
                            constraints.append(
                                cp.sum(1 - p_def_bin2[k][t:window_end])
                                >= (window_end - t) * stop_var[t]
                            )

                        # Force-OFF mask: bin2[k] <= param_running_ub[k].
                        # param_running_ub[k] defaults to all-1.0 (no-op); the
                        # remainder block sets forced-off entries to 0.0.
                        # Added ONLY for active min-off loads to avoid bin2<=1 spam.
                        # (This is deliberately gated on min_off_n>0, unlike the
                        # min-on bin2>=param_running_lb mask which is added for all
                        # loads because param_running_lb pre-exists for the
                        # single-const pin; there is no such pre-existing ub.)
                        if k < len(self.param_running_ub):
                            constraints.append(p_def_bin2[k] <= self.param_running_ub[k])

                if not is_sequence_load:
                    # Force-on mask: p_def_bin2[k] >= param_running_lb[k] for all
                    # binary-logic non-sequence loads. The mask is written in the
                    # param-update block by two independent mechanisms:
                    #   - single-constant pin (currently-running single-const load)
                    #   - min-on-time remainder (issue #952; any load with N>0 and elapsed)
                    # Both write to param_running_lb; the update block takes elementwise
                    # MAX so neither overwrites the other. Default mask is all-zeros
                    # (no-op for loads where neither mechanism applies).
                    if k < len(self.param_running_lb):
                        constraints.append(p_def_bin2[k] >= self.param_running_lb[k])

                    # Single Constant Start
                    if is_single_const:
                        # Startup count: normally exactly 1 per active load.
                        # Subtract param_already_running_sc so a currently-running load
                        # requires 0 new starts (it never turned off within the horizon).
                        if k < len(self.param_load_active):
                            already_running = (
                                self.param_already_running_sc[k]
                                if k < len(self.param_already_running_sc)
                                else 0
                            )
                            constraints.append(
                                cp.sum(p_def_start[k])
                                == self.param_load_active[k] - already_running
                            )
                        else:
                            constraints.append(cp.sum(p_def_start[k]) == 1)

                        # Required timesteps constraint using Big-M parameterization
                        # When active=1: sum(bin2) == required_timesteps (tight)
                        # When active=0: sum(bin2) can be anything (relaxed)
                        if k < len(self.param_required_timesteps):
                            M_timesteps = n * 2  # Max possible timesteps * safety
                            sum_bin2 = cp.sum(p_def_bin2[k])
                            constraints.append(
                                sum_bin2
                                >= self.param_required_timesteps[k]
                                - M_timesteps * (1 - self.param_timesteps_active[k])
                            )
                            constraints.append(
                                sum_bin2
                                <= self.param_required_timesteps[k]
                                + M_timesteps * (1 - self.param_timesteps_active[k])
                            )

                    # Semi-continuous. EMHASS's convention is the strict equality
                    # p == ON_level * bin (ON means running at exactly the ON level,
                    # not modulating). The ON level is a per-step Parameter that
                    # defaults to nominal; for a thermal load with max_thermal_power
                    # the shared-tank builder (which runs after this loop and knows
                    # the per-step COP) lowers it to min(nominal, cap/COP) - a real
                    # unit at its thermal ceiling runs flat-out against whichever
                    # limit binds. With a plain nominal equality, a binding cap
                    # (cap/COP < nominal) would make OFF the only feasible state
                    # and silently abandon the source.
                    if is_semi_cont:
                        nominal = self.optim_conf["nominal_power_of_deferrable_loads"][k]
                        on_level = cp.Parameter(
                            n,
                            nonneg=True,
                            name=f"semi_cont_on_level_{k}",
                            value=np.broadcast_to(np.asarray(nominal, dtype=float), n).copy(),
                        )
                        self._semi_cont_on_level[k] = on_level
                        # A standalone thermal_battery with max_thermal_power: lower the
                        # ON level to min(nominal, cap/COP) per step. With the plain
                        # nominal, a binding cap would make OFF the only feasible state
                        # and the source would be silently dropped.
                        cap_entry = self._thermal_cap_by_load.get(k)
                        if cap_entry is not None:
                            cap_w, cap_cops = cap_entry
                            on_level.value = np.minimum(
                                on_level.value,
                                float(cap_w) / np.maximum(np.asarray(cap_cops)[:n], 1e-9),
                            )
                        if has_remainder:
                            self._add_semi_cont_remainder(
                                constraints, k, on_level, p_def_bin1[k], p_def_bin2[k]
                            )
                        else:
                            constraints.append(
                                p_deferrable[k] == cp.multiply(on_level, p_def_bin1[k])
                            )
                            constraints.append(p_def_bin1[k] == p_def_bin2[k])

            else:
                # Pure Continuous Constraints (Faster!)
                # Just bound by nominal power. No binary variables involved.
                constraints.append(p_deferrable[k] >= 0)
                constraints.append(p_deferrable[k] <= M)

                # Load deactivation parity with the binary branch above: a pure
                # continuous load has no binaries for param_load_active to act on,
                # so an inactive load (operating hours = 0, or window outside the
                # horizon) would be left as a free energy sink for surplus PV.
                # Bound it by the same activation parameter instead. Thermal loads
                # are unaffected (param_load_active is pinned to 1 for them).
                if k < len(self.param_load_active):
                    constraints.append(p_deferrable[k] <= M * self.param_load_active[k])

            # Current-power pin at t=0 (issue #605).
            # Applies to pin-eligible loads only: not semi_cont (strict p==nominal*bin),
            # not single_const (fixed-energy block; a below-nominal pin would fight the
            # required-energy target), not sequence (profile-shaped), not thermal
            # (temperature dynamics govern). Uses parametric big-M so the constraint is a
            # structural no-op when param_def_current_power_active[k]=0, enabling cache
            # reuse across calls. The same M already used for this load (computed above)
            # is reused so the bound is consistent with the p<=M*bin2 constraint.
            if (
                not is_semi_cont
                and not is_single_const
                and not is_sequence_load
                and k not in self.param_thermal
                and k not in shared_tank_membership
                and k < len(self.param_def_current_power)
                and k < len(self.param_def_current_power_active)
            ):
                constraints.append(
                    p_deferrable[k][0]
                    <= self.param_def_current_power[k]
                    + M * (1 - self.param_def_current_power_active[k])
                )
                constraints.append(
                    p_deferrable[k][0]
                    >= self.param_def_current_power[k]
                    - M * (1 - self.param_def_current_power_active[k])
                )

        # Pre-create one transfer-power variable per tank->tank flow (kW), bounded
        # by its max delivered power. The temperature-gradient bound is added after
        # both endpoint tanks have been built (their temperature variables exist).
        transfers = self._get_tank_transfers()
        transfer_vars = {}
        for tr in transfers:
            if tr.get("passive"):
                # Signed: a passive flow runs backwards when the receiver is warmer.
                q_var = cp.Variable(self.num_timesteps, name=f"xfer_{tr['from']}_{tr['to']}")
            else:
                q_var = cp.Variable(
                    self.num_timesteps, nonneg=True, name=f"xfer_{tr['from']}_{tr['to']}"
                )
                constraints.append(q_var <= tr["max_transfer_power"] / 1000.0)
            transfer_vars[(tr["from"], tr["to"])] = q_var

        # Process shared thermal tanks once each, after the per-load loop. Each
        # shared tank is fed by N >= 0 deferrable loads and/or tank->tank transfers.
        n_loads = self.optim_conf["number_of_deferrable_loads"]
        tank_temp_by_id = {}
        self._shared_tank_end = {}
        self._shared_tank_reach = {}
        # Degrees past the priced bounds of passive receivers, summed over the steps.
        self._passive_bound_misses = []
        # Delivered-heat terms of the capped flows, by source (see the joint cap below).
        self._thermal_cap_flows = {}
        self._dp_tank_entries = []  # reset the DP COP-refinement registry for this build
        for tank_idx, tank in enumerate(self._get_shared_thermal_tanks()):
            shared_pred_temp, shared_demand, shared_penalty = (
                self._add_shared_thermal_tank_constraints(
                    constraints, tank_idx, data_opt, p_load, transfer_vars
                )
            )
            if shared_penalty is not None:
                penalty_terms_total += shared_penalty
            if shared_pred_temp is not None:
                tank_temp_by_id[tank["id"]] = shared_pred_temp
                load_ids = [int(k) for k in tank.get("load_ids", [])]
                if load_ids:
                    # Surface the tank state on its member loads (predicted_temp_heater{k}).
                    for k in load_ids:
                        if k not in predicted_temps:
                            predicted_temps[k] = shared_pred_temp
                        if k not in heating_demands and shared_demand is not None:
                            heating_demands[k] = shared_demand
                else:
                    # Transfer-only tank (e.g. the room): no member load, so surface
                    # under a synthetic index beyond the real loads to get a column.
                    predicted_temps[n_loads + tank_idx] = shared_pred_temp

        # A source that feeds several storages compiles into one load per flow,
        # each capped above; its rated thermal output caps them together too.
        for thermal_cap, heat_terms in self._thermal_cap_flows.values():
            if len(heat_terms) > 1:
                constraints.append(sum(heat_terms) <= thermal_cap)

        # Couple each transfer to the temperature gradient: a pumped emitter can only
        # move heat from the hotter tank to the cooler one, at a rate bounded by the
        # conductance * (T_from - T_to). One-directional, gated on/off by a binary.
        # Without the binary, `q <= k*(from-to)` together with `q >= 0` has an EMPTY
        # feasible set the instant the receiving tank is hotter than the feeder (e.g.
        # an anchored buffer cooler than a warm pool) - making the WHOLE optimisation
        # infeasible rather than simply setting the flow to zero. xfer_on=0 forces
        # q=0 (feasible at any gradient); xfer_on=1 applies the gradient limit.
        for tr in transfers:
            q_var = transfer_vars[(tr["from"], tr["to"])]
            t_from = tank_temp_by_id.get(tr["from"])
            t_to = tank_temp_by_id.get(tr["to"])
            if t_from is not None and t_to is not None and tr.get("passive"):
                # Passive: q = k * (T_from - T_to), taken at the END of each step
                # (implicit Euler). Unlike the start-of-step gradient, this cannot
                # overshoot: one step never moves more heat than it takes to
                # equalise the two storages, however large k * dt is. The last
                # step ends past the horizon: use both modelled end temperatures.
                k_xfer = tr["transfer_coefficient"]
                constraints.append(q_var[:-1] == k_xfer * (t_from[1:] - t_to[1:]))
                end_from = self._shared_tank_end.get(tr["from"])
                end_to = self._shared_tank_end.get(tr["to"])
                if end_from is not None and end_to is not None:
                    constraints.append(q_var[-1] == k_xfer * (end_from[0] - end_to[0]))
                else:
                    constraints.append(q_var[-1] == k_xfer * (t_from[-1] - t_to[-1]))
            elif t_from is not None and t_to is not None:
                k_xfer = tr["transfer_coefficient"]
                qmax = tr["max_transfer_power"] / 1000.0
                xfer_on = cp.Variable(
                    self.num_timesteps, boolean=True, name=f"xfer_on_{tr['from']}_{tr['to']}"
                )
                # Off, any gradient is allowed: M covers how much hotter the
                # receiver can be than the feeder, starts included.
                lo_from = self._shared_tank_temp_range(tr["from"])[0]
                hi_to = self._shared_tank_temp_range(tr["to"])[1]
                big_m_xfer = k_xfer * max(SHARED_TANK_CAP_BIG_M_TEMP, hi_to - lo_from + 1.0)
                constraints.append(q_var <= k_xfer * (t_from - t_to) + big_m_xfer * (1 - xfer_on))
                # The same limit at the END of the step: the gradient at the start
                # alone lets one step move more heat than it takes to equalise the
                # two tanks, leaving the receiver hotter than the tank that fed it.
                constraints.append(
                    q_var[:-1] <= k_xfer * (t_from[1:] - t_to[1:]) + big_m_xfer * (1 - xfer_on[:-1])
                )
                # The last step ends past the horizon: bound it with both tanks'
                # modelled end temperatures.
                end_from = self._shared_tank_end.get(tr["from"])
                end_to = self._shared_tank_end.get(tr["to"])
                if end_from is not None and end_to is not None:
                    big_m_end = big_m_xfer + k_xfer * (end_from[1] + end_to[1])
                    constraints.append(
                        q_var[-1]
                        <= k_xfer * (end_from[0] - end_to[0]) + big_m_end * (1 - xfer_on[-1])
                    )
                constraints.append(q_var <= qmax * xfer_on)
            else:
                # One or both endpoint temperatures are absent (a tank id in
                # tank_transfers that no shared tank produced a temperature variable
                # for). Without both temperatures the hot->cold gradient guard cannot
                # be built; leaving q bounded only by 0 <= q <= max_power would let the
                # solver pump energy uphill (cold -> hot) with no thermodynamic check.
                # Force the transfer to zero and warn rather than fail silently.
                missing = [
                    tid for tid, temp in ((tr["from"], t_from), (tr["to"], t_to)) if temp is None
                ]
                self.logger.warning(
                    "tank_transfers entry %s->%s references tank id(s) %s with no shared-tank "
                    "temperature variable; forcing this transfer to zero.",
                    tr["from"],
                    tr["to"],
                    missing,
                )
                constraints.append(q_var == 0)

        # Expose the per-flow pump decisions so the results frame can surface them
        # after the solve (read via q_var.value in _build_results_dataframe).
        self.transfer_vars = transfer_vars

        return predicted_temps, heating_demands, penalty_terms_total, q_inputs

    def _add_deferrable_group_constraints(self, constraints, relaxed=False):
        """Add shared power budget and mutual exclusion constraints for deferrable load groups.

        Args:
            constraints: List of CVXPY constraints to append to.
            relaxed: If True, this is the relaxed-LP fallback rebuild. The shared
                power budget and mutual exclusion are BOTH still added - mutual
                exclusion is a physical constraint (one actuator cannot drive two
                targets at once), so it must survive the fallback exactly like the
                max_supply_temperature gate. Only the soft per-load binaries
                (semi-continuous, single-constant) are dropped by the caller; the
                mutual-exclusion binaries are re-created here on the spot.
        """
        groups = self.optim_conf.get("deferrable_load_groups", [])
        if not groups:
            return

        p_deferrable = self.vars["p_deferrable"]

        for gi, group in enumerate(groups):
            members = [utils.parse_deferrable_group_member(name) for name in group["names"]]
            indices = [idx for kind, idx in members if kind == "deferrable"]
            max_power = group.get("max_power")
            mutual_exclusion = group.get("mutual_exclusion", False)

            self.logger.debug(f"Adding group {gi} constraints for group members {members}")

            # Shared power budget at each timestep (#1366):
            #   sum_i w_i * p_deferrable_i + sum_k (c_k * charge_k + d_k * discharge_k)
            #   <= max_power
            # with charge_k = -p_sto_neg[k] and discharge_k = p_sto_pos[k], both >= 0
            # and kept apart by the battery's direction binary E[k]. Validation
            # (utils.check_deferrable_load_groups) keeps w and c in (0, 1] and d in
            # [-c, 0]. A unit weight adds the plain term and a zero discharge weight
            # adds nothing, so a group without weights builds the same row as before.
            # The relaxed retry rebuilds this row on the same battery variables and
            # the same Parameter. A semi-continuous load with a fractional remainder
            # step counts at its ON level, not at the remainder step's average power
            # (issue #1105); its weight scales that term the same way.
            if max_power is not None:
                weights = group.get("weights") or {}
                terms = []
                for name, (kind, idx) in zip(group["names"], members, strict=True):
                    if kind == "deferrable":
                        weight = weights.get(name, 1)
                        if idx in self._semi_cont_remainder and idx in self._semi_cont_on_level:
                            term = cp.multiply(
                                self._semi_cont_on_level[idx], self.vars["p_def_bin2"][idx]
                            )
                        else:
                            term = p_deferrable[idx]
                        terms.append(term if weight == 1 else weight * term)
                        continue
                    battery_weight = weights.get(name) or {}
                    charge_weight = battery_weight.get("charge", 1)
                    discharge_weight = battery_weight.get("discharge", 0)
                    charge = -self.vars["p_sto_neg"][idx]
                    terms.append(charge if charge_weight == 1 else charge_weight * charge)
                    if discharge_weight != 0:
                        terms.append(discharge_weight * self.vars["p_sto_pos"][idx])
                    loss = self._battery_active_loss([idx])
                    if loss is not None:
                        # The loss adds to a charge and is missing from a discharge, so it
                        # counts at the weight of the direction the battery runs in. Convex,
                        # since the discharge weight is never larger than the charge weight.
                        loss_w = self._battery_conf_as_lists()["active_power_loss"][idx]
                        charge_loss = cp.pos(loss - loss_w * self.vars["E"][idx])
                        terms.append((charge_weight + discharge_weight) * charge_loss)
                        terms.append(-discharge_weight * loss)
                group_power_sum = sum(terms)
                limit = self.param_group_max_power.get(gi)
                constraints.append(group_power_sum <= (max_power if limit is None else limit))

            # Mutual exclusion: at most one load active per timestep. This is a
            # PHYSICAL limit (one heat source cannot serve two targets at once), so
            # it is kept in the relaxed-LP fallback too - otherwise an infeasible or
            # timed-out MILP silently drops it and schedules both loads at once,
            # which reads as "mutual_exclusion not honoured". In the relaxed rebuild
            # the soft per-load binaries are disabled (semi_cont forced False), so
            # every member takes the anonymous-binary branch below; the resulting
            # fallback is a small MILP rather than a pure LP, which is the correct
            # trade for not publishing a plan the hardware cannot execute.
            if mutual_exclusion:
                semi_cont = self.optim_conf["treat_deferrable_load_as_semi_cont"]
                activity_bins = []
                for i in indices:
                    if semi_cont[i] and not relaxed:
                        activity_bins.append(self.vars["p_def_bin2"][i])
                    else:
                        bin_var = cp.Variable(
                            self.num_timesteps,
                            boolean=True,
                            name=f"group{gi}_active_{i}",
                        )
                        self.vars["group_activity"][(gi, i)] = bin_var
                        nominal = self.optim_conf["nominal_power_of_deferrable_loads"][i]
                        if isinstance(nominal, list):
                            nominal = max(nominal)
                        constraints.append(self.vars["p_deferrable"][i] <= nominal * bin_var)
                        activity_bins.append(bin_var)
                constraints.append(cp.sum(cp.vstack(activity_bins), axis=0) <= 1)

    def _warn_deferrable_group_budgets(self) -> None:
        """After a failed relaxed retry, point at the group budgets as a likely cause (#1366)."""
        budget_groups = [
            gi
            for gi, group in enumerate(self.optim_conf.get("deferrable_load_groups") or [])
            if group.get("max_power") is not None
        ]
        if budget_groups:
            self.logger.warning(
                "deferrable_load_groups %s set a max_power that every step must meet. Power "
                "forced into a step (a def_current_power pin, a load inside its minimum on "
                "time or already running as a single constant load, a hard soc_target, or a "
                "battery below its minimum state of charge) can exceed it and make the "
                "problem infeasible. A runtime max_power worked out from a meter reading has "
                "to add back what the group's own members draw now.",
                budget_groups,
            )

    def _update_deferrable_group_params(self, num_timesteps: int) -> None:
        """Refresh the per-step deferrable_load_groups budgets for this run (#1366).

        A runtime ``max_power`` list of 2 or more entries is held in a Parameter, so
        a new list on each MPC call reuses the cached problem. A scalar or a
        one-entry list stays a constant in the row, as before. The list must have
        one entry per step of this run's horizon. An infinite entry (no limit at
        that step) is stored as a finite value above anything the group can draw.
        Creating, resizing or dropping a
        Parameter clears the built problem, so it is rebuilt against the current
        set of Parameters.

        :param num_timesteps: the number of steps in this run
        :type num_timesteps: int
        :raises utils.RuntimeParamError: for a list of the wrong length or with an
            entry that is not a number of 0 or above
        """
        per_step = {}
        for gi, group in enumerate(self.optim_conf.get("deferrable_load_groups") or []):
            max_power = group.get("max_power")
            if not isinstance(max_power, list) or len(max_power) < 2:
                continue
            if len(max_power) != num_timesteps:
                raise utils.RuntimeParamError(
                    f"deferrable_load_groups[{gi}]: 'max_power' has {len(max_power)} "
                    f"entries, but this run has {num_timesteps} timesteps"
                )
            # Checked here too for direct Optimization callers, who skip
            # treat_runtimeparams. Infinity means no limit at that step.
            if not all(utils._is_real_number(v, allow_inf=True) and v >= 0 for v in max_power):
                raise utils.RuntimeParamError(
                    f"deferrable_load_groups[{gi}]: every 'max_power' entry must be a "
                    "number of 0 or above"
                )
            values = np.asarray(max_power, dtype=float)
            no_limit = np.isinf(values)
            if no_limit.any():
                # cvxpy before 1.9 refuses inf in a nonneg Parameter (its check works
                # out inf - inf), so a no-limit step gets a finite value the group
                # can never reach: every member at its full power, twice, plus 1 W.
                # Validation keeps the weights at 1 or below; a larger one from a
                # direct caller still scales its member's share of the ceiling.
                weights = group.get("weights") or {}
                ceiling = 0.0
                for name in group["names"]:
                    kind, idx = utils.parse_deferrable_group_member(name)
                    weight = weights.get(name)
                    if kind == "deferrable":
                        nominal = self.optim_conf["nominal_power_of_deferrable_loads"][idx]
                        factor = 1.0 if weight is None else max(1.0, float(weight))
                        ceiling += factor * float(np.max(nominal))
                    elif idx < len(self.param_battery_charge_power_max):
                        charge_weight = (weight or {}).get("charge", 1)
                        charge_max = self.param_battery_charge_power_max[idx].value
                        loss = self._battery_conf_as_lists()["active_power_loss"][idx]
                        ceiling += max(1.0, float(charge_weight)) * (float(charge_max or 0) + loss)
                values[no_limit] = 2.0 * ceiling + 1.0
            per_step[gi] = values
        for gi in list(self.param_group_max_power):
            if gi not in per_step:
                del self.param_group_max_power[gi]
                self.prob = None
        for gi, values in per_step.items():
            param = self.param_group_max_power.get(gi)
            if param is None or param.shape != (num_timesteps,):
                param = cp.Parameter(num_timesteps, nonneg=True, name=f"group{gi}_max_power")
                self.param_group_max_power[gi] = param
                self.prob = None
            param.value = values

    def _build_results_dataframe(
        self,
        data_opt,
        unit_load_cost,
        unit_prod_price,
        p_load,
        p_pv,
        soc_init,
        predicted_temps,
        heating_demands,
        debug,
        q_inputs=None,
        transfer_vars=None,
        p_pv_plants=None,
        self_discharge_unserved_vars=None,
    ):
        """Build the final results DataFrame (Vectorized extraction).

        ``p_pv_plants`` is the optional per-plant split of ``p_pv`` (#1150): a frame with
        one ``P_PV_plant{j}`` column per plant, row for row like ``p_pv``. The columns are
        diagnostic output only, written next to ``P_PV``; the optimization never reads them.
        """
        opt_tp = pd.DataFrame(index=data_opt.index)
        solver_zero_tol = 1e-9

        # Helper to safely get value or zeroes
        def get_val(var):
            if var is None:
                return np.zeros(self.num_timesteps)
            val = var.value
            if val is None:
                return np.zeros(self.num_timesteps)
            arr = np.array(val, copy=True)
            arr[np.isclose(arr, 0.0, atol=solver_zero_tol, rtol=0.0)] = 0.0
            return arr

        # Main Power Variables
        opt_tp["P_PV"] = p_pv
        if p_pv_plants is not None:
            # Positional, exactly like P_PV above (an array), so the index never matters.
            for plant_col in p_pv_plants.columns:
                opt_tp[plant_col] = p_pv_plants[plant_col].to_numpy(dtype=float)
        opt_tp["P_Load"] = p_load

        if self.n_inv > 1:
            # Per inverter: the PV forecast the model was given, its curtailment and its spill (#1150)
            curt_vars = self.vars["p_pv_curtailment_inv"]
            for i, pv_param in enumerate(self.param_pv_inv):
                if pv_param is not None:
                    opt_tp[f"P_PV_{i}"] = np.array(pv_param.value, dtype=float)
            for i, curt in enumerate(curt_vars):
                if curt is not None:
                    opt_tp[f"P_PV_curtailment_{i}"] = get_val(curt)
            if any(c is not None for c in curt_vars):
                opt_tp["P_PV_curtailment"] = sum(get_val(c) for c in curt_vars if c is not None)
            spilled = {}
            for i, spill in enumerate(self.vars["p_pv_spill_inv"]):
                if spill is not None:
                    spilled[i] = get_val(spill)
                    opt_tp[f"P_PV_spill_{i}"] = spilled[i]
            self._log_spill(spilled, data_opt.index)
        elif self.plant_conf["compute_curtailment"]:
            opt_tp["P_PV_curtailment"] = get_val(self.vars.get("p_pv_curtailment"))

        opt_tp["P_grid_pos"] = get_val(self.vars["p_grid_pos"])
        opt_tp["P_grid_neg"] = get_val(self.vars["p_grid_neg"])
        opt_tp["P_grid"] = opt_tp["P_grid_pos"] + opt_tp["P_grid_neg"]

        # Deferrable Loads
        p_def_sum = np.zeros(self.num_timesteps)
        for k in range(self.optim_conf["number_of_deferrable_loads"]):
            p_def_k = get_val(self.vars["p_deferrable"][k])
            opt_tp[f"P_deferrable{k}"] = p_def_k
            p_def_sum += p_def_k

        # Report the optimization preference apart from real import/export
        # costs. The per-slot entries are the transition ending at that slot;
        # slot zero is included only when a previous setpoint was supplied.
        if any(weight > 0 for weight in self._def_power_change_weights):
            total_change_cost = np.zeros(self.num_timesteps)
            for k, weight in enumerate(self._def_power_change_weights):
                if weight <= 0:
                    continue
                powers = opt_tp[f"P_deferrable{k}"].to_numpy(dtype=float)
                costs = np.zeros(self.num_timesteps)
                if len(powers) and self.param_def_previous_power_valid[k].value > 0.5:
                    costs[0] = (
                        weight * abs(powers[0] - self.param_def_previous_power[k].value) / 1000.0
                    )
                if len(powers) > 1:
                    costs[1:] = weight * np.abs(np.diff(powers)) / 1000.0
                opt_tp[f"deferrable_power_change_cost{k}"] = costs
                total_change_cost += costs
            opt_tp["deferrable_power_change_cost"] = total_change_cost

        # Tank-to-tank transfers (modulated pump flows): one additive column per
        # flow, in W to match the other power columns - the actionable pump schedule.
        if transfer_vars is None:
            transfer_vars = getattr(self, "transfer_vars", {})
        for (frm, to), q_var in transfer_vars.items():
            opt_tp[f"P_transfer_{frm}_{to}"] = get_val(q_var) * 1000.0  # kW -> W

        # Battery Results (#610). This independently recomputes the SOC/P_batt
        # recursion per battery in numpy space over realized values; it must
        # stay in lockstep with the CVXPY-expression cumsum recursion in
        # _add_battery_constraints (the per-k cap/eff_dis/eff_chg reads below
        # mirror that method exactly). ``soc_init`` is a scalar at n_batt==1
        # (unchanged from today) or a length-n_batt list at n_batt>1 (see
        # perform_optimization).
        if self.optim_conf["set_use_battery"]:
            batt_conf = self._battery_conf_as_lists()
            p_sto_pos_list = [get_val(v) for v in self.vars["p_sto_pos"]]
            p_sto_neg_list = [get_val(v) for v in self.vars["p_sto_neg"]]
            if self_discharge_unserved_vars is None:
                self_discharge_unserved_vars = self.vars.get("battery_self_discharge_unserved")
            batt_stress_vars = self.vars.get("batt_stress_cost")
            soc_deficit_vars = self.vars.get("soc_deficit_cost")
            soc_surplus_vars = self.vars.get("soc_surplus_cost")

            p_batt_fleet_total = np.zeros(self.num_timesteps)
            soc_opt_list = []
            for k in range(self.n_batt):
                p_batt_k = p_sto_pos_list[k] + p_sto_neg_list[k]
                p_batt_fleet_total = p_batt_fleet_total + p_batt_k

                # Reconstruct SOC for this battery
                eff_dis_k = batt_conf["eff_dis"][k]
                eff_chg_k = batt_conf["eff_chg"][k]
                cap_k = batt_conf["cap"][k]
                power_flow_k = (p_sto_pos_list[k] * (1 / eff_dis_k)) + (
                    p_sto_neg_list[k] * eff_chg_k
                )
                energy_change_k = power_flow_k * self._step_hours()
                self_discharge_power = batt_conf["self_discharge_power"][k]
                if self_discharge_power > 0:
                    actual_self_discharge = self_discharge_power * self._step_hours()
                    if self_discharge_unserved_vars is not None:
                        actual_self_discharge = actual_self_discharge - get_val(
                            self_discharge_unserved_vars[k]
                        )
                    energy_change_k = energy_change_k + actual_self_discharge
                cumulative_change_k = np.cumsum(energy_change_k)
                soc_init_k = soc_init[k] if isinstance(soc_init, list) else soc_init
                soc_opt_k = soc_init_k - (cumulative_change_k / cap_k)
                soc_opt_list.append(soc_opt_k)

                if self.n_batt > 1:
                    # N>1 (#610): per-battery columns; no bare "SOC_opt" -
                    # SOC has no meaningful fleet aggregate.
                    opt_tp[f"P_batt_{k}"] = p_batt_k
                    opt_tp[f"SOC_opt_{k}"] = soc_opt_k
                    if batt_stress_vars is not None:
                        opt_tp[f"batt_stress_cost_{k}"] = get_val(batt_stress_vars[k])
                    if soc_deficit_vars is not None:
                        opt_tp[f"soc_deficit_cost_{k}"] = get_val(soc_deficit_vars[k])
                    if soc_surplus_vars is not None:
                        opt_tp[f"soc_surplus_cost_{k}"] = get_val(soc_surplus_vars[k])

            # Fleet-total P_batt always present (#610); at n_batt==1 this is
            # byte-identical to today's single "P_batt" column.
            opt_tp["P_batt"] = p_batt_fleet_total
            if self.n_batt == 1:
                # N=1: byte-identical to today - bare column names, and
                # SOC_opt is the only SOC column (no per-battery suffix).
                opt_tp["SOC_opt"] = soc_opt_list[0]
                if batt_stress_vars is not None:
                    opt_tp["batt_stress_cost"] = get_val(batt_stress_vars[0])
                if soc_deficit_vars is not None:
                    opt_tp["soc_deficit_cost"] = get_val(soc_deficit_vars[0])
                if soc_surplus_vars is not None:
                    opt_tp["soc_surplus_cost"] = get_val(soc_surplus_vars[0])

        # Hybrid Inverter Results
        if self.n_inv > 1:
            p_inverter_list = [get_val(v) for v in self.vars["p_inverter"]]
            for i, p_inv in enumerate(p_inverter_list):
                opt_tp[f"P_hybrid_inverter_{i}"] = p_inv
            opt_tp["P_hybrid_inverter"] = sum(p_inverter_list)
            for i, stress_var in enumerate(self.vars.get("inv_stress_cost_inv", [])):
                if stress_var is not None:
                    opt_tp[f"inv_stress_cost_{i}"] = get_val(stress_var)
        elif self.plant_conf["inverter_is_hybrid"]:
            opt_tp["P_hybrid_inverter"] = get_val(self.vars["p_hybrid_inverter"])
            if "inv_stress_cost" in self.vars:
                opt_tp["inv_stress_cost"] = get_val(self.vars["inv_stress_cost"])

        # Costs & Prices
        opt_tp["unit_load_cost"] = unit_load_cost
        opt_tp["unit_prod_price"] = unit_prod_price

        # Add Power Limits to Results (Required for Validation/Tests)
        n = self.num_timesteps
        opt_tp["maximum_power_from_grid"] = self._prepare_power_limit_array(
            self.plant_conf.get("maximum_power_from_grid", 9000), "maximum_power_from_grid", n
        )
        opt_tp["maximum_power_to_grid"] = self._prepare_power_limit_array(
            self.plant_conf.get("maximum_power_to_grid", 9000), "maximum_power_to_grid", n
        )

        # Cost scaling factor (kW conversion and sign flip for minimization -> profit)
        scale = -0.001 * self._step_hours()

        if self.optim_conf["set_total_pv_sell"]:
            cost_profit = scale * (
                unit_load_cost * (p_load + p_def_sum) + unit_prod_price * opt_tp["P_grid_neg"]
            )
        else:
            cost_profit = scale * (
                unit_load_cost * opt_tp["P_grid_pos"] + unit_prod_price * opt_tp["P_grid_neg"]
            )

        opt_tp["cost_profit"] = cost_profit

        # Specific Cost Function Breakdown
        if self.costfun == "profit":
            opt_tp["cost_fun_profit"] = cost_profit

        elif self.costfun == "cost":
            if self.optim_conf["set_total_pv_sell"]:
                opt_tp["cost_fun_cost"] = scale * unit_load_cost * (p_load + p_def_sum)
            else:
                opt_tp["cost_fun_cost"] = scale * unit_load_cost * opt_tp["P_grid_pos"]

        elif self.costfun == "self-consumption":
            # The objective's grid flows without the big-M factor, which only drives the
            # optimizer. Unlike cost_profit, independent of set_total_pv_sell.
            opt_tp["cost_fun_selfcons"] = scale * (
                unit_load_cost * opt_tp["P_grid_pos"] + unit_prod_price * opt_tp["P_grid_neg"]
            )

        if self._shortened_hours is not None:
            opt_tp["step_duration_seconds"] = self._step_hours() * 3600
            effective_starts = pd.Series(opt_tp.index, index=opt_tp.index)
            effective_starts.iloc[0] = self._shortened_effective_start.tz_convert(opt_tp.index.tz)
            opt_tp["step_effective_start"] = effective_starts

        # Optimization Status
        opt_tp["optim_status"] = self.optim_status

        # Thermal Details
        # Shared-tank members carry `thermal_source`, not `thermal_config` /
        # `thermal_battery`, so their comfort bounds live on the owning tank.
        shared_tank_membership = self._load_shared_tank_membership()
        for k, pred_temp_var in predicted_temps.items():
            temp_values = get_val(pred_temp_var)
            opt_tp[f"predicted_temp_heater{k}"] = np.round(temp_values, 2)

            if "def_load_config" in self.optim_conf and k < len(self.optim_conf["def_load_config"]):
                # Robustly get config (support both thermal_config and thermal_battery).
                # k beyond the load list = a transfer-only tank (e.g. a room fed by a
                # buffer); its temperature column is emitted above, no per-load config.
                load_conf = self.optim_conf["def_load_config"][k]
                conf = load_conf.get("thermal_config") or load_conf.get("thermal_battery") or {}
                if not conf and k in shared_tank_membership:
                    tank = self._get_shared_thermal_tanks()[shared_tank_membership[k]]
                    desired_raw = tank.get("desired_temperatures")
                    if isinstance(desired_raw, int | float):
                        desired_raw = [float(desired_raw)] * self.num_timesteps
                    conf = {**tank, "desired_temperatures": desired_raw}
                    # Publish the floor the solver enforced (static list and
                    # min_temperature_curve combined), not the raw static list.
                    floor = self._shared_tank_min_floors.get(shared_tank_membership[k])
                    if floor:
                        conf["min_temperatures"] = floor

                # Store Target/Desired Temperatures (Legacy behavior)
                # Only look for 'desired_temperatures'.
                targets = conf.get("desired_temperatures")

                if targets:
                    tgt_series = pd.Series(targets)
                    if len(tgt_series) > len(opt_tp):
                        tgt_series = tgt_series.iloc[: len(opt_tp)]
                    tgt_series.index = opt_tp.index[: len(tgt_series)]
                    opt_tp[f"target_temp_heater{k}"] = tgt_series

                # Store Explicit Min/Max Constraints (New request)
                for bound in ["min", "max"]:
                    key = f"{bound}_temperatures"
                    if conf.get(key):
                        bound_series = pd.Series(conf[key])
                        # Align length with optimization horizon
                        if len(bound_series) > len(opt_tp):
                            bound_series = bound_series.iloc[: len(opt_tp)]
                        bound_series.index = opt_tp.index[: len(bound_series)]
                        opt_tp[f"{bound}_temp_heater{k}"] = bound_series

        for k, heat_demand in heating_demands.items():
            opt_tp[f"heating_demand_heater{k}"] = heat_demand

        if q_inputs:
            for k, q_input_var in q_inputs.items():
                q_values = get_val(q_input_var)
                opt_tp[f"q_input_heater{k}"] = np.round(q_values, 4)

        # Debug Columns
        if debug:
            for k in range(self.optim_conf["number_of_deferrable_loads"]):
                opt_tp[f"P_def_start_{k}"] = get_val(self.vars["p_def_start"][k])
                opt_tp[f"P_def_bin2_{k}"] = get_val(self.vars["p_def_bin2"][k])

        return opt_tp

    @staticmethod
    def _has_feasible_incumbent(prob, tol: float = 1e-3) -> bool:
        """Whether a time-limited solve actually holds a feasible solution.

        cvxpy reports ``user_limit`` with an objective value whether or not the
        solver found a solution before the limit: with HiGHS, a time-out with no
        incumbent comes back as ``user_limit`` with value 0.0 and every variable
        at 0, violating the constraints. So a value is no proof. HiGHS reports the
        primal solution status (2 = feasible); for other solvers the constraints
        are checked directly, and so are the boolean and integer variables, which
        are not in the constraint list: values from an LP relaxation satisfy the
        constraints but can be fractional.
        """
        if prob is None or getattr(prob, "value", None) is None:
            return False
        try:
            stats = getattr(prob, "solver_stats", None)
            extra = getattr(stats, "extra_stats", None)
            primal_status = getattr(extra, "primal_solution_status", None)
            if primal_status is not None:
                return int(primal_status) == 2
            for constraint in prob.constraints:
                violation = constraint.violation()
                if violation is None:
                    return False
                if np.max(np.abs(np.atleast_1d(violation)), initial=0.0) > tol:
                    return False
            variables = prob.variables() if callable(getattr(prob, "variables", None)) else []
            for variable in variables:
                is_boolean = variable.attributes.get("boolean")
                marked = is_boolean or variable.attributes.get("integer")
                if not marked:
                    continue
                if variable.value is None:
                    return False
                values = np.asarray(variable.value, dtype=float)
                if marked is not True:  # a list of index tuples
                    values = values[tuple(np.array(marked).T)]
                values = np.atleast_1d(values)
                if np.max(np.abs(values - np.round(values)), initial=0.0) > tol:
                    return False
                if is_boolean and (
                    np.min(values, initial=0.0) < -tol or np.max(values, initial=1.0) > 1 + tol
                ):
                    return False
            return True
        except Exception:
            return False

    @staticmethod
    def _needs_relaxed_retry(status, value, feasible_incumbent: bool = False) -> bool:
        """Whether a solve is discarded for the binary-relaxed fallback.

        A ``user_limit`` status means the MILP solver hit its time limit. When it
        carries a feasible incumbent (``feasible_incumbent``, see
        ``_has_feasible_incumbent``) that near-optimal plan is BETTER than the
        relaxed fallback (which drops the semi-continuous binaries, so it can run a
        min-power source below its physical floor), so it is kept. Without proof of
        a feasible incumbent it is discarded. Otherwise fall back only when the
        solve is unusable: infeasible, unbounded, no status, or no objective value.
        """
        if status == "user_limit":
            return not feasible_incumbent or value is None
        return status in ("infeasible", "unbounded", None) or value is None

    @staticmethod
    def _accept_dp_resolve(status, value, feasible_incumbent: bool = False) -> bool:
        """Whether the DP refinement's re-solve result is usable.

        Defined as the exact complement of ``_needs_relaxed_retry`` so the DP
        re-solve accepts and rejects statuses with the SAME policy as the main
        solve path. A single shared predicate keeps the two from drifting apart.
        """
        status_norm = str(status).lower() if status is not None else None
        return not Optimization._needs_relaxed_retry(status_norm, value, feasible_incumbent)

    @staticmethod
    def _remainder_solver_opts(selected_solver, solver_opts: dict) -> dict:
        """Copy of ``solver_opts`` with a 1e-7 integer feasibility tolerance for the
        solvers whose default (1e-5) equals the remainder resolution: Gurobi
        ``IntFeasTol`` and CPLEX ``mip.tolerances.integrality``. HiGHS is unchanged."""
        opts = dict(solver_opts)
        if selected_solver == cp.GUROBI:
            opts["IntFeasTol"] = REMAINDER_INTEGRALITY_TOL
        elif selected_solver == cp.CPLEX:
            opts["cplex_params"] = {
                **opts.get("cplex_params", {}),
                "mip.tolerances.integrality": REMAINDER_INTEGRALITY_TOL,
            }
        return opts

    @staticmethod
    def _dp_resolve_opts(solver_opts: dict) -> dict:
        """Solver options for the DP refinement's re-solve: half the time budget.

        The re-solve runs AFTER the main solve may already have spent its full
        time limit; handing it the full budget again can nearly double a cycle's
        wall clock on exactly the hard problems that hit the limit. Half the
        budget (floor 10 s) applies to each solver's own limit option: HiGHS
        ``time_limit``, Gurobi ``TimeLimit`` and CPLEX ``cplex_params['timelimit']``.
        A re-solve that times out without a feasible solution is rejected by
        ``_accept_dp_resolve`` and the static solve is kept. Returns a copy - never mutates the input.
        """

        def half(value):
            return max(10.0, float(value) / 2.0)

        opts = dict(solver_opts)
        for key in ("time_limit", "TimeLimit"):
            if key in opts:
                opts[key] = half(opts[key])
        cplex = opts.get("cplex_params")
        if isinstance(cplex, dict) and "timelimit" in cplex:
            opts["cplex_params"] = {**cplex, "timelimit": half(cplex["timelimit"])}
        return opts

    def perform_optimization(
        self,
        data_opt: pd.DataFrame,
        p_pv: np.array,
        p_load: np.array,
        unit_load_cost: np.array,
        unit_prod_price: np.array,
        soc_init: float | list | None = None,
        soc_final: float | list | None = None,
        soc_target: float | list | None = None,
        soc_target_timestep: int | list | None = None,
        current_period_peak: float | None = None,
        capacity_charge_window: list | None = None,
        capacity_charge_consideration: list | None = None,
        capacity_charge_current_interval_history: list | None = None,
        def_total_hours: list | None = None,
        def_total_timestep: list | None = None,
        def_start_timestep: list | None = None,
        def_end_timestep: list | None = None,
        def_init_temp: list | None = None,
        min_power_of_deferrable_loads: list | None = None,
        debug: bool | None = False,
        stage_times: dict[str, float] | None = None,
        battery_availability: float | list | None = None,
        battery_discharge_energy_max: float | list | None = None,
        def_availability: float | list | None = None,
        p_pv_plants: pd.DataFrame | None = None,
        pv_plant_inverters: list | None = None,
        battery_discharge_availability: float | list | None = None,
        soc_floor: list | None = None,
        def_previous_power: list | None = None,
        def_previous_power_valid: list | None = None,
        first_time_step_effective_time: str | None = None,
        first_time_step_elapsed_import: float | None = None,
    ) -> pd.DataFrame:
        r"""
        Perform the actual optimization using Convex Programming (CVXPY).
        Serializes execution per Optimization instance to prevent concurrent requests
        from mixing parameter updates and solve state.
        Includes automatic fallback to relaxed LP if MILP fails or times out.

        If ``stage_times`` is provided, the wall-clock duration of three
        internal phases is recorded under the keys ``optim_solve.build``,
        ``optim_solve.solve`` and ``optim_solve.extract``. These nest under
        the existing ``optim_solve`` parent timer in ``command_line.py`` and
        sum to it within a few milliseconds.

        ``soc_init``/``soc_final`` accept either a bare float (broadcast to
        every battery - the single-battery calling convention, unchanged at
        ``number_of_batteries == 1``) or a list of exactly
        ``number_of_batteries`` entries (#610); passing per-battery values
        through from command_line.py at runtime is command_line.py's job -
        this signature already accepts the list shape today.

        ``battery_availability`` (see _normalize_battery_availability) scales
        each battery's charge/discharge power limit per timestep, so a battery
        that is only connected part of the horizon (an EV) can be modelled
        without changing ``number_of_batteries``. ``battery_discharge_energy_max``
        caps the energy each battery may deliver over the horizon (Wh, battery
        side; ``None`` = no cap). ``soc_target``/``soc_target_timestep`` accept a
        per-battery list too; a battery with a target but no timestep gets it at
        its last connected timestep (the departure); pass that battery's
        ``soc_final`` equal to the target, since its SOC is frozen afterwards.

        ``def_availability`` is the same per-timestep fraction for each
        deferrable load (see _apply_def_availability): it scales the load's
        power ceiling, and ``0`` keeps the load off in that step whatever else
        would force it on.

        ``p_pv_plants`` is the optional per-plant split of ``p_pv`` (a frame of
        ``P_PV_plant{j}`` columns, row for row like ``p_pv``; see
        ``Forecast.get_pv_plant_split``). It is only copied into the results next to
        ``P_PV``; it does not touch any variable, constraint or the objective. ``None``
        (the default) gives exactly the results without it.

        ``pv_plant_inverters`` is the inverter number of each ``p_pv_plants`` column
        (``Forecast.get_pv_plant_inverters``). It is read only above one inverter, where
        the PV of each inverter is the sum of its columns; with one PV inverter the whole
        ``p_pv`` goes to it and the argument may be ``None``.

        ``battery_discharge_availability`` has the shape and validation of
        ``battery_availability`` but scales only the discharge power limit, so a
        battery can be kept from discharging while it may still charge. It
        multiplies with ``battery_availability``. ``None`` (the default) changes
        nothing.

        ``soc_floor`` (see _soc_floor_energy) is a soft per-step minimum SoC for
        each battery: every Wh the plan stays under it is priced at
        SOC_FLOOR_SHORTFALL_PENALTY_FACTOR, so it holds whenever it can and the
        floor itself never makes the problem infeasible. A run that starts under the floor keeps that
        shortfall instead of charging back up (it holds at ``soc_init``, and a
        later rise is built by its own increase); a floor out of reach is lowered
        to what the battery can reach. ``None`` (the default) changes nothing.
        """
        with self._solve_lock:
            return self._perform_optimization_locked(
                data_opt=data_opt,
                p_pv=p_pv,
                p_load=p_load,
                unit_load_cost=unit_load_cost,
                unit_prod_price=unit_prod_price,
                soc_init=soc_init,
                soc_final=soc_final,
                soc_target=soc_target,
                soc_target_timestep=soc_target_timestep,
                current_period_peak=current_period_peak,
                capacity_charge_window=capacity_charge_window,
                capacity_charge_consideration=capacity_charge_consideration,
                capacity_charge_current_interval_history=capacity_charge_current_interval_history,
                def_total_hours=def_total_hours,
                def_total_timestep=def_total_timestep,
                def_start_timestep=def_start_timestep,
                def_end_timestep=def_end_timestep,
                def_init_temp=def_init_temp,
                min_power_of_deferrable_loads=min_power_of_deferrable_loads,
                debug=debug,
                stage_times=stage_times,
                battery_availability=battery_availability,
                battery_discharge_energy_max=battery_discharge_energy_max,
                def_availability=def_availability,
                p_pv_plants=p_pv_plants,
                pv_plant_inverters=pv_plant_inverters,
                battery_discharge_availability=battery_discharge_availability,
                soc_floor=soc_floor,
                first_time_step_effective_time=first_time_step_effective_time,
                first_time_step_elapsed_import=first_time_step_elapsed_import,
                def_previous_power=def_previous_power,
                def_previous_power_valid=def_previous_power_valid,
            )

    def _surplus_is_generation(self, p_pv) -> bool:
        """Whether power supplied behind the meter can be planned as PV exactly:
        one inverter, not hybrid (PV not routed through it), no curtailment
        (the solver could not curtail it), PV not all sold (it would be
        priced as this house's production), one PV series."""
        return (
            self.n_inv == 1
            and not self.plant_conf.get("inverter_is_hybrid")
            and not self.plant_conf.get("compute_curtailment")
            and not self.optim_conf.get("set_total_pv_sell")
            and np.ndim(p_pv) == 1
        )

    def _perform_optimization_locked(
        self,
        data_opt: pd.DataFrame,
        p_pv: np.array,
        p_load: np.array,
        unit_load_cost: np.array,
        unit_prod_price: np.array,
        soc_init: float | list | None = None,
        soc_final: float | list | None = None,
        soc_target: float | list | None = None,
        soc_target_timestep: int | list | None = None,
        current_period_peak: float | None = None,
        capacity_charge_window: list | None = None,
        capacity_charge_consideration: list | None = None,
        capacity_charge_current_interval_history: list | None = None,
        def_total_hours: list | None = None,
        def_total_timestep: list | None = None,
        def_start_timestep: list | None = None,
        def_end_timestep: list | None = None,
        def_init_temp: list | None = None,
        min_power_of_deferrable_loads: list | None = None,
        debug: bool | None = False,
        stage_times: dict[str, float] | None = None,
        battery_availability: float | list | None = None,
        battery_discharge_energy_max: float | list | None = None,
        def_availability: float | list | None = None,
        p_pv_plants: pd.DataFrame | None = None,
        pv_plant_inverters: list | None = None,
        battery_discharge_availability: float | list | None = None,
        soc_floor: list | None = None,
        first_time_step_effective_time: str | None = None,
        first_time_step_elapsed_import: float | None = None,
        def_previous_power: list | None = None,
        def_previous_power_valid: list | None = None,
    ) -> pd.DataFrame:
        self._set_shortened_step(
            data_opt,
            first_time_step_effective_time,
            first_time_step_elapsed_import,
            {
                "soc_floor": soc_floor,
                "soc_target": soc_target,
                "def_availability": def_availability,
                "battery_availability": battery_availability,
                "battery_discharge_availability": battery_discharge_availability,
            },
        )
        _build_start_perf = time.perf_counter() if stage_times is not None else 0.0
        # The coordinator calls this solver with per-participant runtime lists;
        # ordinary command-line solves already normalize these into optim_conf.
        if def_previous_power is not None:
            self.optim_conf["def_previous_power"] = def_previous_power
        if def_previous_power_valid is not None:
            self.optim_conf["def_previous_power_valid"] = def_previous_power_valid
        elif def_previous_power is not None:
            values = (
                list(def_previous_power)
                if isinstance(def_previous_power, list | tuple | np.ndarray)
                else [def_previous_power]
            )
            self.optim_conf["def_previous_power_valid"] = [value is not None for value in values]
        # Opt-in coordinator backend (emhass.coordinator): the devices are planned as separate
        # participants. None means it cannot plan this configuration, so cvxpy runs below.
        backend = self.optim_conf.get("optimization_backend", "cvxpy")
        fallback_reason = None
        tax_config = self.optim_conf.get("energy_tax_correction")
        if tax_config is not None and backend not in (None, "cvxpy"):
            raise utils.RuntimeParamError("energy_tax_correction requires the cvxpy backend")
        # The house's own load, for what heats it (thermal internal gains):
        # what remote solvers draw or supply is not heat in this house
        p_load_gains = p_load
        p_pv_results = None  # the house's own PV, when the plan's PV counts more
        if backend not in (None, "cvxpy"):
            inputs = {
                k: v
                for k, v in locals().items()
                if k
                not in (
                    "self",
                    "_build_start_perf",
                    "backend",
                    "fallback_reason",
                    "p_load_gains",
                    "p_pv_results",
                    "first_time_step_effective_time",
                    "first_time_step_elapsed_import",
                )
            }
            res, fallback_reason = _coordinated_plan(self, **inputs)
            if res is not None:
                return _with_backend(res, backend, None)
            _warn_unheld_limits(self)
            committed = _remotes_running_w(self)
            if committed is not None:
                # Remotes run their parts already: what they draw is load here,
                # and what they supply meets the house's load. Load stays a
                # physical power, >= 0 W: what they supply beyond the house's
                # load flows to the grid unplanned, which the log says.
                p_load, surplus_w = _net_of_remotes(p_load, committed)
                self.logger.warning(
                    "optimization_backend: the default solver plans around the power of the "
                    "remote solvers already running their plans (counted in the load)"
                )
                if np.any(surplus_w > 0.0) and self._surplus_is_generation(p_pv):
                    # What they supply beyond the house's load meets its other
                    # loads, or goes to the grid, as PV does here: counted as
                    # generation, exactly so with one inverter that is not
                    # hybrid, no curtailment and PV not all sold - up to what
                    # the grid can take beside the house's own PV, since the
                    # export limit is hard and none of it can be curtailed
                    # the same per-slot limit the export constraint holds
                    to_grid = self._prepare_power_limit_array(
                        self.plant_conf.get("maximum_power_to_grid", 9000),
                        "maximum_power_to_grid",
                        len(surplus_w),
                    )
                    own_export = np.maximum(
                        np.asarray(p_pv, dtype=float) - np.asarray(p_load, dtype=float), 0.0
                    )
                    planned = np.minimum(surplus_w, np.maximum(to_grid - own_export, 0.0))
                    p_pv_results = p_pv
                    p_pv = _plus(p_pv, planned)
                    surplus_w = surplus_w - planned
                    self.logger.info(
                        "optimization_backend: the remote solvers' supply beyond the house's "
                        "load is planned as generation"
                    )
                if np.any(surplus_w > 1e-6):
                    self.logger.warning(
                        "optimization_backend: the remote solvers supply more than the house "
                        f"draws in {int(np.sum(surplus_w > 1e-6))} slots; that surplus "
                        f"({float(np.max(surplus_w)):.0f} W at most) goes to the grid, beyond "
                        "what the default solver plans (it is planned as generation only with one "
                        "inverter that is not hybrid, no curtailment and set_total_pv_sell off, "
                        "and within the export limit)"
                    )
        # Shared thermal tanks bake forecast-dependent physics into constraints as constants.
        # Rebuild problem when forecast inputs change to ensure fresh forecasts are applied.
        if self.optim_conf.get("shared_thermal_tanks"):
            fp_parts = []
            if "outdoor_temperature_forecast" in data_opt.columns:
                fp_parts.append(data_opt["outdoor_temperature_forecast"].to_numpy().tobytes())
            if "ghi" in data_opt.columns:
                fp_parts.append(data_opt["ghi"].to_numpy().tobytes())
            # the load the tanks' internal gains bake in: the house's own
            if p_load_gains is not None:
                fp_parts.append(np.asarray(p_load_gains).tobytes())
            current_fp = hash(tuple(fp_parts))
            if getattr(self, "_shared_tank_fp", None) != current_fp:
                if getattr(self, "_shared_tank_fp", None) is not None:
                    self.prob = None
                self._shared_tank_fp = current_fp
        # Dynamic Resizing
        # If the input data length differs from the initialized N, we must rebuild the problem.
        current_n = len(data_opt)
        if current_n != self.num_timesteps:
            self.logger.info(
                f"Resizing optimization problem from {self.num_timesteps} to {current_n} timesteps."
            )
            self.num_timesteps = current_n

            # Re-initialize Parameters with new shape
            self.param_pv_forecast = cp.Parameter(current_n, name="pv_forecast")
            self.param_load_forecast = cp.Parameter(current_n, name="load_forecast")
            self.param_load_cost = cp.Parameter(current_n, name="load_cost")
            self.param_load_cost_pos = cp.Parameter(current_n, nonneg=True, name="load_cost_pos")
            self.param_export_ceiling = cp.Parameter(current_n, nonneg=True, name="export_ceiling")
            self.param_battery_first_import_floor = cp.Parameter(
                current_n, nonneg=True, name="battery_first_import_floor"
            )
            if self.n_inv > 1:
                self.param_spill_price = cp.Parameter(current_n, nonneg=True, name="spill_price")
            self.param_active_loss_price = cp.Parameter(
                current_n, nonneg=True, name="active_loss_price"
            )
            self.param_prod_price = cp.Parameter(current_n, name="prod_price")
            self._init_pv_inverter_params()
            self.param_cost_per_load = [
                cp.Parameter(current_n, name=f"cost_per_load_{k}")
                for k in range(self.optim_conf.get("number_of_deferrable_loads", 0))
            ]

            # Re-initialize SOC recovery parameters with the new horizon
            self._init_soc_recovery_params()

            # Re-initialize the intermediate SOC target mask with the new horizon (#553)
            self._init_soc_target_params()

            # Re-initialize the soft SoC floor with the new horizon (#1348)
            self._init_soc_floor_params()

            # Re-initialize the per-battery availability ceilings with the new horizon
            self._init_battery_availability_params()

            # Re-initialize the capacity-charge window mask with the new horizon
            # (issue #623, Phase 3) - it is a vector param, so unlike the scalar
            # current_period_peak below it MUST be re-created on resize. The
            # multi-component (Part B) analogue rebuilds every component's own
            # vector window (and interval matrices), the scalar per-component
            # incumbents persisting like the K=1 scalar.
            if not self._capacity_multi:
                self._init_capacity_window_param()

                # K_max depends on num_timesteps, so re-create on resize too -
                # only when the N > 1 aggregation path is active (see __init__).
                if self._capacity_interval_aggregation_active:
                    self._init_capacity_interval_params()
            else:
                self._init_capacity_multi_shape_params()

            # NOTE: the incumbent-peak Parameter(s) (issue #623, Phase 2) -
            # param_current_period_peak at K=1, param_current_period_peak_k[k]
            # at K>N - are SCALAR cp.Parameters, horizon-independent, so they are
            # intentionally NOT re-created on resize (unlike the soc_target
            # vector floor above). _initialize_decision_variables (re-called
            # below) re-appends the floor constraint against the same
            # persistent scalar parameter(s).

            # Re-initialize deferrable load parameters (window masks and energy constraints)
            self._init_deferrable_load_params()

            # Re-initialize Variables & Constraints
            self.vars, self.constraints = self._initialize_decision_variables()

            # Force problem rebuild
            self.prob = None

        # Data Validation & Defaults (#610: per-battery lists, k in
        # range(self.n_batt); a bare scalar/None argument broadcasts to every
        # battery via _normalize_soc_arg, so at n_batt==1 this is exactly
        # today's single-battery cross-fallback logic applied to a 1-element
        # list).
        batt_conf = self._battery_conf_as_lists() if self.optim_conf["set_use_battery"] else None
        if self.optim_conf["set_use_battery"]:
            soc_init_list = self._normalize_soc_arg(soc_init)
            soc_final_list = self._normalize_soc_arg(soc_final)
            target_list = batt_conf["soc_target"]
            for k in range(self.n_batt):
                if soc_init_list[k] is None:
                    if soc_final_list[k] is not None:
                        soc_init_list[k] = soc_final_list[k]
                    else:
                        soc_init_list[k] = target_list[k]
                if soc_final_list[k] is None:
                    if soc_init_list[k] is not None:
                        soc_final_list[k] = soc_init_list[k]
                    else:
                        soc_final_list[k] = target_list[k]
            self.logger.debug(
                f"Battery usage enabled. Initial SOC: {soc_init_list}, Final SOC: {soc_final_list}"
            )
        else:
            soc_init_list = None
            soc_final_list = None

        # Per-battery availability (EV / V2G). Resolved first because the SOC
        # target below defaults its timestep to the last connected step.
        n_steps = self.num_timesteps
        avail_list = None
        dis_avail_list = None
        if self.optim_conf["set_use_battery"]:
            avail_list = self._normalize_battery_availability(battery_availability, n_steps)
            # Discharge-only cap (#1348), same shapes and validation as
            # battery_availability; it scales the discharge ceiling alone.
            if battery_discharge_availability is not None:
                dis_avail_list = self._normalize_availability(
                    battery_discharge_availability,
                    n_steps,
                    self.n_batt,
                    "battery_discharge_availability",
                    "number_of_batteries",
                )
            energy_max_list = self._normalize_soc_arg(
                battery_discharge_energy_max, "battery_discharge_energy_max"
            )
            for k in range(self.n_batt):
                chg_k = float(batt_conf["charge_power_max"][k])
                dis_k = float(batt_conf["discharge_power_max"][k])
                dis_scale = avail_list[k]
                if dis_avail_list is not None:
                    dis_scale = dis_scale * dis_avail_list[k]
                self.param_batt_charge_ceiling[k].value = avail_list[k] * chg_k
                self.param_batt_discharge_ceiling[k].value = dis_scale * dis_k
                # Stored energy a full-power discharge takes: the budget is battery side.
                eff_dis_k = float(batt_conf["eff_dis"][k])
                unreachable = dis_k * self.time_step * n_steps / eff_dis_k + 1.0
                if energy_max_list[k] is None:
                    self.param_batt_discharge_energy_max[k].value = unreachable
                    continue
                try:
                    budget_k = float(energy_max_list[k])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"battery_discharge_energy_max[{k}] must be a number (Wh) or "
                        f"null, got {energy_max_list[k]!r}"
                    ) from exc
                if not budget_k >= 0.0:
                    raise ValueError(
                        f"battery_discharge_energy_max[{k}] must be >= 0 Wh, got {budget_k}"
                    )
                self.param_batt_discharge_energy_max[k].value = min(budget_k, unreachable)

        # Optional intermediate SOC target (issue #553).
        # Reset the floor on EVERY call so a target from a previous run is
        # cleared (the constraint is then a no-op). When a target is requested,
        # clamp it to the configured SOC bounds and build the floor vector
        # numerically (target energy at the requested horizon timestep, 0.0
        # elsewhere). The np multiply happens here at set-time, so the problem
        # stays DPP / warm-start safe.
        #
        # soc_target and soc_target_timestep accept a bare value (broadcast to
        # every battery, the #553 behaviour) or one entry per battery; a None
        # entry means no target for that battery.
        for k in range(self.n_batt):
            self.param_soc_target_floor[k].value = np.zeros(self.num_timesteps)
        if self.optim_conf["set_use_battery"] and soc_target is not None:
            target_list = self._normalize_soc_arg(soc_target, "soc_target")
            timestep_list = self._normalize_soc_arg(soc_target_timestep, "soc_target_timestep")
            for k in range(self.n_batt):
                if target_list[k] is None:
                    continue
                soc_target_raw = float(target_list[k])
                soc_min_k = batt_conf["soc_min"][k]
                soc_max_k = batt_conf["soc_max"][k]
                soc_target_clamped = min(max(soc_target_raw, soc_min_k), soc_max_k)
                avail_k = avail_list[k]
                connected = np.flatnonzero(avail_k > 0)
                if connected.size == 0:
                    self.logger.warning(
                        f"Battery {k}: soc_target={soc_target_raw} ignored, the battery "
                        "is not available at any timestep of the horizon."
                    )
                    continue
                if timestep_list[k] is None:
                    k_target = int(connected[-1])
                else:
                    k_target = min(max(int(float(timestep_list[k])), 0), self.num_timesteps - 1)
                # Observability: warn (do not change the constraint) when the request
                # was out of range or appears unreachable in time given charge power.
                if soc_target_raw < soc_min_k or soc_target_raw > soc_max_k:
                    self.logger.warning(
                        f"Battery {k}: passed soc_target={soc_target_raw} is outside "
                        f"[{soc_min_k}, {soc_max_k}], clamping to soc_target={soc_target_clamped}"
                    )
                cap_k = batt_conf["cap"][k]
                # Steps 0..k_target all count: the SoC at k_target includes that
                # step's own charge. The charge efficiency does not cancel, see
                # _max_charge_reach_wh.
                reach = (
                    self._max_charge_reach_wh(
                        k, batt_conf, avail_k, k_target + 1, soc_init_list[k] * cap_k
                    )
                    / cap_k
                )
                if soc_target_clamped > reach + 1e-6:
                    self.logger.warning(
                        f"Battery {k}: intermediate soc_target={soc_target_clamped} may be "
                        f"unreachable by timestep {k_target}: from "
                        f"soc_init={soc_init_list[k]} the maximum reachable SoC is "
                        f"~{reach:.3f} given battery_charge_power_max, "
                        "battery_charge_efficiency, battery_availability and "
                        "battery_charge_power_derating; the optimization may be infeasible."
                    )
                floor = np.zeros(self.num_timesteps)
                floor[k_target] = soc_target_clamped * cap_k
                self.param_soc_target_floor[k].value = floor
                # After departure the SOC is frozen, so the end-of-horizon SOC
                # IS the departure SOC: a lower soc_final only adds a constant
                # terminal penalty and hides the intent. Point the caller at it.
                if avail_k[-1] == 0 and soc_final_list[k] < soc_target_clamped - 1e-6:
                    self.logger.warning(
                        f"Battery {k}: soc_final={soc_final_list[k]} is below the departure "
                        f"soc_target={soc_target_clamped}; pass soc_final equal to the "
                        "target for a battery that leaves inside the horizon."
                    )
                self.logger.debug(
                    f"Battery {k}: intermediate SOC target enabled: SoC >= "
                    f"{soc_target_clamped} by timestep {k_target} (requested "
                    f"soc_target={target_list[k]}, soc_target_timestep={timestep_list[k]})."
                )

        # Optional soft per-step SoC floor (#1348). Reset on every call so a floor
        # from a previous run is cleared. Which batteries have a floor is part of the
        # problem's structure (a shortfall Variable, a constraint and an objective term
        # each), so the cached problem is rebuilt when that changes; the floor values
        # and their price are Parameter values.
        soc_floor_present = [False] * self.n_batt
        for k in range(self.n_batt):
            self.param_soc_floor[k].value = np.zeros(self.num_timesteps)
        if self.optim_conf["set_use_battery"] and soc_floor is not None:
            floor_list = self._soc_floor_energy(
                soc_floor, n_steps, batt_conf, soc_init_list, avail_list
            )
            for k, floor_k in enumerate(floor_list):
                if floor_k is not None:
                    self.param_soc_floor[k].value = floor_k
                    soc_floor_present[k] = True
        soc_floor_present = tuple(soc_floor_present)
        if soc_floor_present != self._soc_floor_built:
            self.prob = None

        # Capacity / demand charge runtime inputs: the already-incurred
        # incumbent peak (issue #623 Phase 2), the tariff demand-window mask
        # (Phase 3) and the MPC consideration weight (#1092). All are reset on
        # EVERY call so nothing leaks from a previous MPC tick, and none of this
        # touches the OptimizationCache - it is all cp.Parameter value updates
        # on the warm-started problem. For the default K=1 charge each arg is a
        # scalar / one vector validated inline here; for the multi-component
        # charge (issue #540 Part B) each is a list of exactly
        # n_capacity_components independent entries validated per component in
        # _apply_capacity_multi_runtime.
        if not self._capacity_multi:
            feature_on = self._get_capacity_cost_per_kw() > 0

            # Incumbent peak floor (W). Fails open to 0.0 (no floor) on a
            # non-numeric / non-finite / negative value, with a warning.
            if feature_on and current_period_peak is not None:
                self.param_current_period_peak.value = self._coerce_capacity_peak_floor(
                    current_period_peak
                )
            else:
                self.param_current_period_peak.value = 0.0

            # Demand-window mask and MPC consideration weight. Each fails open
            # to all-ones (its own no-op) on an invalid / too-short vector.
            window_mask = np.ones(self.num_timesteps)
            if feature_on and capacity_charge_window is not None:
                window_mask = self._coerce_capacity_mask(
                    capacity_charge_window,
                    "capacity_charge_window",
                    "full-horizon peak pricing",
                    debug_label="demand-window mask",
                )
            consideration_mask = np.ones(self.num_timesteps)
            if feature_on and capacity_charge_consideration is not None:
                consideration_mask = self._coerce_capacity_mask(
                    capacity_charge_consideration,
                    "capacity_charge_consideration",
                    "full consideration of every tariff-eligible timestep",
                    debug_label="MPC consideration",
                )
            # Eligibility x consideration composed as a NumPy product BEFORE
            # assignment to the single param_capacity_window: a Parameter x
            # Parameter product in the epigraph is NOT DPP under cvxpy and would
            # recanonicalise on every solve instead of reusing the warm-started
            # problem (Les, #540). All-ones => #1066/#1079 behaviour unchanged.
            self.param_capacity_window.value = window_mask * consideration_mask

            # Tariff measurement-interval aggregation (#540). Only built when
            # N > 1 is active; otherwise this machinery doesn't exist on the
            # instance at all and the history is never inspected.
            if self._capacity_interval_aggregation_active:
                interval_matrix, realised_contribution = self._build_capacity_interval_arrays(
                    window_mask, capacity_charge_current_interval_history, consideration_mask
                )
                self.param_capacity_interval_matrix.value = interval_matrix
                self.param_capacity_realised_contribution.value = realised_contribution
        else:
            self._apply_capacity_multi_runtime(
                current_period_peak,
                capacity_charge_window,
                capacity_charge_consideration,
                capacity_charge_current_interval_history,
            )

        # Pad deferrable load lists
        if def_total_timestep is not None:
            if def_total_hours is None:
                def_total_hours = self.optim_conf["operating_hours_of_each_deferrable_load"]
            def_total_hours = [0 if x != 0 else x for x in def_total_hours]
        elif def_total_hours is None:
            def_total_hours = self.optim_conf["operating_hours_of_each_deferrable_load"]

        if def_start_timestep is None:
            def_start_timestep = self.optim_conf["start_timesteps_of_each_deferrable_load"]
        if def_end_timestep is None:
            def_end_timestep = self.optim_conf["end_timesteps_of_each_deferrable_load"]

        if def_init_temp is None:
            def_init_temp = [None] * self.optim_conf["number_of_deferrable_loads"]

        num_deferrable_loads = self.optim_conf["number_of_deferrable_loads"]

        # Ensure min_power_of_deferrable_loads is available
        if min_power_of_deferrable_loads is None:
            min_power_of_deferrable_loads = self.optim_conf.get(
                "minimum_power_of_deferrable_loads", [0] * num_deferrable_loads
            )

        def pad_list(input_list, target_len, fill=0):
            if input_list is None:
                return [fill] * target_len
            return input_list + [fill] * (target_len - len(input_list))

        min_power_of_deferrable_loads = pad_list(
            min_power_of_deferrable_loads, num_deferrable_loads
        )
        # The per-call values the constraints are built with (read by
        # _warn_capped_level_below_min_power).
        self._min_power_of_deferrable_loads = list(min_power_of_deferrable_loads)
        # The on-state overhead each load's energy target leaves out (#1254). It
        # depends on this call's minimum powers, and the energy rows bake it in, so a
        # cached problem built with other values is rebuilt. For a load with an
        # overhead the minimum power is part of the key too: its min-power row is a
        # build-time constant, and it is what keeps every ON step above the overhead.
        self._deferrable_overhead = self._resolve_deferrable_overheads(
            num_deferrable_loads, self._min_power_of_deferrable_loads
        )
        self._deferrable_overhead_key = tuple(
            (overhead, float(self._min_power_of_deferrable_loads[k])) if overhead > 0 else 0.0
            for k, overhead in enumerate(self._deferrable_overhead)
        )
        built_overhead = self._deferrable_overhead_built
        if built_overhead is None:
            # A problem not built here yet has no overhead in it
            built_overhead = (0.0,) * num_deferrable_loads
        # Dropped just before the build, not here, so the rest of this call's
        # cache-hit refresh (thermal start temperatures, inertia state) still runs
        # on the Parameters the rebuild reuses.
        overhead_rebuild = self._deferrable_overhead_key != built_overhead
        def_total_hours = pad_list(def_total_hours, num_deferrable_loads)
        def_start_timestep = pad_list(def_start_timestep, num_deferrable_loads)
        def_end_timestep = pad_list(def_end_timestep, num_deferrable_loads)
        # Normalize any None elements to 0 (treat as "no time restriction").
        # params.pkl can be corrupted by partial set-config calls that produce
        # [None, 0] instead of [0, 0], causing TypeError in validate_def_timewindow.
        def_start_timestep = [s if s is not None else 0 for s in def_start_timestep]
        def_end_timestep = [e if e is not None else 0 for e in def_end_timestep]
        def_avail_list = None
        if def_availability is not None:
            def_avail_list = self._normalize_availability(
                def_availability,
                self.num_timesteps,
                num_deferrable_loads,
                "def_availability",
                "number_of_deferrable_loads",
            )

        # These runtime states are also needed by the pre-solve recovery check
        # when it builds the placements of a currently running sequence load.
        self._update_def_current_state_params(num_deferrable_loads)
        self._update_def_current_power_params(num_deferrable_loads)
        self._update_def_current_operating_timesteps_params(num_deferrable_loads)
        self._update_def_previous_power_params(num_deferrable_loads)

        # Above one inverter each inverter gets its own PV series, and the aggregate
        # the rest of this method uses is rebuilt from them (#1150).
        if self.n_inv > 1:
            pv_inv, p_pv = self._assemble_inverter_pv(p_pv, p_pv_plants, pv_plant_inverters)
            clipped = self._clip_pv_only_inverters(pv_inv)
            if any(a is not b for a, b in zip(clipped, pv_inv, strict=True)):
                pv_inv = clipped
                p_pv = sum(series for series in pv_inv if series is not None)
            for i, series in enumerate(pv_inv):
                if series is not None:
                    self.param_pv_inv[i].value = series

        # Parameter Updates
        self.param_pv_forecast.value = p_pv
        self.param_load_forecast.value = p_load
        self.param_load_cost.value = unit_load_cost
        self.param_load_cost_pos.value = np.maximum(np.asarray(unit_load_cost, dtype=float), 0.0)
        if self.n_inv > 1:
            # The AC the PV of each inverter can deliver, not the raw DC (#1150).
            self.param_export_ceiling.value = np.maximum(
                self._inverter_pv_ac_output(pv_inv) - np.asarray(p_load, dtype=float), 0.0
            )
        else:
            self.param_export_ceiling.value = np.maximum(
                np.asarray(p_pv, dtype=float) - np.asarray(p_load, dtype=float), 0.0
            )
        # Price the terminal-SoC miss well above the dearest import slot so the target is
        # never traded away for energy cost; the 0.001 converts the Wh slacks to kWh. The
        # floor keeps the penalty meaningful when every tariff is zero or negative.
        # Under self-consumption grid import costs SELF_CONSUMPTION_BIGM times the tariff,
        # so the miss is scaled by the same factor to stay above the import it would save.
        penalty_scale = SELF_CONSUMPTION_BIGM if self.costfun == "self-consumption" else 1.0
        # The tariff these terminal-SoC coefficients scale with: the one given,
        # unless a caller pins them to another (the coordinated backend, whose
        # queries change the price but must not change the battery's objective).
        soc_tariff = getattr(self, "soc_final_reference_tariff", None)
        soc_tariff = unit_load_cost if soc_tariff is None else soc_tariff
        self.param_soc_final_penalty.value = (
            0.001
            * SOC_FINAL_DEVIATION_PENALTY_FACTOR
            * penalty_scale
            * max(float(np.max(np.maximum(np.asarray(soc_tariff, dtype=float), 0.0))), 1e-3)
        )
        # If soc_final_reward_factor is defined, missing the final SOC
        # with more energy is rewarded by the purchase cost of the
        # excess final energy multiplied by the reward factor. If not
        # defined, the same penalty applies.
        reward_factor = self.optim_conf.get("battery_soc_final_reward_factor", 0.0)
        if reward_factor > 0.0:
            self.param_soc_final_reward.value = (
                0.001 * reward_factor * float(np.asarray(soc_tariff, dtype=float)[-1])
            )
        else:
            self.param_soc_final_reward.value = (
                -0.001
                * SOC_FINAL_DEVIATION_PENALTY_FACTOR
                * max(float(np.max(np.maximum(np.asarray(soc_tariff, dtype=float), 0.0))), 1e-3)
            )
        # Price of a Wh-step under the soc_floor (#1348): above the largest import
        # or export price by size, since a reserve can be traded for selling, for
        # not buying, or for room to soak up a paid (negative) import. Same scaling
        # and 1e-3 floor as the soc_final penalty above.
        self_discharge_floor_active = batt_conf is not None and any(
            batt_conf["self_discharge_power"]
        )
        if any(soc_floor_present) or self_discharge_floor_active:
            self.param_soc_floor_penalty.value = (
                0.001
                * SOC_FLOOR_SHORTFALL_PENALTY_FACTOR
                * penalty_scale
                * max(
                    float(np.max(np.abs(np.asarray(unit_load_cost, dtype=float)))),
                    float(np.max(np.abs(np.asarray(unit_prod_price, dtype=float)))),
                    1e-3,
                )
            )
        self.param_prod_price.value = unit_prod_price
        # Price of spilled PV and of battery_active_power_loss.
        # Spill only competes with a negative price, so in each step the base is the
        # size of that step's more negative price (see SPILL_PRICE_FACTOR), each taken
        # as the objective weighs it: under self-consumption import is scaled by the
        # big-M and export is not, and the cost objective has no export term, so a
        # negative export price does not count there. The floor is a tie-break and is
        # not scaled: scaled, it would price spill far above the battery weights on
        # every self-consumption clipping day. With set_total_pv_sell, profit and cost
        # charge the load at the tariff and never price grid import, so a negative
        # import price does not count either. The inverter stress rate is a plain cost
        # and is added unscaled.
        n_steps = len(unit_load_cost)
        if self.costfun in ("profit", "cost") and self.optim_conf["set_total_pv_sell"]:
            import_neg = np.zeros(n_steps)
        else:
            import_neg = -np.asarray(unit_load_cost, dtype=float) * penalty_scale
        if self.costfun == "cost":
            export_neg = np.zeros(n_steps)
        else:
            export_neg = -np.asarray(unit_prod_price, dtype=float)
        negative = np.maximum.reduce([import_neg, export_neg, np.full(n_steps, SPILL_PRICE_FLOOR)])
        self.param_active_loss_price.value = (
            SPILL_PRICE_FACTOR * negative / self._active_loss_min_efficiency()
        )
        if self.n_inv > 1:
            self.param_spill_price.value = SPILL_PRICE_FACTOR * negative + self._spill_stress_rate()

        # Per-load cost forecast overrides. Default each load's per-timestep cost
        # to the shared electricity tariff (no-op adjustment in the objective). If
        # the user provides `cost_forecast_per_deferrable_load`, slot the override
        # array into the corresponding parameter.
        cost_per_load_overrides = self.optim_conf.get("cost_forecast_per_deferrable_load", None)
        if cost_per_load_overrides is not None and not isinstance(
            cost_per_load_overrides, (list | tuple)
        ):
            self.logger.warning(
                "cost_forecast_per_deferrable_load is set but is %s, not a list (value: %r). "
                "Treating as 'no override' for all loads. Use JSON null or an array of "
                'per-load arrays (not the string "null").',
                type(cost_per_load_overrides).__name__,
                cost_per_load_overrides,
            )
            cost_per_load_overrides = None
        for k, param in enumerate(self.param_cost_per_load):
            override = (
                cost_per_load_overrides[k]
                if cost_per_load_overrides is not None and k < len(cost_per_load_overrides)
                else None
            )
            if override is None:
                param.value = np.asarray(unit_load_cost, dtype=float)
            elif not isinstance(override, (list | tuple)):
                self.logger.warning(
                    "cost_forecast_per_deferrable_load[%d] is %s (value: %r), expected list. "
                    "Falling back to shared tariff for this load.",
                    k,
                    type(override).__name__,
                    override,
                )
                param.value = np.asarray(unit_load_cost, dtype=float)
            else:
                override_arr = np.asarray(override, dtype=float)
                if len(override_arr) < self.num_timesteps:
                    # Pad with the global cost so missing tail timesteps don't
                    # accidentally apply a zero-cost override.
                    pad_len = self.num_timesteps - len(override_arr)
                    pad_tail = np.asarray(unit_load_cost, dtype=float)[len(override_arr) :]
                    if len(pad_tail) != pad_len:
                        pad_tail = np.full(pad_len, float(unit_load_cost[-1]))
                    override_arr = np.concatenate([override_arr, pad_tail])
                else:
                    override_arr = override_arr[: self.num_timesteps]
                param.value = override_arr

        if self.optim_conf["set_use_battery"]:
            # #610: per battery k, mirroring the pre-#610 single-battery
            # assignments below exactly (at n_batt==1 this loop runs once with
            # k==0, byte-identical values).
            for k in range(self.n_batt):
                self.param_soc_init[k].value = soc_init_list[k]
                self.param_soc_final[k].value = soc_final_list[k]
                self.param_battery_charge_power_max[k].value = float(
                    batt_conf["charge_power_max"][k]
                )
                self.param_battery_discharge_power_max[k].value = float(
                    batt_conf["discharge_power_max"][k]
                )
                low_gap_wh = max(
                    0.0,
                    (batt_conf["soc_min"][k] - soc_init_list[k]) * batt_conf["cap"][k],
                )
                high_gap_wh = max(
                    0.0,
                    (soc_init_list[k] - batt_conf["soc_max"][k]) * batt_conf["cap"][k],
                )
                self.param_soc_low_gap[k].value = low_gap_wh
                self.param_soc_high_gap[k].value = high_gap_wh
                self.param_soc_low_required[k].value = 1.0 if low_gap_wh > 0 else 0.0
                self.param_soc_high_required[k].value = 1.0 if high_gap_wh > 0 else 0.0
                # A partly available battery (EV) can only recover into its SOC
                # band while connected, and a discharge budget caps how far it
                # can come down. When the gap exceeds what the window or the
                # budget allows, leave it outside the band instead of going
                # infeasible.
                if avail_list is not None and (
                    np.any(avail_list[k] < 1)
                    or (dis_avail_list is not None and np.any(dis_avail_list[k] < 1))
                    or energy_max_list[k] is not None
                ):
                    start_wh = soc_init_list[k] * batt_conf["cap"][k]
                    chg_reach = (
                        self._max_charge_reach_wh(
                            k, batt_conf, avail_list[k], self.num_timesteps, start_wh
                        )
                        - start_wh
                    )
                    dis_reach = float(np.sum(self.param_batt_discharge_ceiling[k].value))
                    dis_reach *= self.time_step
                    if self._shortened_hours is not None:
                        dis_reach = float(
                            np.sum(self.param_batt_discharge_ceiling[k].value * self._step_hours())
                        )
                    # Terminal power to stored energy, the side the gap and budget are on.
                    dis_reach /= float(batt_conf["eff_dis"][k])
                    dis_reach = min(
                        dis_reach,
                        float(self.param_batt_discharge_energy_max[k].value),
                    )
                    if low_gap_wh > chg_reach + 1e-6:
                        self.logger.warning(
                            f"Battery {k}: soc_init={soc_init_list[k]} is below soc_min and "
                            "cannot recover inside its availability window; the minimum "
                            "SOC is not enforced for it in this run."
                        )
                        self.param_soc_low_required[k].value = 0.0
                    if high_gap_wh > dis_reach + 1e-6:
                        self.logger.warning(
                            f"Battery {k}: soc_init={soc_init_list[k]} is above soc_max and "
                            "cannot recover inside its availability window or discharge "
                            "budget; the maximum SOC is not enforced for it in this run."
                        )
                        self.param_soc_high_required[k].value = 0.0

        # Batteries whose recovery feasibility cannot be represented by the
        # auxiliary load model keep their hard SOC requirement for the main solve.
        # If that solve is infeasible, retry once with only these floors relaxed.
        soc_low_unverified_batteries = []

        # With grid charging disabled, recovery requirements share PV across
        # batteries and their availability windows. The allocation check uses the
        # same per-battery input-side limits as the solver and relaxes only the
        # batteries with a real recovery shortfall.
        if self.optim_conf.get("set_nocharge_from_grid", False):
            low_batteries = [
                k for k in range(self.n_batt) if self.param_soc_low_required[k].value > 0.0
            ]
            if low_batteries:
                pv_power = np.maximum(np.asarray(self.param_pv_forecast.value, dtype=float), 0.0)
                battery_charge_power_limits = None
                battery_charge_group_limits = None
                shared_inverter_paths = None
                if self.n_inv > 1:
                    (
                        pv_power,
                        battery_charge_power_limits,
                        battery_charge_group_limits,
                        shared_inverter_paths,
                    ) = self._multi_inverter_pv_recovery_power(pv_inv, low_batteries)
                low_gaps = {k: float(self.param_soc_low_gap[k].value) for k in low_batteries}
                individually_reachable = []
                for k in low_batteries:
                    avail_k = (
                        avail_list[k]
                        if avail_list is not None
                        else np.ones(self.num_timesteps, dtype=float)
                    )
                    start_wh = soc_init_list[k] * batt_conf["cap"][k]
                    solar_power = pv_power
                    if battery_charge_power_limits is not None:
                        solar_power = np.minimum(pv_power, battery_charge_power_limits[k])
                    charge_reach_wh = (
                        self._max_charge_reach_wh(
                            k,
                            batt_conf,
                            avail_k,
                            self.num_timesteps,
                            start_wh,
                            solar_power=solar_power,
                        )
                        - start_wh
                    )
                    if low_gaps[k] > charge_reach_wh + 1e-6:
                        self.logger.warning(
                            f"Battery {k}: soc_init={soc_init_list[k]} is below soc_min and "
                            "cannot recover using the available PV forecast within its "
                            "charge limits; the minimum SOC is not enforced for it in "
                            "this run."
                        )
                        self.param_soc_low_required[k].value = 0.0
                    else:
                        individually_reachable.append(k)

                sequence_load_options = self._no_grid_sequence_load_options(
                    def_start_timestep, def_end_timestep, def_avail_list
                )
                scalar_load_requirements = self._no_grid_scalar_load_requirements(
                    def_total_hours,
                    def_total_timestep,
                    def_start_timestep,
                    def_end_timestep,
                    def_avail_list,
                )
                # The joint estimate assumes equal steps: leave a shortened plan's floors to
                # the main solver, which relaxes them only if they prove infeasible. The same
                # goes for battery_active_power_loss, which the estimate does not model.
                has_active_loss = any(loss > 0 for loss in batt_conf["active_power_loss"])
                if (
                    scalar_load_requirements is None
                    or self._shortened_hours is not None
                    or has_active_loss
                ):
                    soc_low_unverified_batteries.extend(individually_reachable)
                    for k in individually_reachable:
                        if self._shortened_hours is not None:
                            self.logger.warning(
                                f"Battery {k}: the PV recovery estimate assumes equal step "
                                "durations; the main optimizer will check recovery feasibility."
                            )
                        elif has_active_loss:
                            self.logger.warning(
                                f"Battery {k}: the PV recovery estimate does not model "
                                "battery_active_power_loss; the main optimizer will check "
                                "recovery feasibility."
                            )
                        else:
                            self.logger.warning(
                                f"Battery {k}: a load has constraints not represented by the PV "
                                "recovery estimate; the "
                                "main optimizer will check recovery feasibility."
                            )
                else:
                    shortfalls = (
                        self._joint_pv_recovery_shortfalls(
                            individually_reachable,
                            low_gaps,
                            batt_conf,
                            soc_init_list,
                            pv_power,
                            sequence_load_options,
                            battery_charge_power_limits,
                            battery_charge_group_limits,
                            shared_inverter_paths,
                            scalar_load_requirements,
                        )
                        if individually_reachable
                        else np.asarray([], dtype=float)
                    )
                    if shortfalls is None:
                        soc_low_unverified_batteries.extend(individually_reachable)
                        for k in individually_reachable:
                            self.logger.warning(
                                f"Battery {k}: PV recovery feasibility could not be verified; "
                                "the main optimizer will check recovery feasibility."
                            )
                    else:
                        for k, shortfall in zip(individually_reachable, shortfalls, strict=True):
                            # HiGHS may leave a sub-centi-Wh residual around binary
                            # recovery transitions; it is below meaningful SOC precision.
                            if shortfall > 1e-2:
                                self.logger.warning(
                                    f"Battery {k}: soc_init={soc_init_list[k]} is below soc_min and "
                                    "cannot recover jointly with the other low-SOC batteries "
                                    "using the available PV forecast; the minimum SOC is not "
                                    "enforced for it in this run."
                                )
                                self.param_soc_low_required[k].value = 0.0

        # Update Window Mask Parameters for Deferrable Loads
        # This allows warm-starting even when time windows change
        n = len(p_pv)
        # Per-load availability (def_availability), validated before any
        # parameter is written; applied after the mask-widening steps below.
        # Track which loads have a configured-but-empty window so we can
        # also deactivate their binary vars and energy constraints below.
        # An empty window means the user's [start, end] is entirely outside
        # [0, n] — emitting binaries / energy constraints for these loads
        # would make the MILP either infeasible (forcing the relaxed-LP
        # fallback) or unnecessarily large.
        window_empty_loads: set[int] = set()
        for k in range(min(num_deferrable_loads, len(self.param_window_masks))):
            # Calculate validated window bounds
            if def_total_timestep and def_total_timestep[k] > 0:
                def_start, def_end, _ = Optimization.validate_def_timewindow(
                    def_start_timestep[k],
                    def_end_timestep[k],
                    ceil(def_total_timestep[k]),
                    n,
                )
            else:
                def_start, def_end, _ = Optimization.validate_def_timewindow(
                    def_start_timestep[k],
                    def_end_timestep[k],
                    ceil(def_total_hours[k] / self.time_step) if def_total_hours[k] > 0 else 0,
                    n,
                )

            # Detect user-configured-but-empty window. We distinguish three
            # cases:
            #   (a) User explicitly configured [start, end] entirely outside
            #       [0, n] — e.g. start=600, end=800, n=576. validate clamps
            #       both to n, so def_end == def_start == n. Treat as empty.
            #   (b) User left start and end at the defaults (typically both 0)
            #       — treat as "no window restriction", mask = all-1.
            #   (c) Valid window inside the horizon — mask = 1 inside, 0 outside.
            raw_start = def_start_timestep[k] if k < len(def_start_timestep) else 0
            raw_end = def_end_timestep[k] if k < len(def_end_timestep) else 0
            user_configured_window = (raw_start > 0 or raw_end > 0) and raw_start <= raw_end
            effective_window_size = max(0, min(n, raw_end) - max(0, raw_start))

            # Build the window mask
            window_mask = np.zeros(n)
            if def_end > def_start:
                # case (c): valid window inside horizon
                window_mask[def_start:def_end] = 1.0
            elif user_configured_window and effective_window_size <= 0:
                # case (a): structurally empty window — load can never operate.
                # Mask stays zero, and remember k so the load-active and energy
                # constraints get deactivated too.
                window_empty_loads.add(k)
                self.logger.info(
                    "Deferrable load %d: configured window [%d, %d] is entirely "
                    "outside the optimization horizon [0, %d]; deactivating "
                    "binary vars and energy constraint for this tick.",
                    k,
                    raw_start,
                    raw_end,
                    n,
                )
            else:
                # case (b): no window configured — allow operation everywhere
                window_mask[:] = 1.0

            self.param_window_masks[k].value = window_mask

        # Update Thermal Parameters for warm-starting
        # This updates all thermal parameters (outdoor_temp, heating_demand, COPs, etc.)
        # On first call, these will be set during constraint building
        # On subsequent calls (cache hit), this ensures parameters reflect new forecasts
        if self.prob is not None and self.param_thermal:
            self.update_thermal_params(self.optim_conf, data_opt, p_load_gains)
            # Refresh heating_demands for result building (stale numpy refs from first call)
            for k, params in self.param_thermal.items():
                if params["type"] == "thermal_battery":
                    self.heating_demands[k] = params["heating_demand"].value

        # Update def_current_state parameters before the per-load loop so that
        # param_def_current_state[k].value is current when the pinning block reads it.
        self._update_def_current_state_params(num_deferrable_loads)
        # Update def_current_on_timesteps so the min-on remainder block (issue #952)
        # has the correct elapsed on-time when it runs in the per-load loop below.
        self._update_def_current_on_timesteps_params(num_deferrable_loads)
        # Update def_current_off_timesteps so the min-off remainder block (#952 follow-on)
        # has the correct elapsed off-time when it runs in the per-load loop below.
        self._update_def_current_off_timesteps_params(num_deferrable_loads)
        # Update def_current_power (issue #605): runs AFTER _update_def_current_state_params
        # so it can bump param_def_current_state to suppress the phantom t=0 startup.
        self._update_def_current_power_params(num_deferrable_loads)
        # Update def_current_operating_timesteps (issue #983): stores the elapsed completed
        # operating timesteps so the per-load loop below can decrement required_timesteps
        # and target_energy accordingly.
        self._update_def_current_operating_timesteps_params(num_deferrable_loads)
        self._update_def_previous_power_params(num_deferrable_loads)

        # Shared-tank members are temperature-driven; used below to exempt them
        # from the operating-timestep deactivation in the param_load_active loop.
        shared_tank_membership = self._load_shared_tank_membership()

        # Loads whose must-run requirement is fully satisfied by the COTS decrement
        # (issue #983): elapsed completed timesteps >= required, so remaining clamps
        # to 0. Such a load MUST be released (treated as a load with no operating
        # requirement) -- otherwise the param_load_active loop keeps it active
        # (has_operating_requirement is True from def_total_hours/timestep) and the
        # single-constant startup constraint forces a phantom extra block. Populated
        # in the decrement branch below; consumed by the param_load_active loop.
        cots_satisfied_loads = set()

        # Update Energy Constraint Parameters for Deferrable Loads
        # These control the Big-M relaxation of energy/timestep constraints
        for k in range(min(num_deferrable_loads, len(self.param_target_energy))):
            # Get nominal power
            nominal_power = self.optim_conf["nominal_power_of_deferrable_loads"][k]
            if isinstance(nominal_power, list):
                nominal_power = max(nominal_power)
            # An on-state overhead (#1254) does not count toward the target, so each
            # full step at nominal power delivers nominal - overhead.
            if k < len(self._deferrable_overhead) and self._deferrable_overhead[k] > 0:
                nominal_power -= self._deferrable_overhead[k]

            # Only a standard semi-continuous load carries a remainder step; every other
            # load keeps the previous ceil / exact-energy behaviour (issue #1105).
            has_remainder = self._has_remainder_step(k, shared_tank_membership)

            # Determine operating requirement: def_total_timestep takes priority over def_total_hours
            # def_total_timestep is specified in number of timesteps
            # def_total_hours is specified in hours
            if def_total_timestep and k < len(def_total_timestep) and def_total_timestep[k] > 0:
                # Use timestep-based specification
                required_timesteps = ceil(def_total_timestep[k])
                # Convert to energy: power * timesteps * time_step (time_step is in hours)
                target_energy = nominal_power * required_timesteps * self.time_step
                constraint_active = True
            elif def_total_hours and k < len(def_total_hours) and def_total_hours[k] > 0:
                # Use hours-based specification
                operating_hours = def_total_hours[k]
                # A load with a remainder step takes a requirement within
                # FRACTIONAL_STEP_RESOLUTION of a whole number of steps as that number.
                required_timesteps = self._required_steps_for_hours(
                    k, operating_hours, shared_tank_membership
                )
                target_energy = nominal_power * operating_hours
                constraint_active = True
            else:
                # No constraint specified
                required_timesteps = 0
                target_energy = 0.0
                constraint_active = False

            # Apply completed-operating-timesteps decrement (issue #983).
            # If the caller signals that the load has already run for some timesteps
            # today, reduce the remaining required run and energy proportionally.
            # Clamped at 0 so an elapsed >= required never produces negative values
            # or an infeasible model.  Applies to both standard and single_constant
            # must-run loads (no is_single_const gate -- that is the whole point of
            # this param vs def_current_on_timesteps which is gated not is_single_const).
            if (
                k < len(self.param_current_operating_timesteps)
                and self.param_current_operating_timesteps[k].value > 0
                and constraint_active
            ):
                elapsed_steps = int(self.param_current_operating_timesteps[k].value)
                required_timesteps = max(0, required_timesteps - elapsed_steps)
                # target_energy units: W * h  (nominal_power in W, time_step in h)
                target_energy = max(
                    0.0, target_energy - elapsed_steps * nominal_power * self.time_step
                )
                # If the decrement reduces required to 0, fully relax the constraint
                # so the load is not forced to run.
                if required_timesteps == 0:
                    constraint_active = False
                    # The must-run requirement is now MET. Record the load so the
                    # param_load_active loop deactivates it (param_load_active=0),
                    # the same as a load with no operating requirement -- otherwise
                    # the single-constant startup constraint
                    # (sum(p_def_start) == param_load_active - already_running)
                    # would still force a phantom startup block. This branch only
                    # runs when constraint_active was True, which already excludes
                    # thermal / shared-tank / sequence loads (their energy/timestep
                    # constraints are skipped), but the param_load_active loop guards
                    # those cases again for safety.
                    cots_satisfied_loads.add(k)
                    # CRITICAL INTERACTION with def_current_power (issue #982/#605):
                    # a currently-running load may also have def_current_power[k] > 0,
                    # which (for pin-eligible loads) PINS p_deferrable[k][0] to that
                    # wattage and force-ON's bin2[k][0] via _def_current_power_affected.
                    # With param_load_active=0 the load is bounded to 0 W for the whole
                    # horizon (p_def_bin2 <= 0 and p_deferrable <= M*0), so the t=0
                    # force-on / pin would conflict and make the model INFEASIBLE.
                    # A target-MET load must be allowed to turn off, so release the
                    # current-power pin and force-on for it (the t0 pin is treated as
                    # released for COTS-satisfied loads). Single_const loads are never
                    # affected by def_current_power anyway (excluded in
                    # _update_def_current_power_params), so this is a no-op for them and
                    # only matters for a standard (semi_cont) COTS-satisfied load.
                    if k < len(self._def_current_power_affected):
                        self._def_current_power_affected[k] = False
                    if k < len(self.param_def_current_power_active):
                        self.param_def_current_power_active[k].value = 0.0

            # Set energy constraint parameters. Force-relax the constraint if
            # the load's configured window is entirely outside the horizon
            # (window_empty_loads, populated above) — the load can never run,
            # so emitting a target-energy constraint would force infeasibility
            # and trigger the relaxed-LP fallback.
            if constraint_active and k not in window_empty_loads:
                self.param_target_energy[k].value = target_energy
                self.param_energy_active[k].value = 1.0  # Constraint is active
            else:
                self.param_target_energy[k].value = 0.0
                self.param_energy_active[k].value = 0.0  # Constraint is relaxed (Big-M)

            # Fractional remainder step (issue #1105): the (remaining) energy target as
            # steps at nominal power is f + r. Whole steps stay strict ON/OFF; the single
            # remainder step carries r * nominal so the energy is delivered exactly.
            if has_remainder:
                self.param_rem_level[k].value = 0.0
                self.param_rem_active[k].value = 0.0
            if (
                has_remainder
                and constraint_active
                and k not in window_empty_loads
                and nominal_power > 0
            ):
                steps_of_energy = target_energy / (nominal_power * self.time_step)
                if 0.0 < steps_of_energy < FRACTIONAL_STEP_RESOLUTION:
                    # Not below the resolution: a remainder this small is numerically
                    # unreliable, and the error stays within the documented bound.
                    steps_of_energy = FRACTIONAL_STEP_RESOLUTION
                    target_energy = steps_of_energy * nominal_power * self.time_step
                    self.param_target_energy[k].value = target_energy
                whole_steps = _snap_to_whole_steps(steps_of_energy)
                if whole_steps is not None:
                    # Below the solver's resolution (FRACTIONAL_STEP_RESOLUTION): the
                    # target is the whole number of steps, so the energy equality
                    # stays satisfiable by whole steps alone.
                    if steps_of_energy != whole_steps:
                        self.logger.debug(
                            "Deferrable load %d: requirement of %.9f steps is within %g "
                            "steps of %d; using %d whole steps",
                            k,
                            steps_of_energy,
                            FRACTIONAL_STEP_RESOLUTION,
                            whole_steps,
                            whole_steps,
                        )
                        self.param_target_energy[k].value = float(
                            whole_steps * nominal_power * self.time_step
                        )
                else:
                    rem_fraction = steps_of_energy - float(np.floor(steps_of_energy))
                    if rem_fraction > 0.0:
                        self.param_rem_level[k].value = float(rem_fraction * nominal_power)
                        self.param_rem_active[k].value = 1.0
                # One snap decision per load: the remaining energy decides, so the
                # required steps always match the ON steps that energy needs (the
                # hours-based and the energy-based ratio can differ by an ulp
                # exactly at the resolution).
                required_timesteps = (
                    whole_steps if whole_steps is not None else ceil(steps_of_energy)
                )

            # For single-constant (binary) loads, set the required timesteps
            is_single_const = self.optim_conf["set_deferrable_load_single_constant"][k]
            if is_single_const and constraint_active and k not in window_empty_loads:
                self.param_required_timesteps[k].value = required_timesteps
                self.param_timesteps_active[k].value = 1.0  # Constraint is active
            else:
                self.param_required_timesteps[k].value = 0.0
                self.param_timesteps_active[k].value = 0.0  # Constraint is relaxed (Big-M)

            # Build param_running_lb mask for this load.
            # Two independent mechanisms can both write to param_running_lb[k]:
            #   A) Single-constant pin: force ON for the remaining required_timesteps
            #      when a single-constant load is currently running.
            #   B) Min-on-time remainder: for any semi-continuous (or min-power)
            #      load that is currently ON, force ON for max(0, N - elapsed) steps
            #      to honour the tail of an in-progress min-on window (issue #952).
            # When both apply to the same k, take the ELEMENTWISE MAX (OR) of the two
            # masks -- the stricter force wins, and neither overwrites the other.
            # Shared-tank members are exempt from the single-constant pin (A): they are
            # temperature-driven, and pinning a capped source ON while the tank starts
            # above its max_supply_temperature would contradict the cap gate
            # (p[0] >= min_power vs p[0] == 0) and force the relaxed-LP fallback,
            # silently dropping single_constant for every load.
            if k < len(self.param_running_lb):
                current_state = (
                    self.param_def_current_state[k].value > 0.5
                    if k < len(self.param_def_current_state)
                    else False
                )

                # --- A) Single-constant pin ---
                single_const_lb = np.zeros(n)
                if (
                    is_single_const
                    and current_state
                    and constraint_active
                    and required_timesteps > 0
                    and k not in window_empty_loads
                    and k not in shared_tank_membership
                ):
                    # Re-derive the configured window end so we respect def_end_timestep.
                    if def_total_timestep and def_total_timestep[k] > 0:
                        _, cfg_end, _ = Optimization.validate_def_timewindow(
                            def_start_timestep[k],
                            def_end_timestep[k],
                            ceil(def_total_timestep[k]),
                            n,
                        )
                    else:
                        _, cfg_end, _ = Optimization.validate_def_timewindow(
                            def_start_timestep[k],
                            def_end_timestep[k],
                            ceil(def_total_hours[k] / self.time_step)
                            if def_total_hours[k] > 0
                            else 0,
                            n,
                        )
                    # cfg_end == 0 means no window restriction -> treat as full horizon.
                    effective_end = cfg_end if cfg_end > 0 else n
                    pinned_steps = min(required_timesteps, effective_end, n)

                    single_const_lb[:pinned_steps] = 1.0
                    self.param_already_running_sc[k].value = 1.0

                    # Widen the window mask so the forced-on period is never blocked.
                    if k < len(self.param_window_masks):
                        wm = self.param_window_masks[k].value.copy()
                        wm[:pinned_steps] = 1.0
                        self.param_window_masks[k].value = wm

                    self.logger.debug(
                        "Deferrable load %d: single-const running, pinning %d timesteps ON "
                        "(requested %d, window end %d, horizon %d)",
                        k,
                        pinned_steps,
                        required_timesteps,
                        effective_end,
                        n,
                    )
                else:
                    self.param_already_running_sc[k].value = 0.0

                # --- B) Min-on-time remainder (issue #952) ---
                # Applies when: load is currently ON, N > 0, AND elapsed on-time
                # (def_current_on_timesteps[k]) is supplied. Absent elapsed -> no force
                # (NOT assumed-zero; document this clearly).
                min_on_lb = np.zeros(n)
                def_min_on = self.optim_conf.get("def_minimum_on_time", [])
                min_on_n = (
                    self._coerce_nonneg_timesteps(def_min_on[k], k, "def_minimum_on_time")
                    if k < len(def_min_on)
                    else 0
                )
                # Only fire when load is ON, N > 0, NOT single-constant (those use
                # their own currently-running pin), and elapsed is explicitly supplied.
                # COTS-satisfied loads (issue #983) are RELEASED from every force-on
                # mechanism: the param_load_active loop deactivates them
                # (param_load_active=0 => bin2<=0), so a min-on force-on here
                # (param_running_lb => bin2>=1) would conflict and make the MILP
                # INFEASIBLE (rescued only by the global relaxed-LP fallback, which
                # degrades the whole solve). A target-MET load must be free to turn
                # off, so skip Block B for it (mirrors Block A's required_timesteps>0
                # gate and the def_current_power release above).
                if (
                    current_state
                    and min_on_n > 0
                    and not is_single_const
                    and k not in cots_satisfied_loads
                    and "def_current_on_timesteps" in self.optim_conf
                    and k < len(self.optim_conf["def_current_on_timesteps"])
                ):
                    # Use the validated Parameter value (set by
                    # _update_def_current_on_timesteps_params) rather than re-reading
                    # the raw optim_conf entry in the solve loop.
                    elapsed = int(self.param_current_on_timesteps[k].value)
                    remaining = max(0, min_on_n - elapsed)
                    if remaining > 0:
                        # Clamp to horizon and to the load's operating-window end.
                        # Re-derive effective_end using the same logic as the
                        # single-constant pin above (reuses validate_def_timewindow).
                        if (
                            def_total_timestep
                            and k < len(def_total_timestep)
                            and def_total_timestep[k] > 0
                        ):
                            _, cfg_end_mot, _ = Optimization.validate_def_timewindow(
                                def_start_timestep[k]
                                if def_start_timestep and k < len(def_start_timestep)
                                else 0,
                                def_end_timestep[k]
                                if def_end_timestep and k < len(def_end_timestep)
                                else 0,
                                ceil(def_total_timestep[k]),
                                n,
                            )
                        elif (
                            def_total_hours and k < len(def_total_hours) and def_total_hours[k] > 0
                        ):
                            _, cfg_end_mot, _ = Optimization.validate_def_timewindow(
                                def_start_timestep[k]
                                if def_start_timestep and k < len(def_start_timestep)
                                else 0,
                                def_end_timestep[k]
                                if def_end_timestep and k < len(def_end_timestep)
                                else 0,
                                ceil(def_total_hours[k] / self.time_step),
                                n,
                            )
                        else:
                            cfg_end_mot = 0
                        effective_end_mot = cfg_end_mot if cfg_end_mot > 0 else n
                        pinned_mot = min(remaining, effective_end_mot, n)
                        min_on_lb[:pinned_mot] = 1.0

                        # Widen the window mask so forced-on steps are never blocked.
                        if pinned_mot > 0 and k < len(self.param_window_masks):
                            wm_mot = self.param_window_masks[k].value.copy()
                            wm_mot[:pinned_mot] = 1.0
                            self.param_window_masks[k].value = wm_mot

                        self.logger.debug(
                            "Deferrable load %d: min-on remainder, elapsed=%d N=%d "
                            "remaining=%d -> pinning %d timesteps ON (horizon %d, window_end %d)",
                            k,
                            elapsed,
                            min_on_n,
                            remaining,
                            pinned_mot,
                            n,
                            effective_end_mot,
                        )

                # Current-power force-on (issue #605): when load k is affected by
                # def_current_power, force bin2[k][0] = 1 so the load stays ON at
                # t=0. Only index 0 matters here; for pinned loads the power-pin
                # constraint already implies bin2[0]=1, so this is what keeps an affected
                # semi_cont load ON (at nominal, or at the remainder step's average power). Excludes single_const / sequence /
                # thermal via _def_current_power_affected (set in the update method).
                # Widen window_mask[0] too so a load whose window starts after t=0 is
                # not immediately blocked by the mask (mirrors the single-const / min-on
                # widen pattern above).
                current_power_lb = np.zeros(n)
                if (
                    k < len(self._def_current_power_affected)
                    and self._def_current_power_affected[k]
                ):
                    current_power_lb[0] = 1.0
                    # Widen window mask at t=0 so the forced-on step is never blocked.
                    if k < len(self.param_window_masks):
                        wm_cp = self.param_window_masks[k].value.copy()
                        if wm_cp[0] < 1.0:
                            wm_cp[0] = 1.0
                            self.param_window_masks[k].value = wm_cp

                # ELEMENTWISE MAX: combine single-const pin, min-on remainder, and
                # current-power force-on.  Neither mechanism overwrites the other;
                # the stricter force wins.
                combined_lb = np.maximum(np.maximum(single_const_lb, min_on_lb), current_power_lb)
                self.param_running_lb[k].value = combined_lb
                if k < len(self.param_min_on_full_lb):
                    self.param_min_on_full_lb[k].value = min_on_lb

                # --- C) Min-off-time remainder (#952 follow-on) ---
                # Applies when: load is currently OFF, N > 0, NOT single-constant,
                # NOT sequence, and def_current_off_timesteps[k] is supplied.
                # Absent elapsed -> no force (NOT assumed-zero; same pattern as min-on).
                #
                # Force-off is via param_running_ub[k]: set forced-off entries to 0.0.
                # Default is all-1.0 (no-op). Reset to 1.0 each solve so a load that
                # was forced off last tick is free again once the window expires.
                if k < len(self.param_running_ub):
                    self.param_running_ub[k].value = np.ones(n)

                # Determine if this load is a sequence load (list-valued nominal power).
                _nom_pwr = self.optim_conf["nominal_power_of_deferrable_loads"]
                is_sequence_load_rem = k < len(_nom_pwr) and isinstance(_nom_pwr[k], list)

                def_min_off = self.optim_conf.get("def_minimum_off_time", [])
                min_off_n = (
                    self._coerce_nonneg_timesteps(def_min_off[k], k, "def_minimum_off_time")
                    if k < len(def_min_off)
                    else 0
                )
                # Only fire when load is OFF, N > 0, NOT single-constant, NOT sequence,
                # and elapsed is explicitly supplied.
                if (
                    not current_state
                    and min_off_n > 0
                    and not is_single_const
                    and not is_sequence_load_rem
                    and "def_current_off_timesteps" in self.optim_conf
                    and k < len(self.optim_conf["def_current_off_timesteps"])
                ):
                    elapsed_off = int(self.param_current_off_timesteps[k].value)
                    remaining_off = max(0, min_off_n - elapsed_off)
                    if remaining_off > 0:
                        pinned_off = min(remaining_off, n)
                        if k < len(self.param_running_ub):
                            ub_val = self.param_running_ub[k].value.copy()
                            ub_val[:pinned_off] = 0.0
                            self.param_running_ub[k].value = ub_val

                        self.logger.debug(
                            "Deferrable load %d: min-off remainder, elapsed=%d N=%d "
                            "remaining=%d -> forcing %d timesteps OFF (horizon %d)",
                            k,
                            elapsed_off,
                            min_off_n,
                            remaining_off,
                            pinned_off,
                            n,
                        )

        # Update load active parameters: deactivate non-thermal loads with 0 operating timesteps,
        # OR with a configured window that's entirely outside the optimization horizon.
        # Thermal loads (thermal_config, thermal_battery, and shared-tank sources) are
        # always active since they're driven by temperature constraints, not operating
        # timesteps. Shared-tank members already skip the energy/operating constraints
        # above (is_thermal_battery), so they must not be deactivated here either.
        # Sequence loads (list-valued nominal power) are likewise always active: their
        # runtime is the length of the sequence and operating_hours is meaningless for
        # them, so a value of 0 must not deactivate the load (issue #887). The energy
        # constraint already exempts sequence loads, so this keeps param_load_active
        # consistent with it. (shared_tank_membership computed above, before the
        # energy-parameter loop.)
        nominal_powers = self.optim_conf["nominal_power_of_deferrable_loads"]
        for k in range(min(num_deferrable_loads, len(self.param_load_active))):
            is_thermal = k in self.param_thermal or k in shared_tank_membership
            is_sequence = k < len(nominal_powers) and isinstance(nominal_powers[k], list)
            has_operating_requirement = (
                def_total_timestep and k < len(def_total_timestep) and def_total_timestep[k] > 0
            ) or (def_total_hours and k < len(def_total_hours) and def_total_hours[k] > 0)
            window_outside_horizon = k in window_empty_loads
            if is_thermal:
                # Thermal loads are still driven by temperature constraints
                # even if their configured window is outside the horizon.
                self.param_load_active[k].value = 1.0
                # Shared-tank members must also keep an open window mask: a
                # configured window outside the horizon zeroes the mask, which
                # would pin every member to 0 W and make the tank's
                # min_temperatures unreachable (infeasible, then the relaxed
                # fallback fails too and nothing is published).
                if k in shared_tank_membership and window_outside_horizon:
                    if k < len(self.param_window_masks):
                        self.param_window_masks[k].value = np.ones(n)
                    self.logger.warning(
                        "Deferrable load %d is a shared-tank source with a configured "
                        "window outside the horizon; ignoring the window (temperature "
                        "constraints drive this load).",
                        k,
                    )
            elif k in cots_satisfied_loads and not is_sequence:
                # COTS decrement fully satisfied this must-run load (issue #983):
                # remaining required clamped to 0. Deactivate it exactly like a load
                # with no operating requirement so the single-constant startup
                # constraint does not force a phantom block. is_thermal is already
                # handled above; guard is_sequence here too (sequence loads never
                # enter the decrement branch -- their energy constraint is exempt --
                # so cots_satisfied_loads can't contain one, but stay defensive).
                self.param_load_active[k].value = 0.0
                self.logger.debug(
                    f"Deferrable load {k}: deactivated (operating requirement met "
                    "by def_current_operating_timesteps, issue #983)"
                )
            elif k < len(self._def_current_power_affected) and self._def_current_power_affected[k]:
                # An active current-power pin is itself a mandatory t=0 load,
                # even when the caller supplied no operating-time target.
                self.param_load_active[k].value = 1.0
                if not has_operating_requirement and k < len(self.param_window_masks):
                    # With no energy target, the current-power pin is the only
                    # required operation. Keep the profile active at t=0 for that
                    # pin, but do not let prices schedule additional future load.
                    pin_only_mask = np.asarray(self.param_running_lb[k].value, dtype=float).copy()
                    pin_only_mask[0] = 1.0
                    self.param_window_masks[k].value = pin_only_mask
            elif (has_operating_requirement or is_sequence) and not window_outside_horizon:
                self.param_load_active[k].value = 1.0
            else:
                self.param_load_active[k].value = 0.0
                if window_outside_horizon:
                    self.logger.debug(
                        f"Deferrable load {k}: deactivated (configured window outside horizon)"
                    )
                else:
                    self.logger.debug(
                        f"Deferrable load {k}: deactivated (no operating timesteps, not thermal)"
                    )

        # Per-load availability. Applied LAST, after every mechanism above that
        # widens a window mask or forces a load on (single-constant pin, min-on
        # remainder, current-power pin, shared-tank window reset), so none of
        # them can re-open a step in which the load must not run.
        if def_avail_list is not None:
            self._apply_def_availability(def_avail_list)

        # Stress configs are needed by the retry path even when self.prob is
        # cached from a previous call (see #770). Start from the configs built
        # with the cached problem so a cached-retry rebuild keeps the stress
        # constraints and objective terms instead of silently dropping them
        # (issue #1048); they reference the same CVXPY variables as self.vars.
        inv_stress_conf = self._inv_stress_conf
        batt_stress_conf = self._batt_stress_conf

        # Per-step deferrable_load_groups budgets (#1366): checked against this
        # run's horizon and refreshed before the build, also on a cached problem.
        self._update_deferrable_group_params(len(data_opt))

        # The deferrable overheads or their minimum powers changed (#1254)
        if overhead_rebuild:
            self.prob = None

        # Rebuild if a previous solve added a credit or this run needs a fresh settlement.
        if self._energy_tax_built or tax_config is not None:
            self.prob = None

        tax_settlement = None
        if tax_config is not None:
            if (
                self.costfun != "profit"
                or not self.optim_conf["set_use_battery"]
                or self.n_batt != 1
                or self.n_inv != 1
                or self.optim_conf["set_total_pv_sell"]
                or self._shortened_hours is not None
            ):
                raise utils.RuntimeParamError(
                    "energy_tax_correction requires profit, one battery and inverter, "
                    "set_total_pv_sell off and complete optimization steps"
                )
            tax_settlement = energy_tax.windows(
                tax_config, data_opt.index, self.time_zone, self.freq
            )
            tax_flows = (
                self.vars["p_grid_pos"],
                -self.vars["p_grid_neg"],
                -self.vars["p_sto_neg"][0],
                self.vars["p_sto_pos"][0],
            )

        # Build Problem (Lazy Construction)
        if self.prob is None:
            self.logger.info("Building CVXPY problem structure...")
            inv_stress_conf = None
            batt_stress_conf = None

            # Start with bound constraints
            constraints = self.constraints[:]

            if self.optim_conf["set_use_battery"]:
                # #610: one stress config per battery (raw plant_conf read via
                # _battery_conf_as_lists: stress cost is gated per-battery on
                # battery_stress_cost[k] > 0, off by default, and the value is
                # only used to size PWL segments at build time, so runtime
                # parameterisation isn't needed here). batt_stress_conf becomes
                # a list aligned with the battery lists; self.vars["batt_stress_cost"]
                # is only set at all if at least one battery has it active
                # (matches the pre-#610 "key absent when inactive" behavior).
                batt_conf_for_stress = self._battery_conf_as_lists()
                batt_stress_conf = []
                for k in range(self.n_batt):
                    p_batt_max_k = max(
                        batt_conf_for_stress["discharge_power_max"][k],
                        batt_conf_for_stress["charge_power_max"][k],
                    )
                    batt_stress_conf.append(
                        self._setup_battery_stress_cost(
                            k, batt_conf_for_stress["stress_cost"][k], p_batt_max_k
                        )
                    )
                if any(c["active"] for c in batt_stress_conf):
                    self.vars["batt_stress_cost"] = [c["vars"] for c in batt_stress_conf]

            if self.n_inv > 1:
                inv_stress_conf = [
                    self._setup_inverter_stress_cost(i, spec)
                    for i, spec in enumerate(self.inverter_specs)
                ]
                if any(c["active"] for c in inv_stress_conf):
                    self.vars["inv_stress_cost_inv"] = [c["vars"] for c in inv_stress_conf]
            elif self.plant_conf["inverter_is_hybrid"]:
                P_nom_inverter_max = max(
                    self.plant_conf.get("inverter_ac_output_max", 0),
                    self.plant_conf.get("inverter_ac_input_max", 0),
                )
                inv_stress_conf = self._setup_stress_cost(
                    "inverter_stress_cost",
                    "inverter_stress_segments",
                    P_nom_inverter_max,
                    "inv",
                )
                if inv_stress_conf["active"]:
                    self.vars["inv_stress_cost"] = inv_stress_conf["vars"]

            # Soft soc_floor (#1348): one non-negative shortfall per step for each
            # battery with a floor in this run, none at all without one.
            if any(soc_floor_present):
                self.vars["soc_floor_shortfall"] = [
                    cp.Variable(self.num_timesteps, nonneg=True, name=f"soc_floor_shortfall_{k}")
                    if soc_floor_present[k]
                    else None
                    for k in range(self.n_batt)
                ]
            else:
                self.vars.pop("soc_floor_shortfall", None)

            # battery_active_power_loss: one on/off binary per step for each battery
            # with a loss, none at all without one.
            active_loss = (
                self._battery_conf_as_lists()["active_power_loss"]
                if self.optim_conf["set_use_battery"]
                else []
            )
            if any(loss > 0 for loss in active_loss):
                self.vars["batt_active"] = [
                    cp.Variable(self.num_timesteps, boolean=True, name=f"batt_active_{k}")
                    if loss > 0
                    else None
                    for k, loss in enumerate(active_loss)
                ]
            else:
                self.vars.pop("batt_active", None)

            # Add Constraints
            self._add_main_power_balance_constraints(constraints)
            self._add_hybrid_inverter_constraints(constraints, inv_stress_conf)
            self._add_battery_constraints(constraints, batt_stress_conf)

            if self.n_inv == 1 and self.plant_conf["compute_curtailment"]:
                constraints.append(self.vars["p_pv_curtailment"] <= self.param_pv_forecast)

            if self.costfun == "self-consumption" and "SC" in self.vars:
                constraints.append(self.vars["SC"] <= self.param_pv_forecast)
                constraints.append(
                    self.vars["SC"] <= self.param_load_forecast + self.vars["p_def_sum"]
                )

            # Deferrable Loads
            self.predicted_temps, self.heating_demands, penalty_terms_total, self.q_inputs = (
                self._add_deferrable_load_constraints(
                    constraints,
                    data_opt,
                    def_total_hours,
                    def_total_timestep,
                    def_start_timestep,
                    def_end_timestep,
                    def_init_temp,
                    min_power_of_deferrable_loads,
                    p_load_gains,
                )
            )

            # Deferrable Load Group Constraints (shared power budget, mutual exclusion)
            self._add_deferrable_group_constraints(constraints)

            # Build Objective
            objective_expr = self._build_objective_function(
                batt_stress_conf,
                inv_stress_conf,
            )

            # Add penalty term if it exists (not 0)
            if not isinstance(penalty_terms_total, int) or penalty_terms_total != 0:
                objective_expr.args[0] += penalty_terms_total

            if tax_settlement is not None:
                objective_expr.args[0] += energy_tax.objective(
                    tax_settlement, *tax_flows, constraints
                )

            self.prob = cp.Problem(objective_expr, constraints)
            self._energy_tax_built = tax_settlement is not None
            # Keep the stress configs paired with the problem they were built
            # for, so cached-retry rebuilds see them (issue #1048).
            self._batt_stress_conf = batt_stress_conf
            self._inv_stress_conf = inv_stress_conf
            self._soc_floor_built = soc_floor_present
            self._deferrable_overhead_built = self._deferrable_overhead_key

        # A max_thermal_power cap below the load's minimum power forces that step
        # off, so a forced run pinned there would make the model infeasible -
        # exactly as a def_availability block does. Released after the build, which
        # is what fills the registry, so a process's first plan is covered too, and
        # on every cache hit before the solve.
        for k in getattr(self, "_thermal_cap_by_load", {}):
            self._release_force_on_at(k, self._capped_steps_below_min_power(k, n))

        # The battery-first import floor (#1253) reads this solve's PV, load and
        # battery power Parameters and the inverter cap the problem was built with,
        # so it is set after the build and before the solve. Only the battery-first
        # penalty uses it; it is set whenever a battery is modelled, so a reused
        # problem never reads a stale value.
        if self.optim_conf["set_use_battery"]:
            self.param_battery_first_import_floor.value = self._battery_first_import_floor()
        else:
            self.param_battery_first_import_floor.value = np.zeros(self.num_timesteps)

        # Thermal artifacts read by the extraction below. Locals so a relaxed
        # retry can swap in its own rebuilt artifacts for this run only, while
        # the instance attributes stay paired with the cached problem
        # (issue #1048).
        predicted_temps = self.predicted_temps
        heating_demands = self.heating_demands
        q_inputs = self.q_inputs

        # Solver Configuration
        solver_opts = {"verbose": False}
        if debug:
            solver_opts["verbose"] = True

        # Retrieve Constraints (Time & Threads), within utils.PARAM_BOUNDS: a value saved
        # before the bounds is clamped to them here, not passed to the solver as it is
        threads = utils.bounded_solver_option(
            "num_threads", self.optim_conf.get("num_threads", 0), 0, self.logger
        )
        timeout = utils.bounded_solver_option(
            "lp_solver_timeout", self.optim_conf.get("lp_solver_timeout", 180), 180, self.logger
        )

        # Select Solver
        # We strictly default to HiGHS.
        requested_solver = os.environ.get("LP_SOLVER", "HIGHS").upper()
        selected_solver = cp.HIGHS

        if requested_solver == "GUROBI":
            if "GUROBI" in cp.installed_solvers():
                selected_solver = cp.GUROBI
                solver_opts["TimeLimit"] = timeout
                if threads > 0:
                    solver_opts["Threads"] = threads
            else:
                self.logger.warning(
                    "Solver 'GUROBI' requested via Env Var but not found. Falling back to HiGHS."
                )

        elif requested_solver == "CPLEX":
            if "CPLEX" in cp.installed_solvers():
                selected_solver = cp.CPLEX
                cplex_params = {"timelimit": timeout}
                if threads > 0:
                    cplex_params["threads"] = threads
                solver_opts["cplex_params"] = cplex_params
            else:
                self.logger.warning(
                    "Solver 'CPLEX' requested via Env Var but not found. Falling back to HiGHS."
                )

        # Configure HiGHS (The Default)
        if selected_solver == cp.HIGHS:
            solver_opts["time_limit"] = float(timeout)
            # 0 (the default) passes no count: HiGHS uses its own default. HiGHS fixes its
            # thread pool at the first solve of the process, so a count passed on every
            # solve would make a later solve with another count fail
            if threads > 0:
                solver_opts["threads"] = int(threads)
            # 'run_crossover' ensures a cleaner solution (closer to simplex vertex)
            solver_opts["run_crossover"] = "on"
            # MIP gap tolerance: allows solver to stop when within X% of optimal.
            # The shipped default is 0.01 (1%), set in config_defaults.json /
            # param_definitions.json, which keeps deep-horizon MILPs from timing
            # out before any plan is published (see issue #986). The 0.0 fallback
            # below only applies when the key is absent entirely from a hand-built
            # optim_conf that bypassed the config system; exact optimal is the safe
            # choice there. Set lp_solver_mip_rel_gap: 0 to opt back in to exact
            # optimal. Higher values solve faster still: benchmarks show 5% gap
            # ~1.75x, 10% ~1.86x, 20% ~2.89x speedup.
            mip_gap = self.optim_conf.get("lp_solver_mip_rel_gap", 0.0)
            # Validate MIP gap is within sensible bounds [0, 1]
            if mip_gap < 0:
                self.logger.warning(
                    f"lp_solver_mip_rel_gap={mip_gap} is negative, using 0 (exact optimal)"
                )
                mip_gap = 0.0
            elif mip_gap > 1:
                self.logger.warning(
                    f"lp_solver_mip_rel_gap={mip_gap} exceeds 1.0 (100%), clamping to 1.0"
                )
                mip_gap = 1.0
            # Always pass the option: omitting it lets HiGHS use its own
            # non-zero default, even when exact optimality was requested.
            solver_opts["mip_rel_gap"] = float(mip_gap)
            self.logger.debug(f"MIP gap tolerance set to {mip_gap:.1%}")

        # A remainder step makes integrality matter at 1e-5 steps (FRACTIONAL_STEP_RESOLUTION).
        # Gurobi and CPLEX default to a 1e-5 integer feasibility tolerance, so tighten it
        # for them only while a remainder is active. HiGHS keeps its own (1e-6) default.
        if any(float(p.value or 0.0) > 0.0 for p in self.param_rem_active):
            solver_opts = self._remainder_solver_opts(selected_solver, solver_opts)

        # Stage-timer breadcrumb: end of build phase, start of solve phase.
        _solve_start_perf = time.perf_counter() if stage_times is not None else 0.0
        if stage_times is not None:
            stage_times["optim_solve.build"] = _solve_start_perf - _build_start_perf

        # Solve Execution with Fallback
        # No warm start for HiGHS: given the previous run's solution as a MIP start, it can
        # return that start on a cache hit while reporting the new optimum's objective
        # (#1364). The cached problem is still reused; warm_start only seeds the solver.
        warm_start = selected_solver != cp.HIGHS
        try:
            self.prob.solve(solver=selected_solver, warm_start=warm_start, **solver_opts)
        except Exception as e:
            self.logger.warning(
                f"Solver {selected_solver} failed: {e}. Checking status for fallback..."
            )
            # cvxpy leaves status and value from the PREVIOUS solve in place when
            # solve() raises, so a reused problem would republish the old plan as
            # Optimal. Mark the attempt as failed so the rescue path runs.
            self.prob._status = None

        # The auxiliary PV estimate deliberately declines to model some scalar
        # scheduling constraints. Keep their SOC requirements in the real problem
        # first; only relax these floors and retry if the real solver proves that
        # combination infeasible. This avoids discarding a feasible main schedule
        # merely because its auxiliary feasibility model is incomplete.
        if soc_low_unverified_batteries and self.prob.status in (
            cp.INFEASIBLE,
            cp.INFEASIBLE_INACCURATE,
        ):
            unverified = list(dict.fromkeys(soc_low_unverified_batteries))
            original_required = {k: float(self.param_soc_low_required[k].value) for k in unverified}
            accepted_relaxation = None
            inconclusive_trial = False
            deadline_fallback_attempted = False
            # This budget applies only to the unverified-floor trial phase. The
            # initial optimization and later binary-relaxed rescue each retain
            # their existing solver timeout.
            retry_deadline = time.perf_counter() + float(timeout)
            retry_deadline_expired = False

            def solve_recovery_trial() -> bool:
                nonlocal retry_deadline_expired
                remaining_time = retry_deadline - time.perf_counter()
                if remaining_time <= 0.0:
                    retry_deadline_expired = True
                    self.prob._status = None
                    return False

                trial_solver_opts = dict(solver_opts)
                if "time_limit" in trial_solver_opts:
                    trial_solver_opts["time_limit"] = remaining_time
                elif "TimeLimit" in trial_solver_opts:
                    trial_solver_opts["TimeLimit"] = remaining_time
                elif (
                    isinstance(trial_solver_opts.get("cplex_params"), dict)
                    and "timelimit" in (trial_solver_opts["cplex_params"])
                ):
                    trial_solver_opts["cplex_params"] = {
                        **trial_solver_opts["cplex_params"],
                        "timelimit": remaining_time,
                    }
                else:
                    self.logger.warning(
                        "Cannot bound unverified SOC recovery retries for solver %s; "
                        "stopping at the shared retry deadline.",
                        selected_solver,
                    )
                    retry_deadline_expired = True
                    self.prob._status = None
                    return False
                try:
                    self.prob.solve(
                        solver=selected_solver,
                        warm_start=warm_start,
                        **trial_solver_opts,
                    )
                except Exception as e:
                    self.logger.warning(
                        f"Solver {selected_solver} failed during an unverified SOC recovery "
                        f"trial: {e}"
                    )
                    self.prob._status = None
                feasible_incumbent = (
                    self.prob.status == "user_limit" and self._has_feasible_incumbent(self.prob)
                )
                feasible = not self._needs_relaxed_retry(
                    self.prob.status, self.prob.value, feasible_incumbent
                )
                if not feasible and time.perf_counter() >= retry_deadline:
                    retry_deadline_expired = True
                return feasible

            # First relax one battery at a time while every other recovery floor
            # remains enabled. This preserves reachable floors when just one
            # unsupported load constraint caused the infeasibility.
            for candidate in unverified:
                for k, required in original_required.items():
                    self.param_soc_low_required[k].value = required
                self.param_soc_low_required[candidate].value = 0.0
                self.logger.info(
                    "Testing below-minimum SOC recovery without battery %d's floor",
                    candidate,
                )
                if solve_recovery_trial():
                    accepted_relaxation = [candidate]
                    break
                if retry_deadline_expired:
                    inconclusive_trial = True
                    break
                if self.prob.status not in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
                    inconclusive_trial = True
                    break

            # If no single relaxation resolves the infeasibility, search subsets
            # by size. The first feasible subset relaxes the fewest floors, so it
            # retains the largest possible number of recovery requirements
            # independent of battery ordering.
            subset_trials = 0
            subset_limit_reached = False
            if accepted_relaxation is None and not inconclusive_trial and len(unverified) > 1:
                for relaxed_count in range(2, len(unverified) + 1):
                    for subset in combinations(unverified, relaxed_count):
                        if subset_trials >= MAX_SOC_RECOVERY_SUBSET_TRIALS:
                            subset_limit_reached = True
                            break
                        for k, required in original_required.items():
                            self.param_soc_low_required[k].value = required
                        for candidate in subset:
                            self.param_soc_low_required[candidate].value = 0.0
                        subset_trials += 1
                        self.logger.info(
                            "Testing below-minimum SOC recovery without batteries %s's floors",
                            subset,
                        )
                        if solve_recovery_trial():
                            accepted_relaxation = list(subset)
                            break
                        if retry_deadline_expired:
                            inconclusive_trial = True
                            break
                        if self.prob.status not in (
                            cp.INFEASIBLE,
                            cp.INFEASIBLE_INACCURATE,
                        ):
                            inconclusive_trial = True
                            break
                    if (
                        accepted_relaxation is not None
                        or inconclusive_trial
                        or subset_limit_reached
                    ):
                        break

            # If the exact subset cap is reached, try keeping one floor at a time
            # before the all-relaxed fallback. This bounded pass preserves any
            # individually feasible floor without searching the full power set.
            if accepted_relaxation is None and subset_limit_reached and not inconclusive_trial:
                for k, required in original_required.items():
                    self.param_soc_low_required[k].value = required
                for retained in unverified:
                    for candidate in unverified:
                        self.param_soc_low_required[candidate].value = 0.0
                    self.param_soc_low_required[retained].value = original_required[retained]
                    self.logger.info(
                        "Testing capped SOC recovery fallback with only battery %d's floor retained",
                        retained,
                    )
                    if solve_recovery_trial():
                        accepted_relaxation = [
                            candidate for candidate in unverified if candidate != retained
                        ]
                        break
                    if retry_deadline_expired:
                        inconclusive_trial = True
                        break
                    if self.prob.status not in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
                        inconclusive_trial = True
                        break

                # Preserve a feasible floor before abandoning it for the cap's
                # all-relaxed fallback.
                if accepted_relaxation is None and not inconclusive_trial:
                    for k, required in original_required.items():
                        self.param_soc_low_required[k].value = required
                    for candidate in unverified:
                        self.param_soc_low_required[candidate].value = 0.0
                    self.logger.warning(
                        "SOC recovery subset search reached its %d-trial limit; trying the "
                        "all-relaxed unverified-floor fallback.",
                        MAX_SOC_RECOVERY_SUBSET_TRIALS,
                    )
                    if solve_recovery_trial():
                        accepted_relaxation = unverified.copy()
                    elif retry_deadline_expired or self.prob.status not in (
                        cp.INFEASIBLE,
                        cp.INFEASIBLE_INACCURATE,
                    ):
                        inconclusive_trial = True

            if accepted_relaxation is None and retry_deadline_expired:
                # The bounded subset search must stop at its shared deadline,
                # but leaving the original floors can make the full invocation
                # infeasible even when dropping them yields a valid plan. Allow
                # exactly one final all-unverified-floor solve with the ordinary
                # per-solve timeout; this is separate from the subset budget.
                deadline_fallback_attempted = True
                for candidate in unverified:
                    self.param_soc_low_required[candidate].value = 0.0
                self.logger.warning(
                    "SOC recovery subset trial deadline expired; trying one all-floor-relaxed "
                    "solve with the standard per-solve timeout."
                )
                try:
                    self.prob.solve(
                        solver=selected_solver,
                        warm_start=warm_start,
                        **solver_opts,
                    )
                except Exception as e:
                    self.logger.warning(
                        f"Solver {selected_solver} failed during the all-floor-relaxed "
                        f"deadline fallback: {e}"
                    )
                    self.prob._status = None
                feasible_incumbent = (
                    self.prob.status == "user_limit" and self._has_feasible_incumbent(self.prob)
                )
                if not self._needs_relaxed_retry(
                    self.prob.status, self.prob.value, feasible_incumbent
                ):
                    accepted_relaxation = unverified.copy()

            if accepted_relaxation is None:
                # Do not leave parameters changed by a failed trial; the generic
                # relaxed-model fallback below should retry with the original SOC
                # requirements unless a feasible recovery trial was accepted.
                for k, required in original_required.items():
                    self.param_soc_low_required[k].value = required
                if inconclusive_trial and not deadline_fallback_attempted:
                    self.prob._status = None
            else:
                for k in accepted_relaxation:
                    self.logger.warning(
                        f"Battery {k}: the main optimization is infeasible with its "
                        "below-minimum SOC recovery requirement and scheduling constraints "
                        "the recovery estimate cannot represent; retrying without that "
                        "minimum-SOC requirement."
                    )

        # DP COP refinement. Self-triggering - corrects and re-solves only the
        # heat-pump tanks whose COP the static solve got wrong; a no-op when every
        # tank is already self-consistent or when cop_solver=static.
        refined = None
        try:
            refined = self._refine_cop_with_dp(selected_solver, solver_opts)
        except Exception as exc:
            self.logger.warning("DP COP refinement skipped (%s)", exc)
        # The problem whose status/value the extraction below reads. Stays
        # self.prob on a clean solve; points at the accepted DP re-solve when the
        # refinement produced one, or at the relaxed problem after a retry - in
        # every case WITHOUT replacing self.prob, so the cached problem survives
        # intact for the next run (issue #1048: caching prob_relaxed made the
        # stress-free, binary-relaxed rescue permanent, and caching the refined
        # problem would bake one run's DP temperature bounds into every later run
        # the same way). prob2 shares the static solve's variables, so the refined
        # values are visible either way; only the objective/status live on prob2.
        solved_prob = refined if refined is not None else self.prob
        # Transfer variables of the problem whose values are published; the
        # relaxed rescue builds its own and the restore below points
        # self.transfer_vars back at the cached problem's.
        solved_transfer_vars = getattr(self, "transfer_vars", {})
        solved_self_discharge_vars = self.vars.get("battery_self_discharge_unserved")

        # Check for failure or "bad" status. A 'user_limit' (time-limited) solve that
        # still carries a feasible incumbent is kept, not discarded for the
        # binary-relaxed LP fallback - see _needs_relaxed_retry.
        # An accepted DP re-solve already passed the same acceptance policy, so it
        # never needs the rescue; only the static solve is a retry candidate.
        feasible_incumbent = self.prob.status == "user_limit" and self._has_feasible_incumbent(
            self.prob
        )
        if (
            self._shortened_hours is None
            and refined is None
            and self._needs_relaxed_retry(self.prob.status, self.prob.value, feasible_incumbent)
        ):
            self.logger.warning(
                f"Optimization failed with status: '{self.prob.status}'. "
                "Retrying with the on/off constraints relaxed..."
            )

            # Backup Configuration
            original_semi_cont = copy.deepcopy(
                self.optim_conf.get("treat_deferrable_load_as_semi_cont", [])
            )
            original_single_const = copy.deepcopy(
                self.optim_conf.get("set_deferrable_load_single_constant", [])
            )

            # The rebuild below replaces a few instance-held references with new
            # objects that only live in the relaxed problem (the hybrid inverter
            # transfer variables and the thermal q_input persistence hooks).
            # Snapshot them so they can be restored after the rescue: instance
            # state must keep pointing at the cached problem's objects, or later
            # cache-hit runs would read variables the solver no longer touches
            # (issue #1048).
            hybrid_var_keys = (
                "p_dc_ac",
                "p_ac_dc",
                "is_dc_sourcing",
                "inv_curve_dc_ac_u",
                "inv_curve_dc_ac_b",
                "inv_curve_ac_dc_u",
                "inv_curve_ac_dc_b",
                "inverter_internals",
            )
            original_hybrid_vars = {
                key: self.vars[key] for key in hybrid_var_keys if key in self.vars
            }
            discharge_var_keys = (
                "battery_self_discharge_unserved",
                "battery_self_discharge_min_shortfall",
            )
            original_discharge_vars = {
                key: self.vars[key][:] for key in discharge_var_keys if key in self.vars
            }
            original_q_input_vars = {
                k: params["q_input_var"]
                for k, params in self.param_thermal.items()
                if "q_input_var" in params
            }
            original_transfer_vars = getattr(self, "transfer_vars", {})
            original_dp_tank_entries = self._dp_tank_entries
            original_passive_bound_misses = self._passive_bound_misses
            original_semi_cont_on_level = self._semi_cont_on_level
            original_semi_cont_remainder = self._semi_cont_remainder

            # The rebuild switches the configuration to the relaxed form and
            # repoints instance state at the relaxed build; restore both even
            # when building or solving the relaxed problem raises.
            try:
                # Relax Configuration: Disable Binary Logic
                n_def = self.optim_conf["number_of_deferrable_loads"]
                self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False] * n_def
                self.optim_conf["set_deferrable_load_single_constant"] = [False] * n_def

                # Re-build Constraints (Clean Slate)
                constraints_relaxed = self.constraints[:]  # Start with base bound constraints

                # Re-apply main constraints
                self._add_main_power_balance_constraints(constraints_relaxed)
                # (Note: We reuse previous stress configs as they don't change with relaxation.
                # On a cached-problem retry they come from self._*_stress_conf, the configs
                # the cached problem was built with, see issue #1048.)
                # Guard on feature flags, matching the build block's own gating: these
                # builders also add the non-stress battery/inverter constraints, so they
                # must run whenever the feature is on, stress cost or not.
                if self.n_inv > 1 or self.plant_conf.get("inverter_is_hybrid", False):
                    self._add_hybrid_inverter_constraints(constraints_relaxed, inv_stress_conf)
                if self.optim_conf.get("set_use_battery", False):
                    self._add_battery_constraints(constraints_relaxed, batt_stress_conf)

                if self.n_inv == 1 and self.plant_conf["compute_curtailment"]:
                    constraints_relaxed.append(
                        self.vars["p_pv_curtailment"] <= self.param_pv_forecast
                    )
                if self.costfun == "self-consumption" and "SC" in self.vars:
                    constraints_relaxed.append(self.vars["SC"] <= self.param_pv_forecast)
                    constraints_relaxed.append(
                        self.vars["SC"] <= self.param_load_forecast + self.vars["p_def_sum"]
                    )

                # Re-call deferrable load constraints (Skipping binary logic due to
                # config change). The rebuilt thermal artifacts go into the LOCALS
                # used by this run's extraction; the instance attributes keep the
                # build-time artifacts paired with the cached problem (issue #1048).
                self._relaxed_rebuild = True
                predicted_temps, heating_demands, penalty_terms_total, q_inputs = (
                    self._add_deferrable_load_constraints(
                        constraints_relaxed,
                        data_opt,
                        def_total_hours,
                        def_total_timestep,
                        def_start_timestep,
                        def_end_timestep,
                        def_init_temp,
                        min_power_of_deferrable_loads,
                        p_load_gains,
                    )
                )

                # Deferrable Load Group Constraints (shared power budget only in relaxed mode)
                self._add_deferrable_group_constraints(constraints_relaxed, relaxed=True)

                # Re-build Objective
                objective_expr = self._build_objective_function(batt_stress_conf, inv_stress_conf)
                if not isinstance(penalty_terms_total, int) or penalty_terms_total != 0:
                    objective_expr.args[0] += penalty_terms_total

                if tax_settlement is not None:
                    objective_expr.args[0] += energy_tax.objective(
                        tax_settlement, *tax_flows, constraints_relaxed
                    )

                # Solve Relaxed Problem
                prob_relaxed = cp.Problem(objective_expr, constraints_relaxed)
                try:
                    self.logger.info("Solving relaxed problem...")
                    prob_relaxed.solve(solver=selected_solver, **solver_opts)

                    relaxed_ok = prob_relaxed.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]
                    if prob_relaxed.status == "user_limit" and self._has_feasible_incumbent(
                        prob_relaxed
                    ):
                        # The relaxed problem keeps the mutual-exclusion binaries, so it
                        # is a MILP too and can itself hit the time limit; a feasible
                        # incumbent is still a usable relaxed plan.
                        self.logger.info(
                            "Relaxed optimization hit the time limit; using its incumbent"
                        )
                        relaxed_ok = True
                    if relaxed_ok:
                        self.logger.info("Relaxed optimization successful!")
                        # Mark status so user knows it was relaxed
                        prob_relaxed._status = "Optimal (Relaxed)"
                    else:
                        self.logger.error(
                            f"Relaxed optimization also failed with status: {prob_relaxed.status}"
                        )
                        self._warn_deferrable_group_budgets()
                    # Use the relaxed result for this run only. self.prob keeps
                    # pointing at the clean cached problem: the relaxed solve is a
                    # one-shot rescue, never a permanent replacement (issue #1048).
                    solved_prob = prob_relaxed
                    solved_transfer_vars = self.transfer_vars
                    solved_self_discharge_vars = self.vars.get("battery_self_discharge_unserved")
                except Exception as e:
                    self.logger.error(f"Relaxed optimization crashed: {e}")

            finally:
                # 5. Restore Configuration
                self._relaxed_rebuild = False
                self.optim_conf["treat_deferrable_load_as_semi_cont"] = original_semi_cont
                self.optim_conf["set_deferrable_load_single_constant"] = original_single_const

                # Restore the instance-held references the rebuild replaced, so the
                # next run reads the cached problem's own objects (issue #1048).
                self.vars.update(original_hybrid_vars)
                for key in discharge_var_keys:
                    if key in original_discharge_vars:
                        self.vars[key] = original_discharge_vars[key]
                    else:
                        self.vars.pop(key, None)
                self.transfer_vars = original_transfer_vars
                self._dp_tank_entries = original_dp_tank_entries
                self._passive_bound_misses = original_passive_bound_misses
                self._semi_cont_on_level = original_semi_cont_on_level
                self._semi_cont_remainder = original_semi_cont_remainder
                for k, params in self.param_thermal.items():
                    if k in original_q_input_vars:
                        params["q_input_var"] = original_q_input_vars[k]
                    else:
                        params.pop("q_input_var", None)
        elif solved_prob.status == "user_limit" and (
            self._shortened_hours is None or feasible_incumbent
        ):
            # A shortened solve skips the retry above, so it must prove the incumbent here.
            extra = getattr(getattr(solved_prob, "solver_stats", None), "extra_stats", None)
            gap = getattr(extra, "mip_gap", None)
            self.logger.info(
                "Accepting time-limited solution (objective %.4g, MIP gap %s) - feasible "
                "incumbent, skipping the relaxed LP fallback.",
                solved_prob.value,
                f"{gap:.2%}" if isinstance(gap, int | float) and np.isfinite(gap) else "unknown",
            )
            # Mark it so the downstream status gate keeps this binary-respecting
            # incumbent instead of discarding it.
            solved_prob._status = "Optimal (Incumbent)"

        # Stage-timer breadcrumb: end of solve phase, start of extract phase.
        _extract_start_perf = time.perf_counter() if stage_times is not None else 0.0
        if stage_times is not None:
            stage_times["optim_solve.solve"] = _extract_start_perf - _solve_start_perf

        # Fix for Status Case: Map "optimal" -> "Optimal"
        status_raw = solved_prob.status
        self.optim_status = status_raw.title() if status_raw else "Failure"
        # The objective of the problem whose plan is published: after a relaxed
        # retry or an accepted DP re-solve that is not self.prob (#1048).
        self.solved_value = solved_prob.value

        # Helper: Ensure we return "Optimal" for tests if it was "Optimal (Relaxed)" or "Optimal_Inaccurate"
        if solved_prob.value is None or solved_prob.status not in [
            cp.OPTIMAL,
            cp.OPTIMAL_INACCURATE,
            "Optimal (Relaxed)",
            "Optimal (Incumbent)",
        ]:
            self.logger.warning("Cost function cannot be evaluated or Infeasible/Unbounded")
            if self._shortened_hours is not None:
                self.logger.warning(
                    "Shortened first timestep: check that each remaining load requirement and "
                    "window still fits; step 0 covers only the remaining time"
                )

            # Create a DataFrame with the correct index (timestamps)
            opt_tp = pd.DataFrame(index=data_opt.index)

            # explicitely set the status column so downstream functions (like get_injection_dict)
            # don't crash when trying to access or drop it.
            opt_tp["optim_status"] = self.optim_status
            if fallback_reason:
                _with_backend(opt_tp, backend, fallback_reason, _remote_columns(self))

            if stage_times is not None:
                stage_times["optim_solve.extract"] = time.perf_counter() - _extract_start_perf
            return opt_tp
        else:
            self.logger.info(
                "Total value of the Cost function = %.02f",
                solved_prob.value,
            )
            self._warn_soc_floor_missed()

        # Results Extraction
        # #610: pass the per-battery soc_init list built above, except at
        # n_batt==1 where the bare scalar is passed (byte-identical to today's
        # single-battery call, and _build_results_dataframe's own N==1 branch
        # expects a scalar here, not a 1-element list).
        soc_init_for_results = (
            soc_init_list[0] if soc_init_list is not None and self.n_batt == 1 else soc_init_list
        )
        results_df = self._build_results_dataframe(
            data_opt,
            unit_load_cost,
            unit_prod_price,
            p_load,
            p_pv if p_pv_results is None else p_pv_results,
            soc_init_for_results,
            predicted_temps,
            heating_demands,
            debug,
            q_inputs=q_inputs,
            transfer_vars=solved_transfer_vars,
            p_pv_plants=p_pv_plants,
            self_discharge_unserved_vars=solved_self_discharge_vars,
        )
        if tax_settlement is not None:
            columns = energy_tax.results(tax_settlement, *(flow.value for flow in tax_flows))
            results_df = results_df.assign(**columns)
            results_df["cost_fun_profit"] += results_df["energy_tax_refund_eur"]
        if fallback_reason:
            _with_backend(results_df, backend, fallback_reason, _remote_columns(self))
        if stage_times is not None:
            stage_times["optim_solve.extract"] = time.perf_counter() - _extract_start_perf
        return results_df

    def perform_perfect_forecast_optim(
        self, df_input_data: pd.DataFrame, days_list: pd.date_range
    ) -> pd.DataFrame:
        r"""
        Perform an optimization on historical data (perfectly known PV production).

        :param df_input_data: A DataFrame containing all the input data used for \
            the optimization, notably photovoltaics and load consumption powers.
        :type df_input_data: pandas.DataFrame
        :param days_list: A list of the days of data that will be retrieved from \
            hass and used for the optimization task. We will retrieve data from \
            now and up to days_to_retrieve days
        :type days_list: list
        :return: opt_res: A DataFrame containing the optimization results
        :rtype: pandas.DataFrame

        """
        if self.n_inv > 1:
            raise utils.InverterConfigError(
                f"number_of_inverters={self.n_inv}: perfect-optim has no PV history per "
                "inverter, so it supports one inverter only for now. Use dayahead-optim or "
                "naive-mpc-optim instead."
            )
        with self._solve_lock:
            self.logger.info("Perform optimization for perfect forecast scenario")
            # Each window is ``time_delta`` of elapsed time from a UTC midnight of days_list, not a
            # local calendar day, so a DST change inside it is just 23 or 25 local hours. A window is
            # selected by UTC instant and needs no rounding (rounding an aware local timestamp raises
            # in a repeated hour), so any history grid works, UTC or local-midnight anchored; a window
            # that does not hold all its steps, exactly one freq apart, is skipped.
            self.days_list_tz = days_list[:-1].tz_convert(self.time_zone)  # Without today
            self.opt_res = pd.DataFrame()

            # List to collect results for faster one-time concatenation
            results_list = []

            for day in self.days_list_tz:
                # Shared thermal tanks bake their forecast-dependent physics (COP,
                # thermal losses, min/max and start temperatures) in as constants when
                # the problem is built, and there is no refresh path for them. Re-using
                # the problem here would re-solve every day against the FIRST day's
                # weather, so force a rebuild - same cache bypass command_line.py
                # already applies for issue #970.
                if self.optim_conf.get("shared_thermal_tanks"):
                    self.prob = None
                self.logger.info(
                    "Solving for day: " + str(day.day) + "-" + str(day.month) + "-" + str(day.year)
                )
                day_start = day.tz_convert("UTC")
                data_tp = df_input_data.loc[
                    (df_input_data.index >= day_start)
                    & (df_input_data.index < day_start + self.time_delta)
                ].sort_index()
                steps = data_tp.index.to_series().diff().iloc[1:]
                if len(data_tp) != int(self.time_delta / self.freq) or (steps != self.freq).any():
                    self.logger.warning(
                        f"Skipping day {day} as its timestamps are missing, duplicated or irregular."
                    )
                    continue  # Skip this day and move to the next iteration

                p_pv = data_tp[self.var_pv].values
                p_load = data_tp[self.var_load_new].values
                unit_load_cost = data_tp[self.var_load_cost].values  # currency/kWh
                unit_prod_price = data_tp[self.var_prod_price].values  # currency/kWh

                # Call optimization function
                # The new CVXPY implementation will re-use the problem structure automatically
                opt_tp = self.perform_optimization(
                    data_tp, p_pv, p_load, unit_load_cost, unit_prod_price
                )

                results_list.append(opt_tp)

            # Concatenate all results at once (Much faster than appending inside the loop)
            if results_list:
                self.opt_res = pd.concat(results_list, axis=0)
            else:
                self.opt_res = pd.DataFrame()

            return self.opt_res

    def perform_dayahead_forecast_optim(
        self,
        df_input_data: pd.DataFrame,
        p_pv: pd.Series,
        p_load: pd.Series,
        soc_init: float | list | None = None,
        soc_final: float | list | None = None,
        stage_times: dict[str, float] | None = None,
        current_period_peak: float | list | None = None,
        p_pv_plants: pd.DataFrame | None = None,
        pv_plant_inverters: list | None = None,
    ) -> pd.DataFrame:
        r"""
        Perform a day-ahead optimization task using real forecast data. \
        This type of optimization is intented to be launched once a day.

        :param df_input_data: A DataFrame containing all the input data used for \
            the optimization, notably the unit load cost for power consumption.
        :type df_input_data: pandas.DataFrame
        :param p_pv: The forecasted PV power production.
        :type p_pv: pandas.DataFrame
        :param p_load: The forecasted Load power consumption. This power should \
            not include the power from the deferrable load that we want to find.
        :type p_load: pandas.DataFrame
        :param soc_init: Optional initial battery SOC for the optimization, as a \
            single float (broadcast to every battery) or a list of exactly \
            ``number_of_batteries`` entries for a per-battery initial SOC. \
            When ``None`` (the default), falls back to ``soc_final`` if set, \
            otherwise to ``battery_target_state_of_charge`` from the plant config.
        :type soc_init: float | list, optional
        :param soc_final: Optional final battery SOC for the optimization, as a \
            single float (broadcast to every battery) or a list of exactly \
            ``number_of_batteries`` entries for a per-battery final SOC. \
            When ``None`` (the default), falls back to ``soc_init`` if set, \
            otherwise to ``battery_target_state_of_charge``. Passing an explicit \
            ``soc_final`` distinct from ``soc_init`` is required to plan a \
            net battery charge / discharge across the horizon — notably when \
            ``set_battery_first_priority`` is enabled and the horizon starts \
            at a high SOC.
        :type soc_final: float | list, optional
        :param stage_times: Optional dict to record nested sub-stage timings
            (``optim_solve.build`` / ``optim_solve.solve`` / ``optim_solve.extract``).
        :type stage_times: dict, optional
        :param current_period_peak: Optional peak grid import (in Watts) already \
            incurred in the current billing period. When the capacity tariff \
            (``capacity_cost_per_kw`` > 0) is active, the planned import peak is \
            floored at this value, so importing up to the already-paid peak is free \
            (only NEW peaks above it are priced). Mirrors the MPC path; without it \
            the dayahead solver minimises the absolute peak and ignores the floor. \
            With several capacity components (a list ``capacity_cost_per_kw``), \
            one value per component.
        :type current_period_peak: float | list, optional
        :param p_pv_plants: Optional per-plant split of ``p_pv`` (``P_PV_plant{j}`` \
            columns, same length as ``p_pv``), written to the results next to ``P_PV``. \
            Diagnostic only; ``None`` (the default) leaves the results unchanged.
        :type p_pv_plants: pandas.DataFrame, optional
        :param pv_plant_inverters: Optional inverter number of each ``p_pv_plants`` \
            column (``Forecast.get_pv_plant_inverters``), used only above one inverter \
            to build the PV of each inverter. ``None`` (the default) is right at one \
            inverter.
        :type pv_plant_inverters: list, optional
        :return: opt_res: A DataFrame containing the optimization results
        :rtype: pandas.DataFrame

        """
        self.logger.info(
            f"Perform optimization for the day-ahead with soc_init: {soc_init}, soc_final: {soc_final}"
        )

        # Extract cost arrays (ensure they are flat numpy arrays)
        unit_load_cost = df_input_data[self.var_load_cost].values
        unit_prod_price = df_input_data[self.var_prod_price].values

        # Call optimization function
        # Note: .ravel() ensures 1D arrays, compatible with cvxpy Parameter shapes
        self.opt_res = self.perform_optimization(
            df_input_data,
            p_pv.values.ravel(),
            p_load.values.ravel(),
            unit_load_cost,
            unit_prod_price,
            soc_init=soc_init,
            soc_final=soc_final,
            current_period_peak=current_period_peak,
            stage_times=stage_times,
            p_pv_plants=p_pv_plants,
            pv_plant_inverters=pv_plant_inverters,
        )
        return self.opt_res

    def perform_naive_mpc_optim(
        self,
        df_input_data: pd.DataFrame,
        p_pv: pd.Series,
        p_load: pd.Series,
        prediction_horizon: int,
        soc_init: float | list | None = None,
        soc_final: float | list | None = None,
        soc_target: float | list | None = None,
        soc_target_timestep: int | list | None = None,
        current_period_peak: float | None = None,
        capacity_charge_window: list | None = None,
        capacity_charge_consideration: list | None = None,
        capacity_charge_current_interval_history: list | None = None,
        def_total_hours: list | None = None,
        def_total_timestep: list | None = None,
        def_start_timestep: list | None = None,
        def_end_timestep: list | None = None,
        stage_times: dict[str, float] | None = None,
        battery_availability: float | list | None = None,
        battery_discharge_energy_max: float | list | None = None,
        def_availability: float | list | None = None,
        p_pv_plants: pd.DataFrame | None = None,
        pv_plant_inverters: list | None = None,
        battery_discharge_availability: float | list | None = None,
        soc_floor: list | None = None,
        first_time_step_effective_time: str | None = None,
        first_time_step_elapsed_import: float | None = None,
    ) -> pd.DataFrame:
        r"""
        Perform a naive approach to a Model Predictive Control (MPC). \
        This implementaion is naive because we are not using the formal formulation \
        of a MPC. Only the sense of a receiding horizon is considered here. \
        This optimization is more suitable for higher optimization frequency, ex: 5min.

        :param df_input_data: A DataFrame containing all the input data used for \
            the optimization, notably the unit load cost for power consumption.
        :type df_input_data: pandas.DataFrame
        :param p_pv: The forecasted PV power production.
        :type p_pv: pandas.DataFrame
        :param p_load: The forecasted Load power consumption. This power should \
            not include the power from the deferrable load that we want to find.
        :type p_load: pandas.DataFrame
        :param prediction_horizon: The prediction horizon of the MPC controller in number \
            of optimization time steps.
        :type prediction_horizon: int
        :param soc_init: The initial battery SOC for the optimization, as a single \
            float (broadcast to every battery) or a list of exactly \
            ``number_of_batteries`` entries for a per-battery initial SOC. This \
            parameter is optional, if not given soc_init = soc_final = soc_target \
            from the configuration file.
        :type soc_init: float | list
        :param soc_final: The final battery SOC for the optimization, as a single \
            float (broadcast to every battery) or a list of exactly \
            ``number_of_batteries`` entries for a per-battery final SOC. This \
            parameter is optional, if not given soc_init = soc_final = soc_target \
            from the configuration file.
        :type soc_final: float | list
        :param soc_target: An optional intermediate minimum battery SOC (fraction in [0, 1]) that \
            must be reached by ``soc_target_timestep``, after which the battery is free to \
            discharge again. When ``None`` (the default) no intermediate target is imposed and \
            behaviour is unchanged. See issue #553. A list gives one target per battery \
            (``None`` = no target for that battery).
        :type soc_target: float | list
        :param soc_target_timestep: The 0-based horizon timestep by which ``soc_target`` must be \
            met. The index refers to the SoC *after* that timestep's flow. Defaults to the last \
            timestep when ``soc_target`` is given but this is ``None``. Ignored when \
            ``soc_target`` is ``None``. Per battery as a list; a ``None`` entry puts \
            that battery's target at its last available timestep.
        :type soc_target_timestep: int | list
        :param current_period_peak: Optional peak grid import (in Watts) already \
            incurred during the current billing period. When the capacity charge \
            (``capacity_cost_per_kw`` > 0) is active, the planned import peak is \
            floored at this value so the optimization does not spend battery or \
            deferrable flexibility shaving below a peak already locked in for the \
            billing period. When ``capacity_charge_interval_timesteps`` > 1 (issue #540), \
            this MUST be expressed in the SAME metric the epigraph then prices: \
            the highest already-COMPLETED clocked tariff-interval AVERAGE import \
            power, not the maximum instantaneous or per-native-timestep import - \
            the currently open interval belongs in \
            ``capacity_charge_current_interval_history``, not here. \
            ``None`` / 0 (the default) prices the full horizon peak, \
            identical to omitting it. Ignored when ``capacity_cost_per_kw`` is 0. \
            When ``capacity_cost_per_kw`` is a list of K rates (issue #540 Part B) \
            this must be a list of exactly K entries, one incumbent per component; \
            a non-list or wrong-length value is dropped for every component with a \
            warning, never partially applied. \
            Runtime-only; only used by naive-mpc-optim. See issues #623 / #540.
        :type current_period_peak: float | list
        :param capacity_charge_window: Optional per-timestep demand-window mask for \
            the capacity charge: a list of weights in [0, 1] of length \
            ``prediction_horizon``, aligned like ``load_cost_forecast``. At \
            ``capacity_charge_interval_timesteps == 1`` it applies per native timestep; \
            at ``N > 1`` the weight at each completed tariff-interval endpoint scales \
            that interval's average, so tariff-window boundaries should align with \
            measurement-interval boundaries. The caller owns the business-day / \
            holiday / season calendar. ``None`` (the default) prices every \
            timestep/interval, identical to omitting it. Ignored when \
            ``capacity_cost_per_kw`` is 0. When ``capacity_cost_per_kw`` is a list \
            of K rates (issue #540 Part B) this must be a list of exactly K \
            independent ``prediction_horizon``-length masks, one per component; a \
            non-list or wrong-length outer value is dropped for every component \
            with a warning. Runtime-only; only used by naive-mpc-optim. \
            See issues #623 / #540.
        :type capacity_charge_window: list
        :param capacity_charge_consideration: Optional per-timestep MPC capacity \
            consideration weight for the capacity charge: a list of weights in [0, 1] \
            of length ``prediction_horizon``, aligned like ``capacity_charge_window``. \
            SEPARATE from ``capacity_charge_window`` (tariff eligibility): this weight \
            controls whether an otherwise tariff-eligible prospective timestep \
            participates in THIS solve's prospective capacity peak, e.g. excluding a \
            later, still fully replannable recurrence of a demand window while \
            considering a nearer, about-to-be-committed occurrence. It can only narrow \
            what ``capacity_charge_window`` already allows, never widen it. Ordinary usage \
            is expected to be 0/1 (considered or not); this is not a fractional \
            billing discount or a probability. Never scales or erases \
            ``current_period_peak`` (realised billing history). An excluded timestep \
            stays tariff-eligible and only its capacity contribution is removed, so it \
            becomes comparatively attractive for import/charging in this solve. \
            ``None`` (the default) \
            considers every tariff-eligible timestep/interval, identical to omitting \
            it - the existing #1066/#1079 behaviour is unchanged. Ignored when \
            ``capacity_cost_per_kw`` is 0. When ``capacity_cost_per_kw`` is a list \
            of K rates (issue #540 Part B) this must be a list of exactly K \
            independent ``prediction_horizon``-length weight vectors, one per \
            component. Runtime-only; only used by naive-mpc-optim. See issue #540.
        :type capacity_charge_consideration: list
        :param capacity_charge_current_interval_history: Optional list of the AVERAGE \
            positive grid-import power (Watts, oldest -> newest) for each native \
            optimisation timestep already elapsed in the currently open tariff \
            measurement interval - the same per-timestep quantity ``P_grid_pos`` \
            itself represents (or an exactly equivalent energy-derived average), \
            NOT an arbitrary instantaneous sensor snapshot. Only meaningful when \
            ``capacity_charge_interval_timesteps`` > 1. Its length (0.. \
            ``capacity_charge_interval_timesteps - 1``) encodes how far the horizon \
            start (t0) sits into the open interval. The caller owns clock/calendar \
            alignment; EMHASS does not compute timezone, season or wall-clock rules. \
            ``None`` (the default) is treated as an empty history (t0 assumed to sit \
            on an interval boundary). At ``capacity_cost_per_kw`` <= 0 or \
            ``capacity_charge_interval_timesteps`` == 1 this value is never inspected \
            or validated - the plain per-timestep epigraph applies unchanged. \
            When ``capacity_cost_per_kw`` is a list of K rates (issue #540 Part B) \
            this must be a list of exactly K independent histories, one per \
            component, each against that component's own \
            ``capacity_charge_interval_timesteps``. \
            Runtime-only; only used by naive-mpc-optim (never populated by \
            dayahead-optim/perfect-optim). See issue #540.
        :type capacity_charge_current_interval_history: list
        :param def_total_timestep: The functioning timesteps for this iteration for each deferrable load. \
            (For continuous deferrable loads: functioning timesteps at nominal power)
        :type def_total_timestep: list
        :param def_total_hours: The functioning hours for this iteration for each deferrable load. \
            (For continuous deferrable loads: functioning hours at nominal power)
        :type def_total_hours: list
        :param def_start_timestep: The timestep as from which each deferrable load is allowed to operate.
        :type def_start_timestep: list
        :param def_end_timestep: The timestep before which each deferrable load should operate.
        :type def_end_timestep: list
        :param battery_availability: Optional per-battery availability, a fraction in \
            [0, 1] per timestep that scales the battery's power limits (0 = not \
            connected, SOC frozen). See ``_normalize_battery_availability``.
        :type battery_availability: float | list, optional
        :param battery_discharge_energy_max: Optional per-battery cap (Wh, battery \
            side) on the energy the battery may deliver over the horizon.
        :type battery_discharge_energy_max: float | list, optional
        :param def_availability: Optional per-deferrable-load availability, a \
            fraction in [0, 1] per timestep that scales the load's power ceiling \
            (0 = the load must not run). See ``_apply_def_availability``.
        :type def_availability: float | list, optional
        :param p_pv_plants: Optional per-plant split of ``p_pv`` (``P_PV_plant{j}`` \
            columns, same length as ``p_pv``). It is sliced to ``prediction_horizon`` \
            like ``p_pv`` and written to the results next to ``P_PV``. Diagnostic only; \
            ``None`` (the default) leaves the results unchanged.
        :type p_pv_plants: pandas.DataFrame, optional
        :param pv_plant_inverters: Optional inverter number of each ``p_pv_plants`` \
            column (``Forecast.get_pv_plant_inverters``), used only above one inverter \
            to build the PV of each inverter. It is passed through unsliced. \
            ``None`` (the default) is right at one inverter.
        :type pv_plant_inverters: list, optional
        :param battery_discharge_availability: Optional per-battery fraction in \
            [0, 1] per timestep that scales only the discharge power limit (0 = \
            may not discharge, charging still allowed). Same shapes as \
            ``battery_availability``, and multiplied with it.
        :type battery_discharge_availability: float | list, optional
        :param soc_floor: Optional per-battery minimum SoC per timestep, a list of \
            fractions in [0, 1] for each battery (``None`` for no floor; with one \
            battery a flat list is its series). It is a soft floor: a miss is \
            priced, never infeasible. A run that starts under it keeps that \
            shortfall and holds at ``soc_init``. See ``_soc_floor_energy``.
        :type soc_floor: list, optional
        :return: opt_res: A DataFrame containing the optimization results
        :rtype: pandas.DataFrame

        """
        self.logger.info("Perform an iteration of a naive MPC controller")

        if prediction_horizon < 5:
            self.logger.error(
                "Set the MPC prediction horizon to at least 5 times the optimization time step"
            )
            return pd.DataFrame()

        # Verify compatibility with Fixed Problem Size (Define Once Architecture)
        if prediction_horizon != self.num_timesteps:
            self.logger.warning(
                f"MPC Prediction Horizon ({prediction_horizon}) does not match the initialized "
                f"optimization window ({self.num_timesteps}). "
                "This may cause shape mismatch errors in the solver."
            )

        # Slice data to horizon
        subset_data = copy.deepcopy(df_input_data).iloc[:prediction_horizon]

        # Extract inputs as arrays
        # Note: We must ensure p_pv and p_load are sliced exactly like df_input_data
        p_pv_slice = p_pv.iloc[:prediction_horizon].values.ravel()
        p_pv_plants_slice = (
            p_pv_plants.iloc[:prediction_horizon] if p_pv_plants is not None else None
        )
        p_load_slice = p_load.iloc[:prediction_horizon].values.ravel()
        unit_load_cost = subset_data[self.var_load_cost].values
        unit_prod_price = subset_data[self.var_prod_price].values

        # Call optimization function
        self.opt_res = self.perform_optimization(
            subset_data,
            p_pv_slice,
            p_load_slice,
            unit_load_cost,
            unit_prod_price,
            soc_init=soc_init,
            soc_final=soc_final,
            soc_target=soc_target,
            soc_target_timestep=soc_target_timestep,
            current_period_peak=current_period_peak,
            capacity_charge_window=capacity_charge_window,
            capacity_charge_consideration=capacity_charge_consideration,
            capacity_charge_current_interval_history=capacity_charge_current_interval_history,
            def_total_hours=def_total_hours,
            def_total_timestep=def_total_timestep,
            def_start_timestep=def_start_timestep,
            def_end_timestep=def_end_timestep,
            stage_times=stage_times,
            battery_availability=battery_availability,
            battery_discharge_energy_max=battery_discharge_energy_max,
            def_availability=def_availability,
            p_pv_plants=p_pv_plants_slice,
            pv_plant_inverters=pv_plant_inverters,
            battery_discharge_availability=battery_discharge_availability,
            soc_floor=soc_floor,
            first_time_step_effective_time=first_time_step_effective_time,
            first_time_step_elapsed_import=first_time_step_elapsed_import,
        )
        return self.opt_res

    @staticmethod
    def validate_def_timewindow(
        start: int, end: int, min_steps: int, window: int, is_sequence: bool = False
    ) -> tuple[int, int, str]:
        r"""
        Helper function to validate (and if necessary: correct) the defined optimization window of a deferrable load.

        :param start: Start timestep of the optimization window of the deferrable load
        :type start: int
        :param end: End timestep of the optimization window of the deferrable load
        :type end: int
        :param min_steps: Minimal number of usable timesteps the window must contain:
            derived from the operating hours for regular loads, or from the
            (horizon-clamped) sequence length for sequence loads
        :type min_steps: int
        :param window: Total number of timesteps in the optimization window
        :type window: int
        :param is_sequence: True when min_steps was derived from a sequence load's
            power-sequence length rather than from operating hours/timesteps. Selects
            the wording of the short-timeframe warning.
        :type is_sequence: bool
        :return: start_validated: Validated start timestep of the optimization window of the deferrable load
        :rtype: int
        :return: end_validated: Validated end timestep of the optimization window of the deferrable load
        :rtype: int
        :return: warning: Any warning information to be returned from the validation steps
        :rtype: string

        """
        start_validated = 0
        end_validated = 0
        warning = None
        # An end of 0 or less means no end limit, so a start inside the window still applies
        if 1 <= start < window and end <= 0:
            end = window
        # Verify that start <= end
        if start <= end or start <= 0 or end <= 0:
            # start and end should be within the optimization timewindow [0, window]
            start_validated = max(0, min(window, start))
            end_validated = max(0, min(window, end))
            if end_validated > 0:
                # If the available timeframe is shorter than the number of timesteps the load needs (min_steps: from the operating hours, or the sequence length for a sequence load), issue a warning.
                if (end_validated - start_validated) < min_steps:
                    if is_sequence:
                        warning = (
                            f"Available timeframe ({end_validated - start_validated} timesteps) is "
                            f"shorter than the load's power sequence ({min_steps} timesteps). "
                            "Optimization will fail."
                        )
                    else:
                        warning = "Available timeframe is shorter than the specified number of hours to operate. Optimization will fail."
        else:
            warning = "Invalid timeframe for deferrable load (start timestep is not <= end timestep). Continuing optimization without timewindow constraint."
        return start_validated, end_validated, warning
