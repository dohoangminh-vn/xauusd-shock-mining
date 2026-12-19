"""Feature registry — the single list of planned features and their ablation group (implemented).

Owner of the CONTENT: TV3 — Nguyễn Tiến Ngọc Khánh (24022363). Add / rename / remove features
here first; builders, tests, ablation and the report table all read this list.
Rules: every feature is causal (uses bars <= t) and scale-invariant (no raw USD differences).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.config import (
    ATR_LONG_WINDOW,
    ATR_SHORT_WINDOW,
    ATR_WINDOW,
    BOLLINGER_WINDOW,
    EFFICIENCY_RATIO_WINDOW,
    FEATURE_GROUP_NAMES,
    PARKINSON_WINDOW,
    RET_STD_WINDOWS,
    SELECTED_FEATURES_PATH,
    VOLUME_WINDOW,
    ZSCORE_WINDOW,
)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: str
    formula: str


_W_S, _W_L = RET_STD_WINDOWS

FEATURE_REGISTRY: Tuple[FeatureSpec, ...] = (
    # --- Group 1: multi-scale volatility & squeeze/expansion -------------------------------
    FeatureSpec("range_atr", "volatility_multiscale", f"(H_t - L_t) / ATR_{ATR_WINDOW}(t-1)"),
    FeatureSpec("atr_ratio_short_long", "volatility_multiscale", f"ATR_{ATR_SHORT_WINDOW}(t) / ATR_{ATR_LONG_WINDOW}(t)"),
    FeatureSpec(f"ret_std_{_W_S}", "volatility_multiscale", f"std(r_(t-{_W_S}+1..t))"),
    FeatureSpec(f"ret_std_{_W_L}", "volatility_multiscale", f"std(r_(t-{_W_L}+1..t))"),
    FeatureSpec("bb_width", "volatility_multiscale", f"4 * std(C, {BOLLINGER_WINDOW}) / SMA(C, {BOLLINGER_WINDOW})"),
    FeatureSpec("parkinson_vol", "volatility_multiscale",
                f"sqrt(mean(ln(H/L)^2, {PARKINSON_WINDOW}) / (4 ln 2))"),
    # --- Group 2: candle structure & micro-momentum ----------------------------------------
    FeatureSpec("abs_ret_z", "price_action_momentum", f"|r_t - mean(r, {ZSCORE_WINDOW})| / std(r, {ZSCORE_WINDOW}) (window ends t-1)"),
    FeatureSpec("body_ratio", "price_action_momentum", "|C - O| / (H - L)"),
    FeatureSpec("wick_asymmetry", "price_action_momentum", "(upper_wick - lower_wick) / (H - L)"),
    FeatureSpec("same_sign_run", "price_action_momentum", "signed count of consecutive same-direction candles up to t"),
    FeatureSpec("past_efficiency", "price_action_momentum",
                f"|C_t - C_(t-{EFFICIENCY_RATIO_WINDOW})| / sum |dC| over last {EFFICIENCY_RATIO_WINDOW} bars"),
    # --- Group 3: tick-volume dynamics -------------------------------------------------------
    FeatureSpec("volume_ratio", "tick_volume_dynamics", f"V_t / mean(V_(t-{VOLUME_WINDOW}..t-1))"),
    FeatureSpec("volume_tod_ratio", "tick_volume_dynamics", "V_t / median_train(V | same UTC time-of-day)"),
    FeatureSpec("volume_z", "tick_volume_dynamics", f"(V_t - mean(V, {VOLUME_WINDOW})) / std(V, {VOLUME_WINDOW}) (window ends t-1)"),
    FeatureSpec("volume_range_divergence", "tick_volume_dynamics", "log(volume_ratio) - log(range_atr)"),
    # --- Group 4: temporal & session context -------------------------------------------------
    FeatureSpec("hour_sin", "temporal_session_context", "sin(2 pi (hour + minute/60) / 24)"),
    FeatureSpec("hour_cos", "temporal_session_context", "cos(2 pi (hour + minute/60) / 24)"),
    FeatureSpec("day_of_week", "temporal_session_context", "0 = Monday .. 4 = Friday"),
    FeatureSpec("is_overlap_session", "temporal_session_context", "1 if session == London_NY_Overlap"),
)


def all_feature_names() -> List[str]:
    return [spec.name for spec in FEATURE_REGISTRY]


def get_feature_group_map() -> Dict[str, List[str]]:
    """``{group: [feature, ...]}`` in ``FEATURE_GROUP_NAMES`` order (used by Ablation)."""
    return {g: [s.name for s in FEATURE_REGISTRY if s.group == g] for g in FEATURE_GROUP_NAMES}


def selected_or_all_features() -> List[str]:
    """Features chosen by ``select_features_on_train`` if saved, else every registered feature."""
    if SELECTED_FEATURES_PATH.exists():
        from src.utils.io import load_json

        return list(load_json(SELECTED_FEATURES_PATH)["selected"])
    return all_feature_names()
