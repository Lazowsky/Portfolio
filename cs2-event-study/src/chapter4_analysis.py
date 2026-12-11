#!/usr/bin/env python3
"""Steam market event-study analysis with cached data and explicit quality checks."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import shutil
import sys
import textwrap
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from playwright.async_api import BrowserContext, Page, async_playwright
from scipy import stats

APP_ID = 730

ESTIMATION = (-134, -15)
SELECTION_PRE120 = (-120, -1)
CHART_WINDOW = (-14, 30)
WINDOWS: dict[str, tuple[int, int]] = {
    "anticipation": (-14, -1),
    "immediate": (0, 1),
    "main": (0, 7),
    "persistence": (0, 30),
}

ROLE_ORDER = {
    "treatment": 0,
    "control": 1,
    "substitution": 1,
    "neutral_control": 2,
    "covert_input": 0,
    "gold_output": 1,
    "classif_propagation": 2,
}


@dataclass(frozen=True)
class Paths:
    root: Path
    raw_cache: Path
    processed_cache: Path
    tables: Path
    charts: Path
    events: Path


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent(
            """
            Download Steam price histories for the configured research sample,
            then run the event-study analysis.

            Standard run:
                python chapter4_analysis.py

            Refresh Steam histories:
                python chapter4_analysis.py --refresh

            Analyze cached observations (without Chromium):
                python chapter4_analysis.py --analysis-only

            Run mathematical checks without Steam:
                python chapter4_analysis.py --self-test
            """
        ),
    )
    parser.add_argument(
        "--config",
        default=str(script_dir / "study_config.csv"),
        help="CSV defining the sample, events and group roles.",
    )
    parser.add_argument(
        "--output",
        default=str(script_dir / "chapter4_results"),
        help="Output directory.",
    )
    parser.add_argument(
        "--profile",
        default=str(script_dir / ".steam_browser_profile"),
        help="Local persistent Chromium profile for Steam authentication.",
    )
    parser.add_argument(
        "--steam-currency",
        choices=["PLN", "USD"],
        default="PLN",
        help=(
            "Currency returned by Steam. Default: PLN. "
            "For USD histories, NBP conversion is skipped."
        ),
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore cached Steam histories and download again.",
    )
    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help="Use raw_cache without launching Chromium.",
    )
    parser.add_argument(
        "--no-login-prompt",
        action="store_true",
        help="Skip the interactive login confirmation.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=1.8,
        help="Minimum delay between Steam requests in seconds.",
    )
    parser.add_argument(
        "--strict-quality",
        action="store_true",
        help="Stop if any series fails the predefined quality criteria.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run mathematical checks on synthetic data and exit.",
    )
    return parser.parse_args()


def make_paths(root: Path) -> Paths:
    p = Paths(
        root=root,
        raw_cache=root / "raw_cache",
        processed_cache=root / "processed_cache",
        tables=root / "tables",
        charts=root / "charts",
        events=root / "events",
    )
    for folder in [p.root, p.raw_cache, p.processed_cache, p.tables, p.charts, p.events]:
        folder.mkdir(parents=True, exist_ok=True)
    return p


def safe_stem(text: str) -> str:
    cleaned = "".join(c if c.isalnum() else "_" for c in text)
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    return f"{cleaned[:70]}__{digest}"


def validate_config(config: pd.DataFrame) -> pd.DataFrame:
    required = {
        "event_id",
        "event_name",
        "event_date",
        "event_category",
        "expectation_structure",
        "role",
        "segment",
        "match_id",
        "item",
        "thinly_traded",
        "secondary_event_date",
        "secondary_event_label",
    }
    missing = required - set(config.columns)
    if missing:
        raise ValueError(f"Missing configuration columns: {sorted(missing)}")

    df = config.copy()
    df["event_date"] = pd.to_datetime(df["event_date"], errors="raise").dt.normalize()
    df["secondary_event_date"] = pd.to_datetime(
        df["secondary_event_date"], errors="coerce"
    ).dt.normalize()
    df["thinly_traded"] = pd.to_numeric(df["thinly_traded"], errors="raise").astype(int)

    if df.duplicated(subset=["event_id", "role", "match_id", "item"]).any():
        dup = df.loc[
            df.duplicated(subset=["event_id", "role", "match_id", "item"], keep=False),
            ["event_id", "role", "match_id", "item"],
        ]
        raise ValueError(f"Duplicate configuration entries:\n{dup.to_string(index=False)}")

    expected_obs = 66
    expected_unique = 62
    if len(df) != expected_obs or df["item"].nunique() != expected_unique:
        raise ValueError(
            "Configuration does not match the research sample: "
            f"expected {expected_obs} event-item observations and {expected_unique} "
            f"unique series, received {len(df)} and {df['item'].nunique()}."
        )

    return df


def normalise_steam_history(prices: list[list[Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for entry in prices:
        if not isinstance(entry, list) or len(entry) < 3:
            continue
        timestamp_raw, price_raw, volume_raw = entry[:3]
        timestamp_text = str(timestamp_raw).strip()
        if ": +" in timestamp_text:
            timestamp_text = timestamp_text.replace(": +", ":00 +")
        elif ": -" in timestamp_text:
            timestamp_text = timestamp_text.replace(": -", ":00 -")

        timestamp = pd.to_datetime(
            timestamp_text,
            errors="coerce",
            utc=True,
            format="mixed",
        )
        price = pd.to_numeric(price_raw, errors="coerce")
        volume = pd.to_numeric(
            str(volume_raw).replace(",", "").replace(" ", ""), errors="coerce"
        )
        if pd.isna(timestamp) or pd.isna(price):
            continue
        rows.append(
            {
                "timestamp_utc": timestamp,
                "price_median_source": float(price),
                "volume": int(volume) if not pd.isna(volume) else 0,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Steam returned no valid historical observations.")
    return (
        df.sort_values("timestamp_utc")
        .drop_duplicates(subset=["timestamp_utc"], keep="last")
        .reset_index(drop=True)
    )


def aggregate_daily(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    # Steam historical daily observations are timestamped with timezone information.
    # Normalising in UTC gives one stable calendar convention across all events.
    df["date"] = df["timestamp_utc"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    daily = (
        df.groupby("date", as_index=False)
        .agg(
            price_median_source=("price_median_source", "median"),
            source_price_min=("price_median_source", "min"),
            source_price_max=("price_median_source", "max"),
            volume=("volume", "sum"),
            source_observations=("price_median_source", "size"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    return daily


class SteamDownloader:
    def __init__(
        self,
        profile_dir: Path,
        cache_dir: Path,
        request_delay: float,
        no_login_prompt: bool,
    ) -> None:
        self.profile_dir = profile_dir
        self.cache_dir = cache_dir
        self.request_delay = max(0.5, float(request_delay))
        self.no_login_prompt = no_login_prompt
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def cache_path(self, item: str) -> Path:
        return self.cache_dir / f"steam_{safe_stem(item)}.json"

    async def _fetch_one(self, page: Page, item: str) -> dict[str, Any]:
        history_url = (
            "https://steamcommunity.com/market/pricehistory/"
            f"?appid={APP_ID}&market_hash_name={quote(item, safe='')}"
        )
        result = await page.evaluate(
            """async (url) => {
                const response = await fetch(url, {
                    method: "GET",
                    credentials: "include",
                    headers: {"Accept": "application/json"}
                });
                return {
                    status: response.status,
                    ok: response.ok,
                    text: await response.text()
                };
            }""",
            history_url,
        )
        if not result["ok"]:
            raise RuntimeError(f"HTTP {result['status']}")
        try:
            payload = json.loads(result["text"])
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Steam returned a non-JSON response: " + result["text"][:200]
            ) from exc
        if not payload.get("success"):
            raise RuntimeError("Steam zwrocil success=false")
        prices = payload.get("prices")
        if not isinstance(prices, list) or not prices:
            raise RuntimeError("Steam returned an empty price history")
        return payload

    async def download(self, items: list[str], refresh: bool) -> None:
        to_download = [
            item for item in items if refresh or not self.cache_path(item).exists()
        ]
        if not to_download:
            print("Steam: all required histories are already cached.")
            return

        print(
            f"Steam histories to download: {len(to_download)} z {len(items)} unikalnych serii."
        )
        async with async_playwright() as p:
            context: BrowserContext = await p.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir), headless=False
            )
            page = context.pages[0] if context.pages else await context.new_page()
            await page.goto("https://steamcommunity.com/market/", wait_until="domcontentloaded")

            if not self.no_login_prompt:
                print(
                    "\nSign in to Steam in the open Chromium window "
                    "and open the Community Market."
                )
                await asyncio.to_thread(
                    input,
                    'When ready, return here and press Enter...',
                )

            failures: list[tuple[str, str]] = []
            try:
                for idx, item in enumerate(to_download, start=1):
                    print(f"[{idx}/{len(to_download)}] {item}")
                    last_error = ""
                    payload: dict[str, Any] | None = None
                    for attempt in range(1, 6):
                        try:
                            payload = await self._fetch_one(page, item)
                            break
                        except Exception as exc:  # network/API failures require retry
                            last_error = str(exc)
                            if attempt == 5:
                                break
                            backoff = min(30.0, 2.0**attempt) + random.uniform(0.2, 0.8)
                            print(
                                f"  error ({last_error}); ponawiam probe {attempt + 1}/5"
                            )
                            await asyncio.sleep(backoff)

                    if payload is None:
                        failures.append((item, last_error))
                        continue

                    wrapped = {
                        "item": item,
                        "appid": APP_ID,
                        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                        "payload": payload,
                    }
                    self.cache_path(item).write_text(
                        json.dumps(wrapped, ensure_ascii=False), encoding="utf-8"
                    )
                    await asyncio.sleep(
                        self.request_delay + random.uniform(0.15, 0.65)
                    )
            finally:
                await context.close()

        if failures:
            details = "\n".join(f"- {item}: {err}" for item, err in failures)
            raise RuntimeError(
                "Some Steam histories could not be downloaded. "
                "Analysis stopped to avoid incomplete input data:\n" + details
            )


def load_daily_cache(items: Iterable[str], paths: Paths) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for item in sorted(set(items)):
        raw_path = paths.raw_cache / f"steam_{safe_stem(item)}.json"
        if not raw_path.exists():
            missing.append(item)
            continue
        wrapped = json.loads(raw_path.read_text(encoding="utf-8"))
        payload = wrapped.get("payload", wrapped)
        prices = payload.get("prices")
        if not isinstance(prices, list) or not prices:
            raise RuntimeError(f"Invalid Steam cache for: {item}")
        raw = normalise_steam_history(prices)
        daily = aggregate_daily(raw)
        result[item] = daily
        daily.to_csv(
            paths.processed_cache / f"daily_source_{safe_stem(item)}.csv", index=False
        )
    if missing:
        raise FileNotFoundError(
            "Missing cached histories:\n" + "\n".join(f"- {x}" for x in missing)
        )
    return result


class NBPConverter:
    """Historical NBP Table A USD/PLN mid rates with local cache."""

    API = "https://api.nbp.pl/api/exchangerates/rates/a/usd/{start}/{end}/?format=json"

    def __init__(self, cache_file: Path) -> None:
        self.cache_file = cache_file

    @staticmethod
    def _chunks(start: pd.Timestamp, end: pd.Timestamp, days: int = 90):
        cur = start.normalize()
        end = end.normalize()
        while cur <= end:
            chunk_end = min(cur + pd.Timedelta(days=days - 1), end)
            yield cur, chunk_end
            cur = chunk_end + pd.Timedelta(days=1)

    def _load_cache(self) -> pd.DataFrame:
        if not self.cache_file.exists():
            return pd.DataFrame(columns=["rate_date", "pln_per_usd"])
        df = pd.read_csv(self.cache_file, parse_dates=["rate_date"])
        return df.drop_duplicates("rate_date").sort_values("rate_date")

    def _fetch_range(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for a, b in self._chunks(start, end):
            url = self.API.format(start=a.date().isoformat(), end=b.date().isoformat())
            response = requests.get(
                url,
                timeout=30,
                headers={"Accept": "application/json", "User-Agent": "chapter4-thesis-analysis/1.0"},
            )
            if response.status_code == 404:
                continue
            response.raise_for_status()
            payload = response.json()
            for rate in payload.get("rates", []):
                rows.append(
                    {
                        "rate_date": pd.Timestamp(rate["effectiveDate"]),
                        "pln_per_usd": float(rate["mid"]),
                    }
                )
        if not rows:
            raise RuntimeError("NBP returned no USD/PLN exchange rates.")
        return pd.DataFrame(rows).drop_duplicates("rate_date").sort_values("rate_date")

    def get_rates(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        # Fetch a buffer before the first observation so weekends/holidays can use
        # the latest preceding published NBP rate.
        requested_start = start.normalize() - pd.Timedelta(days=14)
        requested_end = end.normalize()
        cache = self._load_cache()

        need_fetch = cache.empty
        if not cache.empty:
            need_fetch = (
                cache["rate_date"].min() > requested_start
                or cache["rate_date"].max() < requested_end
            )

        if need_fetch:
            fresh = self._fetch_range(requested_start, requested_end)
            # Avoid concatenating an empty/all-NA cache (and the related pandas warning).
            if cache.empty:
                cache = fresh.copy()
            else:
                cache = pd.concat([cache, fresh], ignore_index=True)
            cache = (
                cache.drop_duplicates("rate_date", keep="last")
                .sort_values("rate_date")
            )
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache.to_csv(self.cache_file, index=False)

        return cache[
            (cache["rate_date"] >= requested_start)
            & (cache["rate_date"] <= requested_end)
        ].copy()


def attach_analysis_currency(
    daily_by_item: dict[str, pd.DataFrame],
    steam_currency: str,
    paths: Paths,
    config: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    if steam_currency == "USD":
        result = {}
        for item, df in daily_by_item.items():
            x = df.copy()
            x["fx_rate_pln_per_usd"] = 1.0
            x["fx_rate_date"] = x["date"]
            x["price_usd"] = x["price_median_source"]
            result[item] = x
        return result

    if steam_currency != "PLN":
        raise ValueError("Currency conversion supports PLN or USD only.")

    min_event = config["event_date"].min() + pd.Timedelta(days=ESTIMATION[0] - 15)
    max_event = config["event_date"].max() + pd.Timedelta(days=CHART_WINDOW[1] + 5)
    converter = NBPConverter(paths.raw_cache / "nbp_usd_pln.csv")
    rates = converter.get_rates(min_event, max_event)
    rates = rates.sort_values("rate_date")

    result: dict[str, pd.DataFrame] = {}
    for item, df in daily_by_item.items():
        x = df.copy().sort_values("date")

        # Steam may return many years of history that are irrelevant to the selected
        # event-study windows (e.g. AK-47 | Redline starts in 2014). NBP rates above
        # are intentionally fetched only for the period needed by this thesis. Keep
        # the complete Steam history in raw_cache, but trim the working copy before
        # FX conversion so old, irrelevant rows cannot create false missing-FX errors.
        x = x[(x["date"] >= min_event) & (x["date"] <= max_event)].copy()
        if x.empty:
            raise RuntimeError(
                f"No observations in the required analysis period for {item} "
                f"({min_event.date()}–{max_event.date()})."
            )

        x = pd.merge_asof(
            x,
            rates.rename(columns={"rate_date": "fx_rate_date"}),
            left_on="date",
            right_on="fx_rate_date",
            direction="backward",
        )
        if x["pln_per_usd"].isna().any():
            bad = x.loc[x["pln_per_usd"].isna(), "date"].min()
            raise RuntimeError(f"Missing NBP rate for {item}, date {bad.date()}")
        x = x.rename(columns={"pln_per_usd": "fx_rate_pln_per_usd"})
        x["price_usd"] = x["price_median_source"] / x["fx_rate_pln_per_usd"]
        result[item] = x
        x.to_csv(paths.processed_cache / f"daily_usd_{safe_stem(item)}.csv", index=False)
    return result


def max_consecutive_missing_days(
    observed_dates: pd.Series, start: pd.Timestamp, end: pd.Timestamp
) -> int:
    calendar = pd.date_range(start, end, freq="D")
    observed = set(pd.to_datetime(observed_dates).dt.normalize())
    run = 0
    max_run = 0
    for day in calendar:
        if day in observed:
            run = 0
        else:
            run += 1
            max_run = max(max_run, run)
    return max_run


def compute_returns_for_event_item(
    daily: pd.DataFrame, event_date: pd.Timestamp
) -> tuple[pd.DataFrame, float, int]:
    """
    Return observed trade-to-trade log returns and abnormal returns.

    For irregular histories a return can span multiple calendar days. The normal
    expected drift is therefore estimated per calendar day and multiplied by the
    number of days in the observed interval. This preserves trade-to-trade price
    measurement without incorrectly comparing a multi-day change with a one-day mean.
    """
    x = daily.copy().sort_values("date").reset_index(drop=True)
    x["prev_date"] = x["date"].shift(1)
    x["prev_price_usd"] = x["price_usd"].shift(1)
    x["gap_days"] = (x["date"] - x["prev_date"]).dt.days
    x["log_return"] = np.log(x["price_usd"] / x["prev_price_usd"])
    x["event_day"] = (x["date"] - event_date).dt.days
    x["prev_event_day"] = (x["prev_date"] - event_date).dt.days

    estimation_pairs = x[
        x["log_return"].notna()
        & x["gap_days"].gt(0)
        & x["event_day"].between(ESTIMATION[0], ESTIMATION[1])
        & x["prev_event_day"].ge(ESTIMATION[0] - 1)
    ].copy()

    if estimation_pairs.empty or estimation_pairs["gap_days"].sum() <= 0:
        return x.assign(expected_return=np.nan, abnormal_return=np.nan), np.nan, 0

    # Calendar-day drift implied by all fully observed trade-to-trade intervals
    # inside the estimation period.
    mu_daily = estimation_pairs["log_return"].sum() / estimation_pairs["gap_days"].sum()
    x["expected_return"] = mu_daily * x["gap_days"]
    x["abnormal_return"] = x["log_return"] - x["expected_return"]
    return x, float(mu_daily), int(len(estimation_pairs))


def eligibility_rule(row: pd.Series) -> tuple[float, int, str]:
    if row["event_category"] == "attention":
        return 0.60, 7, "attention"
    if row["event_id"] == "tradeup" and row["role"] == "gold_output":
        return 0.80, 3, "gold"
    return 0.90, 3, "standard"


def item_quality_row(
    cfg: pd.Series, daily: pd.DataFrame, returns: pd.DataFrame, mu_daily: float, n_est: int
) -> dict[str, Any]:
    event_date = cfg["event_date"]
    start = event_date + pd.Timedelta(days=SELECTION_PRE120[0])
    end = event_date + pd.Timedelta(days=SELECTION_PRE120[1])
    pre = daily[(daily["date"] >= start) & (daily["date"] <= end)].copy()
    observed_days = pre["date"].nunique()
    total_days = (end - start).days + 1
    coverage = observed_days / total_days
    max_gap = max_consecutive_missing_days(pre["date"], start, end)
    threshold, max_allowed_gap, rule = eligibility_rule(cfg)

    tmp = returns.copy()
    local_pre = int(tmp[tmp["event_day"].between(-3, -1)]["date"].nunique())
    local_post = int(tmp[tmp["event_day"].between(0, 3)]["date"].nunique())
    local_7 = int(tmp[tmp["event_day"].between(-3, 3)]["date"].nunique())

    history_start_ok = bool((not daily.empty) and (daily["date"].min() <= start))
    base_pass = coverage >= threshold and max_gap <= max_allowed_gap and history_start_ok
    if rule == "attention":
        local_pass = local_pre >= 1 and local_post >= 1
    elif rule == "gold":
        local_pass = local_7 >= 6 and local_pre >= 1 and local_post >= 1
    else:
        local_pass = True
    est_pass = n_est >= 2 and np.isfinite(mu_daily)
    passed = bool(base_pass and local_pass and est_pass)

    reasons: list[str] = []
    if not history_start_ok:
        reasons.append("history does not extend to start of 120-day diagnostic period")
    if coverage < threshold:
        reasons.append(f"coverage {coverage:.1%} < {threshold:.0%}")
    if max_gap > max_allowed_gap:
        reasons.append(f"max gap {max_gap} > {max_allowed_gap}")
    if not local_pass:
        reasons.append("insufficient local observability around t=0")
    if not est_pass:
        reasons.append("insufficient estimation returns")

    pre_returns = returns[
        returns["event_day"].between(SELECTION_PRE120[0], SELECTION_PRE120[1])
        & returns["log_return"].notna()
        & returns["gap_days"].gt(0)
    ].copy()
    if pre_returns.empty:
        observed_interval_volatility = np.nan
        daily_equivalent_volatility = np.nan
    else:
        observed_interval_volatility = (
            float(pre_returns["log_return"].std(ddof=1)) if len(pre_returns) > 1 else np.nan
        )
        # Under the standard independent-increment approximation, interval variance
        # scales with elapsed time. Dividing by sqrt(gap_days) gives a comparable
        # daily-equivalent descriptive volatility without filling missing prices.
        daily_equivalent = pre_returns["log_return"] / np.sqrt(pre_returns["gap_days"])
        daily_equivalent_volatility = (
            float(daily_equivalent.std(ddof=1)) if len(daily_equivalent) > 1 else np.nan
        )

    # Calendar-day volume: no observed transaction means zero volume, but price remains missing.
    calendar = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    calendar = calendar.merge(pre[["date", "volume"]], on="date", how="left")
    calendar["volume"] = calendar["volume"].fillna(0.0)

    return {
        "event_id": cfg["event_id"],
        "event_name": cfg["event_name"],
        "event_date": event_date.date().isoformat(),
        "event_category": cfg["event_category"],
        "expectation_structure": cfg["expectation_structure"],
        "role": cfg["role"],
        "segment": cfg["segment"],
        "match_id": cfg["match_id"],
        "item": cfg["item"],
        "thinly_traded": int(cfg["thinly_traded"]),
        "selection_days": total_days,
        "history_start_ok": history_start_ok,
        "observed_days_pre120": observed_days,
        "coverage_pre120": coverage,
        "max_missing_gap_pre120": max_gap,
        "required_coverage": threshold,
        "allowed_max_gap": max_allowed_gap,
        "local_obs_pre_-3_-1": local_pre,
        "local_obs_post_0_3": local_post,
        "local_obs_-3_3": local_7,
        "estimation_return_observations": n_est,
        "normal_daily_log_drift": mu_daily,
        "eligibility_pass": passed,
        "eligibility_notes": "; ".join(reasons) if reasons else "OK",
        "median_pre120_price_usd": float(pre["price_usd"].median()) if not pre.empty else np.nan,
        "median_pre120_daily_volume": float(calendar["volume"].median()),
        "mean_pre120_daily_volume": float(calendar["volume"].mean()),
        "pre120_observed_interval_log_volatility": observed_interval_volatility,
        "pre120_daily_equivalent_log_volatility": daily_equivalent_volatility,
    }


def car_for_window(returns: pd.DataFrame, a: int, b: int) -> dict[str, Any]:
    part = returns[
        returns["event_day"].between(a, b) & returns["abnormal_return"].notna()
    ].copy()
    if part.empty:
        return {
            "car_log": np.nan,
            "car_pct": np.nan,
            "actual_log_return": np.nan,
            "expected_log_return": np.nan,
            "n_returns": 0,
            "calendar_span_observed_days": 0,
        }
    car_log = float(part["abnormal_return"].sum())
    return {
        "car_log": car_log,
        "car_pct": float(np.expm1(car_log) * 100.0),
        "actual_log_return": float(part["log_return"].sum()),
        "expected_log_return": float(part["expected_return"].sum()),
        "n_returns": int(len(part)),
        "calendar_span_observed_days": int(part["gap_days"].sum()),
    }


def build_volume_calendar(
    daily: pd.DataFrame, event_date: pd.Timestamp
) -> pd.DataFrame:
    start = event_date + pd.Timedelta(days=ESTIMATION[0])
    end = event_date + pd.Timedelta(days=CHART_WINDOW[1])
    cal = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    cal = cal.merge(daily[["date", "volume"]], on="date", how="left")
    cal["volume"] = cal["volume"].fillna(0.0)
    cal["event_day"] = (cal["date"] - event_date).dt.days
    cal["weekday"] = cal["date"].dt.weekday
    estimation = cal[cal["event_day"].between(ESTIMATION[0], ESTIMATION[1])]
    baselines = estimation.groupby("weekday")["volume"].median().rename("weekday_baseline")
    cal = cal.merge(baselines, left_on="weekday", right_index=True, how="left")
    cal["volume_ratio"] = np.where(
        cal["weekday_baseline"] > 0,
        cal["volume"] / cal["weekday_baseline"],
        np.nan,
    )
    cal["volume_excess"] = cal["volume"] - cal["weekday_baseline"]
    return cal


def volume_for_window(cal: pd.DataFrame, a: int, b: int) -> dict[str, Any]:
    part = cal[cal["event_day"].between(a, b)].copy()
    expected = float(part["weekday_baseline"].sum(skipna=True))
    actual = float(part["volume"].sum())
    multiple = actual / expected if expected > 0 else np.nan
    return {
        "actual_volume": actual,
        "expected_weekday_volume": expected,
        "volume_multiple": multiple,
        "mean_daily_volume_ratio": float(part["volume_ratio"].mean())
        if part["volume_ratio"].notna().any()
        else np.nan,
    }


def one_sample_tests(values: pd.Series) -> dict[str, Any]:
    x = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    n = len(x)
    t_stat = t_p = w_stat = w_p = np.nan
    if n >= 2 and x.std(ddof=1) > 0:
        test = stats.ttest_1samp(x, popmean=0.0, nan_policy="omit")
        t_stat = float(test.statistic)
        t_p = float(test.pvalue)
    elif n >= 2 and np.allclose(x, x.iloc[0]) and not np.isclose(x.iloc[0], 0.0):
        t_stat = math.copysign(math.inf, x.iloc[0])
        t_p = 0.0

    if n >= 3 and not np.allclose(x, 0.0):
        try:
            w = stats.wilcoxon(x, zero_method="wilcox", alternative="two-sided")
            w_stat = float(w.statistic)
            w_p = float(w.pvalue)
        except ValueError:
            pass
    return {
        "n": n,
        "t_stat": t_stat,
        "t_pvalue": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": w_p,
    }


def matched_test(values_a: pd.Series, values_b: pd.Series) -> dict[str, Any]:
    a = pd.to_numeric(values_a, errors="coerce")
    b = pd.to_numeric(values_b, errors="coerce")
    mask = a.notna() & b.notna()
    a = a[mask].astype(float)
    b = b[mask].astype(float)
    diff = a.to_numpy() - b.to_numpy()
    n = len(diff)
    t_stat = t_p = w_stat = w_p = np.nan
    if n >= 2 and np.std(diff, ddof=1) > 0:
        t = stats.ttest_rel(a, b, nan_policy="omit")
        t_stat, t_p = float(t.statistic), float(t.pvalue)
    elif n >= 2 and not np.isclose(diff[0], 0.0) and np.allclose(diff, diff[0]):
        t_stat, t_p = math.copysign(math.inf, diff[0]), 0.0
    if n >= 3 and not np.allclose(diff, 0.0):
        try:
            w = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            w_stat, w_p = float(w.statistic), float(w.pvalue)
        except ValueError:
            pass
    return {
        "n_pairs": n,
        "mean_diff_log": float(np.mean(diff)) if n else np.nan,
        "median_diff_log": float(np.median(diff)) if n else np.nan,
        "paired_t_stat": t_stat,
        "paired_t_pvalue": t_p,
        "paired_wilcoxon_stat": w_stat,
        "paired_wilcoxon_pvalue": w_p,
    }


def analyse(
    config: pd.DataFrame,
    daily_by_item: dict[str, pd.DataFrame],
    paths: Paths,
    strict_quality: bool,
) -> dict[str, pd.DataFrame]:
    quality_rows: list[dict[str, Any]] = []
    item_car_rows: list[dict[str, Any]] = []
    item_volume_rows: list[dict[str, Any]] = []
    return_panels: list[pd.DataFrame] = []
    volume_panels: list[pd.DataFrame] = []
    price_panels: list[pd.DataFrame] = []

    for _, cfg in config.iterrows():
        daily = daily_by_item[cfg["item"]].copy()
        event_date = cfg["event_date"]
        returns, mu_daily, n_est = compute_returns_for_event_item(daily, event_date)
        quality_rows.append(item_quality_row(cfg, daily, returns, mu_daily, n_est))

        base_meta = {
            "event_id": cfg["event_id"],
            "event_name": cfg["event_name"],
            "event_date": event_date.date().isoformat(),
            "event_category": cfg["event_category"],
            "expectation_structure": cfg["expectation_structure"],
            "role": cfg["role"],
            "segment": cfg["segment"],
            "match_id": cfg["match_id"],
            "item": cfg["item"],
            "thinly_traded": int(cfg["thinly_traded"]),
        }

        for window_name, (a, b) in WINDOWS.items():
            item_car_rows.append(
                {
                    **base_meta,
                    "window": window_name,
                    "window_start": a,
                    "window_end": b,
                    **car_for_window(returns, a, b),
                }
            )

        vol_cal = build_volume_calendar(daily, event_date)
        for window_name, (a, b) in WINDOWS.items():
            item_volume_rows.append(
                {
                    **base_meta,
                    "window": window_name,
                    "window_start": a,
                    "window_end": b,
                    **volume_for_window(vol_cal, a, b),
                }
            )

        r = returns[
            returns["event_day"].between(CHART_WINDOW[0], CHART_WINDOW[1])
        ][
            [
                "date",
                "event_day",
                "log_return",
                "expected_return",
                "abnormal_return",
                "gap_days",
            ]
        ].copy()
        for k, v in base_meta.items():
            r[k] = v
        return_panels.append(r)

        v = vol_cal[vol_cal["event_day"].between(*CHART_WINDOW)][
            ["date", "event_day", "volume", "weekday_baseline", "volume_ratio"]
        ].copy()
        for k, val in base_meta.items():
            v[k] = val
        volume_panels.append(v)

        p = daily.copy()
        p["event_day"] = (p["date"] - event_date).dt.days
        p = p[p["event_day"].between(CHART_WINDOW[0] - 30, CHART_WINDOW[1])][
            ["date", "event_day", "price_usd"]
        ].copy()
        for k, val in base_meta.items():
            p[k] = val
        price_panels.append(p)

    quality = pd.DataFrame(quality_rows)
    item_car = pd.DataFrame(item_car_rows)
    item_volume = pd.DataFrame(item_volume_rows)
    return_panel = pd.concat(return_panels, ignore_index=True)
    volume_panel = pd.concat(volume_panels, ignore_index=True)
    price_panel = pd.concat(price_panels, ignore_index=True)

    bad_quality = quality[~quality["eligibility_pass"]]
    if not bad_quality.empty:
        warning = (
            "WARNING: the following event-item observations fail "
            "predefined quality criteria:\n"
            + bad_quality[["event_id", "role", "item", "eligibility_notes"]].to_string(index=False)
        )
        print("\n" + warning + "\n")
        (paths.root / "QUALITY_WARNINGS.txt").write_text(warning, encoding="utf-8")
        if strict_quality:
            raise RuntimeError("--strict-quality: stopped because quality criteria failed.")

    # Group CAR + one-sample tests.
    group_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    grouped = item_car.groupby(
        [
            "event_id",
            "event_name",
            "event_date",
            "event_category",
            "expectation_structure",
            "role",
            "window",
            "window_start",
            "window_end",
        ],
        dropna=False,
        sort=False,
    )
    for keys, g in grouped:
        meta = dict(
            zip(
                [
                    "event_id",
                    "event_name",
                    "event_date",
                    "event_category",
                    "expectation_structure",
                    "role",
                    "window",
                    "window_start",
                    "window_end",
                ],
                keys,
            )
        )
        vals = g["car_log"].dropna()
        tests = one_sample_tests(vals)
        group_rows.append(
            {
                **meta,
                "n_items": int(vals.size),
                "mean_car_log": float(vals.mean()) if len(vals) else np.nan,
                "median_car_log": float(vals.median()) if len(vals) else np.nan,
                "std_car_log": float(vals.std(ddof=1)) if len(vals) > 1 else np.nan,
                "mean_car_pct": float(g.loc[vals.index, "car_pct"].mean()) if len(vals) else np.nan,
                "median_car_pct": float(g.loc[vals.index, "car_pct"].median()) if len(vals) else np.nan,
                "positive_share": float((vals > 0).mean()) if len(vals) else np.nan,
                "negative_share": float((vals < 0).mean()) if len(vals) else np.nan,
                "mean_n_return_observations": float(g.loc[vals.index, "n_returns"].mean())
                if len(vals)
                else np.nan,
            }
        )
        test_rows.append({**meta, **tests})

    group_car = pd.DataFrame(group_rows)
    one_sample = pd.DataFrame(test_rows)

    # Matched comparisons only where the design explicitly provides matching.
    comparison_specs = {
        "get_right": [("treatment", "control")],
        "s1mple": [("treatment", "control")],
        "kennys": [("treatment", "control")],
        "gallery": [("treatment", "control")],
        "m4a1s": [
            ("treatment", "neutral_control"),
            ("substitution", "neutral_control"),
            ("treatment", "substitution"),
        ],
    }
    comparison_rows: list[dict[str, Any]] = []
    for event_id, specs in comparison_specs.items():
        for window_name in WINDOWS:
            sub = item_car[
                (item_car["event_id"] == event_id) & (item_car["window"] == window_name)
            ]
            for role_a, role_b in specs:
                a = sub[sub["role"] == role_a][["match_id", "car_log", "car_pct"]].rename(
                    columns={"car_log": "car_log_a", "car_pct": "car_pct_a"}
                )
                b = sub[sub["role"] == role_b][["match_id", "car_log", "car_pct"]].rename(
                    columns={"car_log": "car_log_b", "car_pct": "car_pct_b"}
                )
                pairs = a.merge(b, on="match_id", how="inner")
                stat_res = matched_test(pairs["car_log_a"], pairs["car_log_b"])
                valid = pairs.dropna(subset=["car_pct_a", "car_pct_b"])
                mean_pp = (
                    float((valid["car_pct_a"] - valid["car_pct_b"]).mean())
                    if not valid.empty
                    else np.nan
                )
                event_meta = sub.iloc[0] if not sub.empty else None
                comparison_rows.append(
                    {
                        "event_id": event_id,
                        "event_name": event_meta["event_name"] if event_meta is not None else event_id,
                        "window": window_name,
                        "role_a": role_a,
                        "role_b": role_b,
                        "mean_difference_percentage_points": mean_pp,
                        **stat_res,
                    }
                )
    matched_comparisons = pd.DataFrame(comparison_rows)

    # Volume group summaries.
    vol_group_rows: list[dict[str, Any]] = []
    for keys, g in item_volume.groupby(
        ["event_id", "event_name", "role", "window", "window_start", "window_end"],
        sort=False,
    ):
        vals = g["volume_multiple"].dropna()
        vol_group_rows.append(
            {
                "event_id": keys[0],
                "event_name": keys[1],
                "role": keys[2],
                "window": keys[3],
                "window_start": keys[4],
                "window_end": keys[5],
                "n_items": int(len(vals)),
                "mean_volume_multiple": float(vals.mean()) if len(vals) else np.nan,
                "median_volume_multiple": float(vals.median()) if len(vals) else np.nan,
                "mean_daily_volume_ratio": float(g["mean_daily_volume_ratio"].mean()),
            }
        )
    volume_groups = pd.DataFrame(vol_group_rows)

    # Descriptive group table for Section 4.1.
    desc_group_rows: list[dict[str, Any]] = []
    for keys, g in quality.groupby(
        ["event_id", "event_name", "event_category", "role"], sort=False
    ):
        desc_group_rows.append(
            {
                "event_id": keys[0],
                "event_name": keys[1],
                "event_category": keys[2],
                "role": keys[3],
                "n_event_item_observations": len(g),
                "median_item_price_usd": float(g["median_pre120_price_usd"].median()),
                "median_daily_volume": float(g["median_pre120_daily_volume"].median()),
                "median_observation_coverage": float(g["coverage_pre120"].median()),
                "median_daily_equivalent_log_volatility": float(
                    g["pre120_daily_equivalent_log_volatility"].median()
                ),
                "quality_pass_share": float(g["eligibility_pass"].mean()),
            }
        )
    desc_groups = pd.DataFrame(desc_group_rows)

    # Plot paths: cumulative AR is forward-held only after aggregation for visualisation.
    caar_rows: list[dict[str, Any]] = []
    volume_path_rows: list[dict[str, Any]] = []
    price_index_rows: list[dict[str, Any]] = []

    for event_id, event_cfg in config.groupby("event_id", sort=False):
        event_date = event_cfg["event_date"].iloc[0]
        event_name = event_cfg["event_name"].iloc[0]
        event_chart_dir = paths.charts / event_id
        event_chart_dir.mkdir(parents=True, exist_ok=True)

        event_item_paths: list[pd.DataFrame] = []
        for _, cfg in event_cfg.iterrows():
            r = return_panel[
                (return_panel["event_id"] == event_id)
                & (return_panel["item"] == cfg["item"])
                & (return_panel["role"] == cfg["role"])
                & (return_panel["match_id"] == cfg["match_id"])
            ][["event_day", "abnormal_return"]].dropna()
            cal = pd.DataFrame({"event_day": range(CHART_WINDOW[0], CHART_WINDOW[1] + 1)})
            daily_ar = r.groupby("event_day", as_index=False)["abnormal_return"].sum()
            cal = cal.merge(daily_ar, on="event_day", how="left")
            cal["abnormal_return"] = cal["abnormal_return"].fillna(0.0)
            cal["cum_car_log"] = cal["abnormal_return"].cumsum()
            cal["cum_car_pct"] = np.expm1(cal["cum_car_log"]) * 100.0
            cal["event_id"] = event_id
            cal["event_name"] = event_name
            cal["role"] = cfg["role"]
            cal["item"] = cfg["item"]
            cal["match_id"] = cfg["match_id"]
            event_item_paths.append(cal)

        event_item_path = pd.concat(event_item_paths, ignore_index=True)
        group_path = (
            event_item_path.groupby(["event_id", "event_name", "role", "event_day"], as_index=False)
            .agg(
                mean_cum_car_log=("cum_car_log", "mean"),
                mean_cum_car_pct=("cum_car_pct", "mean"),
                median_cum_car_pct=("cum_car_pct", "median"),
                n_items=("item", "nunique"),
            )
        )
        caar_rows.extend(group_path.to_dict("records"))

        vp = volume_panel[volume_panel["event_id"] == event_id]
        vgp = (
            vp.groupby(["event_id", "event_name", "role", "event_day"], as_index=False)
            .agg(
                mean_volume_ratio=("volume_ratio", "mean"),
                median_volume_ratio=("volume_ratio", "median"),
                n_items=("item", "nunique"),
            )
        )
        volume_path_rows.extend(vgp.to_dict("records"))

        # Actual price index: baseline is last observed price at/before t=-15.
        event_price_items: list[pd.DataFrame] = []
        for _, cfg in event_cfg.iterrows():
            p = price_panel[
                (price_panel["event_id"] == event_id)
                & (price_panel["item"] == cfg["item"])
                & (price_panel["role"] == cfg["role"])
                & (price_panel["match_id"] == cfg["match_id"])
            ].sort_values("event_day")
            baseline_candidates = p[p["event_day"] <= -15]
            if baseline_candidates.empty:
                continue
            baseline = float(baseline_candidates.iloc[-1]["price_usd"])
            obs = p[p["event_day"].between(*CHART_WINDOW)][["event_day", "price_usd"]]
            cal = pd.DataFrame({"event_day": range(CHART_WINDOW[0], CHART_WINDOW[1] + 1)})
            cal = cal.merge(obs, on="event_day", how="left")
            # Plot-only step representation. No filled prices are used in return calculations.
            cal["price_usd_plot"] = cal["price_usd"].ffill()
            # if first chart days have no trade, use pre-chart baseline until first observation
            cal["price_usd_plot"] = cal["price_usd_plot"].fillna(baseline)
            cal["price_index"] = cal["price_usd_plot"] / baseline * 100.0
            cal["event_id"] = event_id
            cal["event_name"] = event_name
            cal["role"] = cfg["role"]
            cal["item"] = cfg["item"]
            cal["match_id"] = cfg["match_id"]
            event_price_items.append(cal)
        if event_price_items:
            epi = pd.concat(event_price_items, ignore_index=True)
            pgp = (
                epi.groupby(["event_id", "event_name", "role", "event_day"], as_index=False)
                .agg(
                    mean_price_index=("price_index", "mean"),
                    median_price_index=("price_index", "median"),
                    n_items=("item", "nunique"),
                )
            )
            price_index_rows.extend(pgp.to_dict("records"))
        else:
            pgp = pd.DataFrame()

        make_event_charts(event_id, event_name, event_cfg, group_path, vgp, pgp, item_car, event_chart_dir)

    caar_path = pd.DataFrame(caar_rows)
    volume_path = pd.DataFrame(volume_path_rows)
    price_index_path = pd.DataFrame(price_index_rows)

    # Wide summary optimised for writing Chapter IV.
    key_rows: list[dict[str, Any]] = []
    for (event_id, role), g in group_car.groupby(["event_id", "role"], sort=False):
        row: dict[str, Any] = {
            "event_id": event_id,
            "event_name": g["event_name"].iloc[0],
            "event_category": g["event_category"].iloc[0],
            "expectation_structure": g["expectation_structure"].iloc[0],
            "role": role,
        }
        for window_name in WINDOWS:
            gw = g[g["window"] == window_name]
            tw = one_sample[
                (one_sample["event_id"] == event_id)
                & (one_sample["role"] == role)
                & (one_sample["window"] == window_name)
            ]
            vw = volume_groups[
                (volume_groups["event_id"] == event_id)
                & (volume_groups["role"] == role)
                & (volume_groups["window"] == window_name)
            ]
            prefix = window_name
            row[f"{prefix}_n"] = int(gw["n_items"].iloc[0]) if not gw.empty else 0
            row[f"{prefix}_mean_car_pct"] = (
                float(gw["mean_car_pct"].iloc[0]) if not gw.empty else np.nan
            )
            row[f"{prefix}_median_car_pct"] = (
                float(gw["median_car_pct"].iloc[0]) if not gw.empty else np.nan
            )
            row[f"{prefix}_positive_share"] = (
                float(gw["positive_share"].iloc[0]) if not gw.empty else np.nan
            )
            row[f"{prefix}_t_pvalue"] = (
                float(tw["t_pvalue"].iloc[0]) if not tw.empty else np.nan
            )
            row[f"{prefix}_wilcoxon_pvalue"] = (
                float(tw["wilcoxon_pvalue"].iloc[0]) if not tw.empty else np.nan
            )
            row[f"{prefix}_volume_multiple"] = (
                float(vw["mean_volume_multiple"].iloc[0]) if not vw.empty else np.nan
            )
        key_rows.append(row)
    key_results = pd.DataFrame(key_rows)

    outputs = {
        "sample_quality": quality,
        "descriptive_groups": desc_groups,
        "item_car": item_car,
        "group_car": group_car,
        "one_sample_tests": one_sample,
        "matched_comparisons": matched_comparisons,
        "item_volume": item_volume,
        "volume_groups": volume_groups,
        "caar_path": caar_path,
        "volume_path": volume_path,
        "price_index_path": price_index_path,
        "key_results": key_results,
        "item_abnormal_returns": return_panel,
        "item_volume_calendar": volume_panel,
        "item_price_observations": price_panel,
    }
    return outputs


def make_event_charts(
    event_id: str,
    event_name: str,
    event_cfg: pd.DataFrame,
    caar: pd.DataFrame,
    volume: pd.DataFrame,
    price_index: pd.DataFrame,
    item_car: pd.DataFrame,
    out: Path,
) -> None:
    roles = sorted(caar["role"].unique(), key=lambda x: ROLE_ORDER.get(x, 99))
    secondary = event_cfg["secondary_event_date"].dropna()
    secondary_day: int | None = None
    if not secondary.empty:
        secondary_day = int((secondary.iloc[0] - event_cfg["event_date"].iloc[0]).days)

    fig, ax = plt.subplots(figsize=(10, 6))
    for role in roles:
        g = caar[caar["role"] == role]
        ax.plot(g["event_day"], g["mean_cum_car_pct"], label=role)
    ax.axvline(0, linestyle="--", linewidth=1, label="t = 0")
    if secondary_day is not None and CHART_WINDOW[0] <= secondary_day <= CHART_WINDOW[1]:
        ax.axvline(secondary_day, linestyle=":", linewidth=1, label="implementation")
    ax.axhline(0, linewidth=0.8)
    ax.set_title(f"Cumulative abnormal return (equal-weighted)\n{event_name}")
    ax.set_xlabel("Event day")
    ax.set_ylabel("Cumulative abnormal return (%)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "01_cumulative_abnormal_return.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for role in sorted(volume["role"].unique(), key=lambda x: ROLE_ORDER.get(x, 99)):
        g = volume[volume["role"] == role]
        ax.plot(g["event_day"], g["mean_volume_ratio"], label=role)
    ax.axvline(0, linestyle="--", linewidth=1, label="t = 0")
    if secondary_day is not None and CHART_WINDOW[0] <= secondary_day <= CHART_WINDOW[1]:
        ax.axvline(secondary_day, linestyle=":", linewidth=1, label="implementation")
    ax.axhline(1, linestyle="--", linewidth=0.8)
    ax.set_title(f"Transaction activity relative to weekday baseline\n{event_name}")
    ax.set_xlabel("Event day")
    ax.set_ylabel("Volume / typical same-weekday volume")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "02_volume_ratio.png", dpi=180)
    plt.close(fig)

    if not price_index.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        for role in sorted(price_index["role"].unique(), key=lambda x: ROLE_ORDER.get(x, 99)):
            g = price_index[price_index["role"] == role]
            ax.plot(g["event_day"], g["mean_price_index"], label=role)
        ax.axvline(0, linestyle="--", linewidth=1, label="t = 0")
        if secondary_day is not None and CHART_WINDOW[0] <= secondary_day <= CHART_WINDOW[1]:
            ax.axvline(secondary_day, linestyle=":", linewidth=1, label="implementation")
        ax.axhline(100, linewidth=0.8)
        ax.set_title(f"Price index, last observed pre-chart baseline = 100\n{event_name}")
        ax.set_xlabel("Event day")
        ax.set_ylabel("Price index")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / "03_price_index.png", dpi=180)
        plt.close(fig)

    main = item_car[
        (item_car["event_id"] == event_id) & (item_car["window"] == "main")
    ].copy()
    main = main.sort_values("car_pct")
    if not main.empty:
        labels = [f"{r} | {i}" for r, i in zip(main["role"], main["item"])]
        height = max(5.0, min(14.0, 0.32 * len(main) + 2.5))
        fig, ax = plt.subplots(figsize=(10, height))
        ax.barh(labels, main["car_pct"])
        ax.axvline(0, linewidth=0.8)
        ax.set_title(f"Item-level CAR [0,+7]\n{event_name}")
        ax.set_xlabel("CAR (%)")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        fig.savefig(out / "04_item_car_main.png", dpi=180)
        plt.close(fig)


def export_tables(outputs: dict[str, pd.DataFrame], paths: Paths) -> None:
    csv_names = {
        "sample_quality": "01_sample_quality.csv",
        "descriptive_groups": "02_descriptive_groups.csv",
        "item_car": "03_item_window_car.csv",
        "group_car": "04_group_window_car.csv",
        "one_sample_tests": "05_one_sample_tests.csv",
        "matched_comparisons": "06_matched_comparisons.csv",
        "item_volume": "07_item_volume_windows.csv",
        "volume_groups": "08_group_volume_windows.csv",
        "caar_path": "09_caar_path.csv",
        "volume_path": "10_volume_path.csv",
        "price_index_path": "11_price_index_path.csv",
        "key_results": "12_CHAPTER4_KEY_RESULTS.csv",
        "item_abnormal_returns": "13_item_abnormal_returns_chart_window.csv",
        "item_volume_calendar": "14_item_volume_calendar_chart_window.csv",
        "item_price_observations": "15_item_price_observations.csv",
    }
    for key, filename in csv_names.items():
        outputs[key].to_csv(paths.tables / filename, index=False)

    excel_path = paths.root / "MASTER_RESULTS.xlsx"
    sheet_names = {
        "sample_quality": "Sample_Quality",
        "descriptive_groups": "Desc_Groups",
        "item_car": "Item_CAR",
        "group_car": "Group_CAR",
        "one_sample_tests": "OneSample_Tests",
        "matched_comparisons": "Matched_Comparisons",
        "item_volume": "Item_Volume",
        "volume_groups": "Group_Volume",
        "caar_path": "CAAR_Path",
        "volume_path": "Volume_Path",
        "price_index_path": "Price_Index_Path",
        "key_results": "KEY_RESULTS",
        "item_abnormal_returns": "Item_AR_Daily",
        "item_volume_calendar": "Volume_Calendar",
        "item_price_observations": "Price_Observations",
    }
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for key, sheet in sheet_names.items():
            outputs[key].to_excel(writer, sheet_name=sheet, index=False)

    # Light usability formatting; analysis values remain untouched.
    from openpyxl import load_workbook
    from openpyxl.styles import Font

    wb = load_workbook(excel_path)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        if ws.max_row >= 1 and ws.max_column >= 1:
            ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True)
        for col_cells in ws.columns:
            letter = col_cells[0].column_letter
            max_len = 0
            for cell in col_cells[: min(ws.max_row, 250)]:
                value = "" if cell.value is None else str(cell.value)
                max_len = max(max_len, len(value))
            ws.column_dimensions[letter].width = min(max(max_len + 2, 10), 45)
    wb.save(excel_path)


def write_analysis_summary(
    config: pd.DataFrame, outputs: dict[str, pd.DataFrame], paths: Paths
) -> None:
    group_car = outputs["group_car"]
    tests = outputs["one_sample_tests"]
    comparisons = outputs["matched_comparisons"]
    volume = outputs["volume_groups"]
    item_car = outputs["item_car"]
    quality = outputs["sample_quality"]

    lines: list[str] = []
    lines.append("CHAPTER 4 – AUTOMATED ANALYSIS SUMMARY")
    lines.append("=" * 72)
    lines.append(
        "This file reports mechanical results only. Final economic interpretation "
        "and hypothesis assessment should be written in the thesis, not delegated to the script."
    )
    lines.append("")
    lines.append(
        f"Frozen sample: {len(config)} event-item observations, "
        f"{config['item'].nunique()} unique Steam series, {config['event_id'].nunique()} events."
    )
    lines.append(
        f"Quality checks passed: {int(quality['eligibility_pass'].sum())}/{len(quality)} event-item observations."
    )
    lines.append("")

    for event_id, event_cfg in config.groupby("event_id", sort=False):
        event_name = event_cfg["event_name"].iloc[0]
        lines.append("#" * 72)
        lines.append(event_name)
        lines.append(
            f"Event date: {event_cfg['event_date'].iloc[0].date().isoformat()} | "
            f"Category: {event_cfg['event_category'].iloc[0]} | "
            f"Expectation structure: {event_cfg['expectation_structure'].iloc[0]}"
        )
        bad = quality[(quality["event_id"] == event_id) & (~quality["eligibility_pass"])]
        if not bad.empty:
            lines.append("QUALITY WARNING:")
            for _, r in bad.iterrows():
                lines.append(f"  - {r['role']} | {r['item']}: {r['eligibility_notes']}")

        roles = sorted(event_cfg["role"].unique(), key=lambda x: ROLE_ORDER.get(x, 99))
        for role in roles:
            lines.append("")
            lines.append(f"[{role}]")
            for window_name in WINDOWS:
                g = group_car[
                    (group_car["event_id"] == event_id)
                    & (group_car["role"] == role)
                    & (group_car["window"] == window_name)
                ]
                t = tests[
                    (tests["event_id"] == event_id)
                    & (tests["role"] == role)
                    & (tests["window"] == window_name)
                ]
                v = volume[
                    (volume["event_id"] == event_id)
                    & (volume["role"] == role)
                    & (volume["window"] == window_name)
                ]
                if g.empty:
                    continue
                gp = g.iloc[0]
                tp = t.iloc[0] if not t.empty else None
                vp = v.iloc[0] if not v.empty else None
                lines.append(
                    f"  {window_name:11s}: mean CAR {gp['mean_car_pct']:+.2f}% "
                    f"(median {gp['median_car_pct']:+.2f}%, N={int(gp['n_items'])}, "
                    f"positive share={gp['positive_share']:.0%}); "
                    f"t p={format_p(tp['t_pvalue']) if tp is not None else 'NA'}, "
                    f"Wilcoxon p={format_p(tp['wilcoxon_pvalue']) if tp is not None else 'NA'}; "
                    f"volume={vp['mean_volume_multiple']:.2f}x baseline"
                    if vp is not None and np.isfinite(vp["mean_volume_multiple"])
                    else (
                        f"  {window_name:11s}: mean CAR {gp['mean_car_pct']:+.2f}% "
                        f"(median {gp['median_car_pct']:+.2f}%, N={int(gp['n_items'])}, "
                        f"positive share={gp['positive_share']:.0%}); "
                        f"t p={format_p(tp['t_pvalue']) if tp is not None else 'NA'}, "
                        f"Wilcoxon p={format_p(tp['wilcoxon_pvalue']) if tp is not None else 'NA'}"
                    )
                )

            main_items = item_car[
                (item_car["event_id"] == event_id)
                & (item_car["role"] == role)
                & (item_car["window"] == "main")
            ].dropna(subset=["car_pct"])
            if not main_items.empty:
                lo = main_items.loc[main_items["car_pct"].idxmin()]
                hi = main_items.loc[main_items["car_pct"].idxmax()]
                lines.append(
                    f"  [0,+7] range: {lo['car_pct']:+.2f}% ({lo['item']}) to "
                    f"{hi['car_pct']:+.2f}% ({hi['item']})."
                )

        comp = comparisons[comparisons["event_id"] == event_id]
        if not comp.empty:
            lines.append("")
            lines.append("Matched group comparisons:")
            for _, r in comp.iterrows():
                lines.append(
                    f"  {r['window']:11s} {r['role_a']} - {r['role_b']}: "
                    f"{r['mean_difference_percentage_points']:+.2f} pp, "
                    f"N pairs={int(r['n_pairs'])}, paired t p={format_p(r['paired_t_pvalue'])}, "
                    f"Wilcoxon p={format_p(r['paired_wilcoxon_pvalue'])}"
                )
        lines.append("")

    lines.append("=" * 72)
    lines.append("FILES TO USE WHEN WRITING CHAPTER 4")
    lines.append("- MASTER_RESULTS.xlsx: complete analysis tables")
    lines.append("- tables/12_CHAPTER4_KEY_RESULTS.csv: compact cross-event result table")
    lines.append("- charts/<event>/: four candidate figures per event")
    lines.append("- tables/06_matched_comparisons.csv: treatment/control or substitution comparisons")
    lines.append("- tables/01_sample_quality.csv: data-quality evidence for Section 4.1 / limitations")
    lines.append("")
    lines.append(
        "Important: missing prices are never forward-filled for return estimation. "
        "Price-index and cumulative-path plots use step/hold representation only for visualisation."
    )

    (paths.root / "ANALYSIS_SUMMARY.txt").write_text("\n".join(lines), encoding="utf-8")


def format_p(value: Any) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(x):
        return "NA"
    if x < 0.001:
        return "<0.001"
    return f"{x:.3f}"


def write_metadata(
    args: argparse.Namespace, config: pd.DataFrame, paths: Paths, outputs: dict[str, pd.DataFrame]
) -> None:
    metadata = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "steam_currency": args.steam_currency,
        "sample_event_item_observations": int(len(config)),
        "sample_unique_series": int(config["item"].nunique()),
        "events": int(config["event_id"].nunique()),
        "estimation_window": list(ESTIMATION),
        "windows": {k: list(v) for k, v in WINDOWS.items()},
        "chart_window": list(CHART_WINDOW),
        "return_measure": "log return between actually observed transactions",
        "normal_return_model": (
            "item-specific mean calendar-day log drift estimated from fully observed "
            "trade-to-trade intervals in [-134,-15]; expected return scaled by gap_days"
        ),
        "price_forward_fill_in_analysis": False,
        "plot_only_hold_between_observations": True,
        "quality_pass_count": int(outputs["sample_quality"]["eligibility_pass"].sum()),
        "quality_total": int(len(outputs["sample_quality"])),
    }
    (paths.root / "RUN_METADATA.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run_self_test() -> None:
    print('Running mathematical checks...')
    event_date = pd.Timestamp("2025-01-01")

    # 1) Daily series: baseline drift 0.1% log/day, +10% log shock at t=0.
    days = pd.date_range(event_date - pd.Timedelta(days=150), event_date + pd.Timedelta(days=35), freq="D")
    event_days = (days - event_date).days
    returns = np.full(len(days), 0.001)
    returns[0] = 0.0
    idx0 = int(np.where(event_days == 0)[0][0])
    returns[idx0] += 0.10
    prices = 100 * np.exp(np.cumsum(returns))
    daily = pd.DataFrame({"date": days, "price_usd": prices, "volume": 100})
    r, mu, n = compute_returns_for_event_item(daily, event_date)
    car = car_for_window(r, 0, 1)["car_log"]
    assert abs(mu - 0.001) < 1e-10, (mu, n)
    assert abs(car - 0.10) < 1e-9, car

    # 2) Thin series observed every 2 days. A trade at t=0 spans two days;
    # expected drift must be 2*mu, leaving only the shock abnormal.
    thin_days = pd.date_range(event_date - pd.Timedelta(days=150), event_date + pd.Timedelta(days=34), freq="2D")
    if event_date not in set(thin_days):
        thin_days = thin_days.union(pd.DatetimeIndex([event_date])).sort_values()
    thin_prices = [100.0]
    for prev, cur in zip(thin_days[:-1], thin_days[1:]):
        gap = (cur - prev).days
        shock = 0.08 if cur == event_date else 0.0
        thin_prices.append(thin_prices[-1] * math.exp(0.001 * gap + shock))
    thin = pd.DataFrame({"date": thin_days, "price_usd": thin_prices, "volume": 1})
    r2, mu2, _ = compute_returns_for_event_item(thin, event_date)
    event_trade = r2[r2["date"] == event_date].iloc[0]
    assert abs(mu2 - 0.001) < 1e-10, mu2
    assert abs(float(event_trade["abnormal_return"]) - 0.08) < 1e-9, event_trade

    # 3) Log CAR -> exact percentage transformation.
    assert abs(np.expm1(math.log(1.10)) * 100 - 10.0) < 1e-10

    print("SELF-TEST PASSED: return, gap adjustment and CAR calculations are consistent.")


async def async_main() -> int:
    args = parse_args()
    if args.self_test:
        run_self_test()
        return 0

    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration not found: {config_path}")
    config = validate_config(pd.read_csv(config_path))

    paths = make_paths(Path(args.output).expanduser().resolve())
    shutil.copy2(config_path, paths.root / "study_config_used.csv")

    print("\n=== CHAPTER 4 PIPELINE ===")
    print(f"Config: {config_path}")
    print(f"Results: {paths.root}")
    print(
        f"Sample: {len(config)} event-item observations / "
        f"{config['item'].nunique()} unique Steam series / "
        f"{config['event_id'].nunique()} events"
    )

    if not args.analysis_only:
        downloader = SteamDownloader(
            profile_dir=Path(args.profile).expanduser().resolve(),
            cache_dir=paths.raw_cache,
            request_delay=args.request_delay,
            no_login_prompt=args.no_login_prompt,
        )
        await downloader.download(sorted(config["item"].unique()), refresh=args.refresh)

    print("\nLoading and normalizing Steam histories...")
    daily_source = load_daily_cache(config["item"].unique(), paths)

    print(f"Converting prices to USD (source currency: {args.steam_currency})...")
    daily_usd = attach_analysis_currency(daily_source, args.steam_currency, paths, config)

    print("Running event study, statistical tests, comparisons and volume analysis...")
    outputs = analyse(config, daily_usd, paths, strict_quality=args.strict_quality)

    print("Exporting tables, charts and summary...")
    export_tables(outputs, paths)
    write_analysis_summary(config, outputs, paths)
    write_metadata(args, config, paths, outputs)

    print("\nDONE.")
    print(f"Results workbook: {paths.root / 'MASTER_RESULTS.xlsx'}")
    print(f"Analysis summary: {paths.root / 'ANALYSIS_SUMMARY.txt'}")
    print(f"Key results: {paths.tables / '12_CHAPTER4_KEY_RESULTS.csv'}")
    print(f"Charts: {paths.charts}")
    print(
        "\nWARNING: .steam_browser_profile contains a local authenticated Steam session. "
        "Do not share or commit this directory."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(async_main()))
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
