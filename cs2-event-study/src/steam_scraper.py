#!/usr/bin/env python3
"""Download Steam market price history through a local authenticated browser session."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from urllib.parse import quote

import matplotlib.pyplot as plt
import pandas as pd
from playwright.async_api import async_playwright

APP_ID = 730


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download item price and volume history from Steam."
    )

    parser.add_argument(
        "--item",
        default="AK-47 | Redline (Field-Tested)",
        help="Exact Steam market item name.",
    )

    parser.add_argument(
        "--output",
        default="wyniki_steam",
        help="Output directory.",
    )

    parser.add_argument(
        "--currency-label",
        default="Steam account currency",
        help="Chart currency label, such as EUR or PLN.",
    )

    parser.add_argument(
        "--profile",
        default=".steam_browser_profile",
        help="Local browser profile directory.",
    )

    return parser.parse_args()


def normalize_history(prices: list[list[object]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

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

        price = pd.to_numeric(
            price_raw,
            errors="coerce",
        )

        volume = pd.to_numeric(
            str(volume_raw)
            .replace(",", "")
            .replace(" ", ""),
            errors="coerce",
        )

        if pd.isna(timestamp) or pd.isna(price):
            continue

        rows.append(
            {
                "timestamp_utc": timestamp,
                "price_median": float(price),
                "volume": int(volume) if not pd.isna(volume) else 0,
            }
        )

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError(
            "Steam returned no valid historical observations."
        )

    return (
        df.sort_values("timestamp_utc")
        .drop_duplicates(
            subset=["timestamp_utc"],
            keep="last",
        )
        .reset_index(drop=True)
    )


def aggregate_daily(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    df["date"] = df["timestamp_utc"].dt.floor("D")

    daily = (
        df.groupby(
            "date",
            as_index=False,
        )
        .agg(
            price_median=("price_median", "median"),
            price_min=("price_median", "min"),
            price_max=("price_median", "max"),
            volume=("volume", "sum"),
            observations=("price_median", "size"),
        )
        .sort_values("date")
    )

    daily["return_pct"] = (
        daily["price_median"].pct_change() * 100
    )

    return daily


def save_chart(
    daily: pd.DataFrame,
    item: str,
    output_dir: Path,
    currency_label: str,
) -> None:
    fig, ax_price = plt.subplots(
        figsize=(14, 7)
    )

    price_line = ax_price.plot(
        daily["date"],
        daily["price_median"],
        color="tab:blue",
        linewidth=1.5,
        label="Median price",
    )

    ax_price.set_xlabel("Date")

    ax_price.set_ylabel(
        f"Median price ({currency_label})",
        color="tab:blue",
    )

    ax_price.tick_params(
        axis="y",
        labelcolor="tab:blue",
    )

    ax_price.grid(
        True,
        alpha=0.25,
    )

    ax_volume = ax_price.twinx()

    volume_line = ax_volume.plot(
        daily["date"],
        daily["volume"],
        color="tab:orange",
        linewidth=0.9,
        alpha=0.7,
        label="Sales volume",
    )

    ax_volume.set_ylabel(
        "Units sold",
        color="tab:orange",
    )

    ax_volume.tick_params(
        axis="y",
        labelcolor="tab:orange",
    )

    ax_price.set_title(
        f"Steam price and sales volume history\n{item}"
    )

    lines = price_line + volume_line
    labels = [
        line.get_label()
        for line in lines
    ]

    ax_price.legend(
        lines,
        labels,
        loc="upper left",
    )

    fig.tight_layout()

    fig.savefig(
        output_dir
        / "steam_price_and_volume_history.png",
        dpi=180,
    )

    plt.close(fig)


def save_summary(
    daily: pd.DataFrame,
    item: str,
    output_dir: Path,
) -> None:
    first = daily.iloc[0]
    last = daily.iloc[-1]

    total_change = (
        (
            last["price_median"]
            / first["price_median"]
        )
        - 1
    ) * 100

    summary = pd.DataFrame(
        [
            {
                "item": item,
                "first_date": (
                    first["date"]
                    .date()
                    .isoformat()
                ),
                "last_date": (
                    last["date"]
                    .date()
                    .isoformat()
                ),
                "days_with_data": len(daily),
                "first_price": first["price_median"],
                "last_price": last["price_median"],
                "total_change_pct": total_change,
                "total_volume": int(
                    daily["volume"].sum()
                ),
                "minimum_price": (
                    daily["price_median"].min()
                ),
                "maximum_price": (
                    daily["price_median"].max()
                ),
                "source": (
                    "Steam Community Market"
                ),
                "price_definition": (
                    "median transaction prices "
                    "reported by Steam"
                ),
            }
        ]
    )

    summary.to_csv(
        output_dir / "steam_summary.csv",
        index=False,
    )


async def fetch_history(
    item: str,
    profile_dir: Path,
) -> dict:
    listing_url = (
        "https://steamcommunity.com/"
        "market/listings/"
        f"{APP_ID}/{quote(item, safe='')}"
    )

    history_url = (
        "https://steamcommunity.com/"
        "market/pricehistory/"
        f"?appid={APP_ID}"
        f"&market_hash_name={quote(item, safe='')}"
    )

    async with async_playwright() as p:
        context = (
            await p.chromium.launch_persistent_context(
                user_data_dir=str(profile_dir),
                headless=False,
            )
        )

        if context.pages:
            page = context.pages[0]
        else:
            page = await context.new_page()

        print(
            "\nOpening Steam in the browser..."
        )

        await page.goto(
            listing_url,
            wait_until="domcontentloaded",
        )

        print(
            '\nSign in to Steam in the open browser window if needed.'
        )

        await asyncio.to_thread(
            input,
            'Once signed in and the market is visible, return here and press Enter...',
        )

        result = await page.evaluate(
            """async (url) => {
                const response = await fetch(url, {
                    method: "GET",
                    credentials: "include",
                    headers: {
                        "Accept": "application/json"
                    }
                });

                const text = await response.text();

                return {
                    status: response.status,
                    ok: response.ok,
                    text: text
                };
            }""",
            history_url,
        )

        await context.close()

    if not result["ok"]:
        raise RuntimeError(
            "Steam returned HTTP "
            f"{result['status']} "
            "for price history."
        )

    try:
        payload = json.loads(
            result["text"]
        )
    except json.JSONDecodeError as exc:
        preview = result["text"][:300]

        raise RuntimeError(
            "Steam returned a non-JSON response. "
            "Response preview:\n"
            + preview
        ) from exc

    if not payload.get("success"):
        raise RuntimeError(
            'Steam returned success=false. Check login and market availability.'
        )

    prices = payload.get("prices")

    if not isinstance(prices, list) or not prices:
        raise RuntimeError(
            "Steam returned an empty price history."
        )

    return payload


async def async_main() -> int:
    args = parse_args()

    output_dir = Path(args.output)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    profile_dir = Path(args.profile)

    profile_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Item: {args.item}")

    print(
        f"Output directory: "
        f"{output_dir.resolve()}"
    )

    print(
        f"Browser profile: "
        f"{profile_dir.resolve()}"
    )

    payload = await fetch_history(
        args.item,
        profile_dir,
    )

    raw_df = normalize_history(
        payload["prices"]
    )

    daily_df = aggregate_daily(
        raw_df
    )

    raw_df.to_csv(
        output_dir / "steam_raw.csv",
        index=False,
    )

    daily_df.to_csv(
        output_dir / "steam_daily.csv",
        index=False,
    )

    save_summary(
        daily_df,
        args.item,
        output_dir,
    )

    save_chart(
        daily_df,
        args.item,
        output_dir,
        args.currency_label,
    )

    print("\nDone.")

    print(
        "Date range: "
        f"{daily_df['date'].min().date()} – "
        f"{daily_df['date'].max().date()}"
    )

    print(
        f"Days with data: "
        f"{len(daily_df)}"
    )

    print("Created files:")

    for name in [
        "steam_raw.csv",
        "steam_daily.csv",
        "steam_summary.csv",
        "steam_price_and_volume_history.png",
    ]:
        print(f"  - {name}")

    print(
        '\nWARNING: .steam_browser_profile contains an authenticated browser session. Never publish it.'
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        asyncio.run(
            async_main()
        )
    )