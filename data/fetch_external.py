"""External context ingestion: Open-Meteo weather, Nager.Date BR holidays, and FRED macro.

Owner: Track 1 (Data Engineering, External APIs & KPI Decomposition)

All external APIs are 100% free and keyless:
  - Open-Meteo Historical Weather Archive API (daily precipitation & max/min temp)
  - Nager.Date Public Holidays API (Brazil 2016-2018 national holidays)
  - FRED Direct CSV downloads (USD/BRL exchange rate, Brazil CPI, Consumer Confidence)

Resilience rule:
  1. Attempt live API fetches (unless `skip_api=True`) and cache outputs to Parquet under
     `data/external/`.
  2. If network is unavailable or rate-limited, cleanly fall back to pre-cached Parquet files
     in `data/external_cache/` (committed to Git), or generate deterministic realistic fallbacks
     so the PoC always runs zero-config offline.

TODO(full-solution — Track 1):
  - Expand city coverage from Top 10 cities to top 50 Brazilian municipalities via Olist
    geolocation centroids.
  - Add hourly precipitation intensity & regional weather severity indices.
  - Add automated freshness/checksum audit logging into `outputs/data_quality_audit.json`.
"""

from __future__ import annotations

import io
from datetime import date, timedelta
from typing import Dict

import numpy as np
import pandas as pd
import requests

from src.common.config import (
    BLACK_FRIDAY_DATES,
    END_DATE,
    EXTERNAL_CACHE_DIR,
    EXTERNAL_DATA_DIR,
    FRED_SERIES,
    START_DATE,
    STRIKE_END,
    STRIKE_START,
    WEATHER_LOCATIONS,
)

# Historical Brazilian national holidays (2016-2018) used for offline fallback
FALLBACK_BR_HOLIDAYS = {
    # 2016
    "2016-09-07": "Independencia do Brasil",
    "2016-10-12": "Nossa Senhora Aparecida",
    "2016-11-02": "Finados",
    "2016-11-15": "Proclamacao da Republica",
    "2016-12-25": "Natal",
    # 2017
    "2017-01-01": "Confraternizacao Universal",
    "2017-02-28": "Carnaval",
    "2017-04-14": "Sexta-feira Santa",
    "2017-04-21": "Tiradentes",
    "2017-05-01": "Dia do Trabalhador",
    "2017-06-15": "Corpus Christi",
    "2017-09-07": "Independencia do Brasil",
    "2017-10-12": "Nossa Senhora Aparecida",
    "2017-11-02": "Finados",
    "2017-11-15": "Proclamacao da Republica",
    "2017-12-25": "Natal",
    # 2018
    "2018-01-01": "Confraternizacao Universal",
    "2018-02-13": "Carnaval",
    "2018-03-30": "Sexta-feira Santa",
    "2018-04-21": "Tiradentes",
    "2018-05-01": "Dia do Trabalhador",
    "2018-05-31": "Corpus Christi",
    "2018-09-07": "Independencia do Brasil",
}


def _add_rolling_rain(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 3-day cumulative rainfall per (city, state) for flooding/roadblock buildup."""
    if df.empty:
        df["rolling_3day_rain_mm"] = pd.Series(dtype=float)
        return df
    out = df.sort_values(["state", "city", "weather_date"]).reset_index(drop=True)
    out["rolling_3day_rain_mm"] = (
        out.groupby(["state", "city"])["precipitation_mm"]
        .transform(lambda s: s.rolling(3, min_periods=1).sum())
        .round(2)
    )
    return out


def _build_offline_weather() -> pd.DataFrame:
    """Generate realistic Brazil seasonal daily weather fallback across all 28 locations."""
    rng = np.random.default_rng(42)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    rows = []
    for c in WEATHER_LOCATIONS:
        doy = dates.dayofyear.to_numpy()
        # Southern Hemisphere summer rain peak (Dec-Mar) + realistic tropical storm bursts
        seasonal_rain_prob = 0.22 + 0.16 * np.cos(2 * np.pi * (doy - 25) / 365.0)
        if c["macro_region"] == "North":
            seasonal_rain_prob = np.clip(seasonal_rain_prob + 0.15, 0.1, 0.75)
        is_rainy = rng.random(len(dates)) < seasonal_rain_prob
        precip = np.where(is_rainy, rng.gamma(shape=1.6, scale=11.0, size=len(dates)), 0.0)
        # Inject regional storm clusters
        storm_days = rng.random(len(dates)) < 0.045
        precip = np.where(storm_days, precip + rng.uniform(18.0, 55.0, size=len(dates)), precip)
        base_temp = 29.0 if c["lat"] > -16 else (25.5 if c["lat"] > -24 else 22.5)
        temp_max = base_temp + 4.0 * np.cos(2 * np.pi * (doy - 20) / 365.0) + rng.normal(0, 2.0, len(dates))
        temp_min = temp_max - rng.uniform(6.0, 10.5, len(dates))
        for d, pr, tmax, tmin in zip(dates, precip, temp_max, temp_min):
            rows.append(
                {
                    "weather_date": d.date(),
                    "city": c["city"],
                    "state": c["state"],
                    "macro_region": c["macro_region"],
                    "precipitation_mm": round(float(pr), 2),
                    "temp_max_c": round(float(tmax), 2),
                    "temp_min_c": round(float(tmin), 2),
                }
            )
    return _add_rolling_rain(pd.DataFrame(rows))


def fetch_weather_daily(skip_api: bool = False, refresh_cache: bool = False) -> tuple[pd.DataFrame, str]:
    """Fetch daily historical weather for all 27 Brazilian state capitals + Campinas from Open-Meteo."""
    out_path = EXTERNAL_DATA_DIR / "weather_daily.parquet"
    cache_path = EXTERNAL_CACHE_DIR / "weather_daily.parquet"
    EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not skip_api:
        try:
            url = "https://archive-api.open-meteo.com/v1/archive"
            params = {
                "latitude": ",".join(str(c["lat"]) for c in WEATHER_LOCATIONS),
                "longitude": ",".join(str(c["lon"]) for c in WEATHER_LOCATIONS),
                "start_date": START_DATE,
                "end_date": END_DATE,
                "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min",
                "timezone": "America/Sao_Paulo",
            }
            resp = requests.get(url, params=params, timeout=35)
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict):
                payload = [payload]
            if len(payload) != len(WEATHER_LOCATIONS):
                raise ValueError(f"Expected {len(WEATHER_LOCATIONS)} weather payloads, got {len(payload)}")
            frames = []
            for city_info, city_payload in zip(WEATHER_LOCATIONS, payload):
                daily = city_payload["daily"]
                df_c = pd.DataFrame(
                    {
                        "weather_date": pd.to_datetime(daily["time"]).date,
                        "city": city_info["city"],
                        "state": city_info["state"],
                        "macro_region": city_info["macro_region"],
                        "precipitation_mm": pd.to_numeric(pd.Series(daily["precipitation_sum"]), errors="coerce").fillna(0.0).round(2),
                        "temp_max_c": pd.to_numeric(pd.Series(daily["temperature_2m_max"]), errors="coerce").fillna(25.0).round(2),
                        "temp_min_c": pd.to_numeric(pd.Series(daily["temperature_2m_min"]), errors="coerce").fillna(17.0).round(2),
                    }
                )
                frames.append(df_c)
            weather_df = _add_rolling_rain(pd.concat(frames, ignore_index=True))
            weather_df.to_parquet(out_path, index=False)
            if refresh_cache or not cache_path.exists():
                weather_df.to_parquet(cache_path, index=False)
            return weather_df, "live_open_meteo_api"
        except Exception:
            pass

    if cache_path.exists():
        weather_df = pd.read_parquet(cache_path)
        if "rolling_3day_rain_mm" not in weather_df.columns:
            weather_df = _add_rolling_rain(weather_df)
        weather_df.to_parquet(out_path, index=False)
        return weather_df, "offline_cache_parquet"

    weather_df = _build_offline_weather()
    weather_df.to_parquet(out_path, index=False)
    weather_df.to_parquet(cache_path, index=False)
    return weather_df, "offline_synthetic_fallback"


def _build_holidays_calendar(holiday_map: Dict[str, str]) -> pd.DataFrame:
    """Expand national holidays + Black Friday + May 2018 strike onto a full daily calendar."""
    dates = pd.date_range(START_DATE, END_DATE, freq="D")
    bf_window = set()
    for bf_str in BLACK_FRIDAY_DATES:
        bf_dt = date.fromisoformat(bf_str)
        for offset in range(-1, 5):
            bf_window.add((bf_dt + timedelta(days=offset)).isoformat())

    strike_start = date.fromisoformat(STRIKE_START)
    strike_end = date.fromisoformat(STRIKE_END)

    rows = []
    for d in dates:
        iso = d.date().isoformat()
        is_hol = int(iso in holiday_map)
        is_bf = int(iso in bf_window)
        is_strike = int(strike_start <= d.date() <= strike_end)
        if is_strike:
            event_name = "May 2018 Brazil Truckers Strike"
        elif is_bf:
            event_name = "Black Friday Surge"
        elif is_hol:
            event_name = holiday_map[iso]
        else:
            event_name = "regular_day"
        rows.append(
            {
                "calendar_date": d.date(),
                "is_national_holiday": is_hol,
                "is_black_friday_window": is_bf,
                "is_strike_window": is_strike,
                "event_name": event_name,
            }
        )
    return pd.DataFrame(rows)


def fetch_holidays_br(skip_api: bool = False, refresh_cache: bool = False) -> tuple[pd.DataFrame, str]:
    """Fetch Brazilian public holidays (2016-2018) from Nager.Date API + retail/strike events."""
    out_path = EXTERNAL_DATA_DIR / "holidays_br.parquet"
    cache_path = EXTERNAL_CACHE_DIR / "holidays_br.parquet"
    EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not skip_api:
        try:
            holiday_map: Dict[str, str] = {}
            for year in (2016, 2017, 2018):
                url = f"https://date.nager.at/api/v3/PublicHolidays/{year}/BR"
                resp = requests.get(url, timeout=12)
                resp.raise_for_status()
                for item in resp.json():
                    holiday_map[item["date"]] = item.get("localName") or item.get("name") or "Holiday"
            holidays_df = _build_holidays_calendar(holiday_map)
            holidays_df.to_parquet(out_path, index=False)
            if refresh_cache or not cache_path.exists():
                holidays_df.to_parquet(cache_path, index=False)
            return holidays_df, "live_nager_date_api"
        except Exception:
            pass

    if cache_path.exists():
        holidays_df = pd.read_parquet(cache_path)
        holidays_df.to_parquet(out_path, index=False)
        return holidays_df, "offline_cache_parquet"

    holidays_df = _build_holidays_calendar(FALLBACK_BR_HOLIDAYS)
    holidays_df.to_parquet(out_path, index=False)
    holidays_df.to_parquet(cache_path, index=False)
    return holidays_df, "offline_synthetic_fallback"


def _build_offline_macro() -> pd.DataFrame:
    """Realistic 2016-2018 monthly Brazil macro indicators matching historical FRED trajectories."""
    months = pd.period_range("2016-09", "2018-09", freq="M")
    n = len(months)
    # Historical approximate trajectories: USD/BRL ~3.20 -> 3.90 (jump May-Aug 2018),
    # CPI index (2015=100) ~110 -> 117, Consumer confidence ~98 -> 99.5 (dip May 2018)
    t = np.linspace(0, 1, n)
    usd_brl = np.round(3.20 + 0.12 * np.sin(2 * np.pi * t) + 0.55 * np.maximum(0, t - 0.72) / 0.28, 4)
    cpi = np.round(110.2 + 6.8 * t + 0.3 * np.sin(4 * np.pi * t), 2)
    conf = np.round(98.5 + 1.8 * t - np.where(months.astype(str).isin(["2018-05", "2018-06"]), 2.1, 0.0), 2)
    return pd.DataFrame(
        {
            "year_month": months.astype(str),
            "usd_brl_rate": usd_brl,
            "br_cpi_index": cpi,
            "br_consumer_confidence": conf,
        }
    )


def fetch_fred_macro(skip_api: bool = False, refresh_cache: bool = False) -> tuple[pd.DataFrame, str]:
    """Load Brazil monthly macro series from keyless FRED CSV endpoints."""
    out_path = EXTERNAL_DATA_DIR / "macro_br.parquet"
    cache_path = EXTERNAL_CACHE_DIR / "macro_br.parquet"
    EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    if not skip_api:
        try:
            monthly_frames = []
            for series_id, col_name in FRED_SERIES.items():
                url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
                resp = requests.get(url, timeout=15)
                resp.raise_for_status()
                df = pd.read_csv(io.StringIO(resp.text))
                date_col, val_col = df.columns[0], df.columns[1]
                df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
                df[col_name] = pd.to_numeric(df[val_col], errors="coerce")
                df = df.dropna(subset=[date_col, col_name])
                df = df[(df[date_col] >= "2016-09-01") & (df[date_col] <= "2018-09-30")]
                df["year_month"] = df[date_col].dt.strftime("%Y-%m")
                monthly_frames.append(df.groupby("year_month", as_index=False)[col_name].mean())

            merged = monthly_frames[0]
            for mf in monthly_frames[1:]:
                merged = merged.merge(mf, on="year_month", how="outer")
            merged = merged.sort_values("year_month").ffill().bfill()
            merged = merged[(merged["year_month"] >= "2016-09") & (merged["year_month"] <= "2018-09")]
            if len(merged) >= 20:
                merged.to_parquet(out_path, index=False)
                if refresh_cache or not cache_path.exists():
                    merged.to_parquet(cache_path, index=False)
                return merged, "live_fred_csv"
        except Exception:
            pass

    if cache_path.exists():
        macro_df = pd.read_parquet(cache_path)
        macro_df.to_parquet(out_path, index=False)
        return macro_df, "offline_cache_parquet"

    macro_df = _build_offline_macro()
    macro_df.to_parquet(out_path, index=False)
    macro_df.to_parquet(cache_path, index=False)
    return macro_df, "offline_synthetic_fallback"


def fetch_all_external(skip_api: bool = False, refresh_cache: bool = False) -> Dict[str, str]:
    """Fetch/load all three external context datasets and return provenance metadata."""
    _, weather_src = fetch_weather_daily(skip_api=skip_api, refresh_cache=refresh_cache)
    _, hol_src = fetch_holidays_br(skip_api=skip_api, refresh_cache=refresh_cache)
    _, macro_src = fetch_fred_macro(skip_api=skip_api, refresh_cache=refresh_cache)
    return {
        "weather_daily": weather_src,
        "holidays_br": hol_src,
        "macro_br": macro_src,
    }


if __name__ == "__main__":
    sources = fetch_all_external()
    print("External context fetched:", sources)
