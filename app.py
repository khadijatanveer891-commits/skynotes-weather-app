import os
import re
import textwrap
from datetime import datetime
from pathlib import Path

import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables from .env (local) or Streamlit Secrets (cloud)
load_dotenv(override=True)

REPORTS_DIR = Path("generated_reports")
REPORTS_DIR.mkdir(exist_ok=True)

# Ensure Streamlit's root primaryColor is Matcha green (#265C44)
STREAMLIT_DIR = Path(".streamlit")
STREAMLIT_DIR.mkdir(exist_ok=True)
CONFIG_TOML = STREAMLIT_DIR / "config.toml"
if not CONFIG_TOML.exists() or "#265C44" not in CONFIG_TOML.read_text(encoding="utf-8", errors="ignore"):
    CONFIG_TOML.write_text(
        '[theme]\n'
        'base = "light"\n'
        'primaryColor = "#265C44"\n'
        'backgroundColor = "#F3F7F4"\n'
        'secondaryBackgroundColor = "#E8F0EB"\n'
        'textColor = "#16221C"\n',
        encoding="utf-8",
    )


def get_google_api_key() -> str:
    """Read GOOGLE_API_KEY from environment or Streamlit Cloud secrets."""
    env_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_key = str(st.secrets.get("GOOGLE_API_KEY", "")).strip()
        if secret_key:
            os.environ["GOOGLE_API_KEY"] = secret_key
            return secret_key
    except Exception:
        pass
    return ""


def find_latest_pdf() -> Path | None:
    """Return the most recently generated PDF in generated_reports/."""
    pdfs = sorted(REPORTS_DIR.glob("*.pdf"), key=lambda p: p.stat().st_mtime, reverse=True)
    return pdfs[0] if pdfs else None


# =========================================================
# 1. WEATHER & PDF TOOLS (FAST, ACCURATE, GROUNDED)
# =========================================================

WEATHER_CODE_MAP = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

WEATHER_ICON_MAP = {
    0: "☀️",
    1: "🌤️",
    2: "⛅",
    3: "☁️",
    45: "🌫️",
    48: "🌫️",
    51: "🌦️",
    53: "🌦️",
    55: "🌧️",
    61: "🌧️",
    63: "🌧️",
    65: "🌧️",
    71: "🌨️",
    73: "🌨️",
    75: "❄️",
    80: "🌦️",
    81: "🌧️",
    82: "⛈️",
    95: "⛈️",
    96: "⛈️",
    99: "⛈️",
}

KNOWN_VALLEY_COORDS = {
    "neelum": {"name": "Neelum Valley", "admin1": "Azad Kashmir", "country": "Pakistan", "latitude": 34.5985, "longitude": 73.9073},
    "neelam": {"name": "Neelum Valley", "admin1": "Azad Kashmir", "country": "Pakistan", "latitude": 34.5985, "longitude": 73.9073},
    "naran": {"name": "Naran", "admin1": "Khyber Pakhtunkhwa", "country": "Pakistan", "latitude": 34.9093, "longitude": 73.6507},
    "kaghan": {"name": "Kaghan Valley", "admin1": "Khyber Pakhtunkhwa", "country": "Pakistan", "latitude": 34.7786, "longitude": 73.5269},
    "hunza": {"name": "Hunza Valley", "admin1": "Gilgit-Baltistan", "country": "Pakistan", "latitude": 36.3167, "longitude": 74.6500},
    "skardu": {"name": "Skardu", "admin1": "Gilgit-Baltistan", "country": "Pakistan", "latitude": 35.2971, "longitude": 75.6333},
    "swat": {"name": "Swat Valley", "admin1": "Khyber Pakhtunkhwa", "country": "Pakistan", "latitude": 35.2227, "longitude": 72.4258},
    "kalam": {"name": "Kalam", "admin1": "Khyber Pakhtunkhwa", "country": "Pakistan", "latitude": 35.4902, "longitude": 72.5796},
    "murree": {"name": "Murree", "admin1": "Punjab", "country": "Pakistan", "latitude": 33.9070, "longitude": 73.3943},
    "gilgit": {"name": "Gilgit", "admin1": "Gilgit-Baltistan", "country": "Pakistan", "latitude": 35.9208, "longitude": 74.3089},
    "chitral": {"name": "Chitral", "admin1": "Khyber Pakhtunkhwa", "country": "Pakistan", "latitude": 35.8518, "longitude": 71.7864},
    "fairy meadows": {"name": "Fairy Meadows", "admin1": "Gilgit-Baltistan", "country": "Pakistan", "latitude": 35.3875, "longitude": 74.5789},
}


def _http_get_json(url: str, params: dict, attempts: int = 2) -> dict:
    """Fast HTTP GET helper with short timeout."""
    last_err = None
    headers = {
        "User-Agent": "SkyNotesWeatherZine/1.0 (Streamlit)",
        "Connection": "close",
    }
    for _ in range(attempts):
        try:
            with requests.Session() as session:
                resp = session.get(url, params=params, headers=headers, timeout=6)
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Network request failed: {last_err}")


def _extract_city_name(raw_query: str) -> str:
    """Extract clean city/valley name from conversational questions like 'snowfall chance today in New York'."""
    text = raw_query.strip()
    # First check explicit prepositions like 'in New York' or 'to Naran'
    prep_match = re.search(
        r"\b(?:in|at|for|to|around|near)\s+([a-zA-Z\s,-]{2,40})$",
        text,
        flags=re.IGNORECASE,
    )
    if prep_match:
        candidate = prep_match.group(1)
    else:
        candidate = text

    cleaned = re.sub(
        r"\b(check|live|weather|in|and|predict|any|storms?|thunderstorms?|rain|snow|snowfall|chance|chances|probability|temperature|wind|humidity|or|the|next|24|hours?|forecast|for|what|is|of|at|it|safe|to|travel|visit|go|trip|this|week|weekend|today|tody|tomorrow|tonight|now|currently|should|i|wear|carry|bring|will|there|be)\b",
        " ",
        candidate,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[^a-zA-Z\s,-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,-")
    return cleaned if cleaned else text


def _geocode_location(query: str) -> dict | None:
    """Resolve location coordinates with known mountain valley overrides and progressive fallbacks."""
    extracted = _extract_city_name(query)
    lower_q = extracted.lower()

    for key, coords in KNOWN_VALLEY_COORDS.items():
        if key in lower_q:
            return coords

    no_valley = re.sub(r"\bvalley\b", "", extracted, flags=re.IGNORECASE).strip(" ,-")
    candidates = []
    for item in (
        extracted,
        no_valley,
        extracted.split(",")[0].strip(),
        no_valley.split()[0].strip() if no_valley.split() else "",
        query.strip(),
    ):
        if item and item not in candidates:
            candidates.append(item)

    for candidate in candidates:
        geo_data = _http_get_json(
            "https://geocoding-api.open-meteo.com/v1/search",
            {"name": candidate, "count": 5, "language": "en", "format": "json"},
            attempts=2,
        )
        results = geo_data.get("results") or []
        if results:
            query_tokens = {t.lower() for t in re.findall(r"[a-zA-Z]+", extracted)}
            for r in results:
                country = (r.get("country") or "").lower()
                admin1 = (r.get("admin1") or "").lower()
                if any(tok in country or tok in admin1 for tok in query_tokens if len(tok) > 2):
                    return r
            return results[0]
    return None


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_google_live_weather(city_query: str) -> str:
    """Fetch verified real-time weather grounded with Google Search so numbers match Google Weather."""
    api_key = get_google_api_key()
    if not api_key:
        return ""
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=18000),
    )
    prompt = (
        f"Live weather & 7-day forecast in '{city_query}' right now. "
        "Reply ONLY with compact lines:\n"
        "CURRENT CONDITION: <condition>\n"
        "TEMPERATURE: <number> °C (Feels like <number> °C)\n"
        "HUMIDITY: <number>%\n"
        "WIND: <number> km/h\n"
        "RAIN/SNOW PROBABILITY: <number>%\n"
        "7-DAY OUTLOOK: <brief highs/lows & precipitation>"
    )
    for model_name in ("gemini-3.1-flash-lite", "gemini-3.0-flash"):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.0,
                ),
            )
            txt = (response.text or "").strip()
            if txt:
                return txt
        except Exception:
            continue
    return ""


@st.cache_data(ttl=300, show_spinner=False)
def fetch_live_weather_telemetry_text(city: str) -> str:
    """Cached telemetry collector combining Google Search grounding + Open-Meteo 7-day forecast."""
    target_city = _extract_city_name(city)
    google_live = _fetch_google_live_weather(target_city or city)
    try:
        place = _geocode_location(city)
        if not place:
            if google_live:
                return f"LOCATION: {target_city}\nVERIFIED GOOGLE LIVE WEATHER:\n{google_live}"
            return f"Could not find location coordinates for '{city}'."

        lat = place["latitude"]
        lon = place["longitude"]
        resolved_name = place.get("name", target_city)
        country = place.get("country", "")
        admin1 = place.get("admin1", "")

        wx = _http_get_json(
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude": lat,
                "longitude": lon,
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "precipitation,rain,weather_code,surface_pressure,"
                    "wind_speed_10m,wind_gusts_10m"
                ),
                "hourly": (
                    "temperature_2m,precipitation_probability,precipitation,"
                    "weather_code,wind_gusts_10m"
                ),
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max,wind_speed_10m_max"
                ),
                "forecast_days": 7,
                "timezone": "auto",
            },
        )

        curr = wx.get("current", {})
        w_code = curr.get("weather_code", 0)
        condition = WEATHER_CODE_MAP.get(w_code, f"Weather code {w_code}")

        hourly = wx.get("hourly", {})
        times = hourly.get("time", [])[:24]
        probs = hourly.get("precipitation_probability", [])[:24]
        precips = hourly.get("precipitation", [])[:24]
        codes = hourly.get("weather_code", [])[:24]
        gusts = hourly.get("wind_gusts_10m", [])[:24]

        max_rain_prob = max([p for p in probs if p is not None], default=0)
        max_gust = max(
            [g for g in gusts if g is not None],
            default=curr.get("wind_gusts_10m", 0),
        )

        storm_hours = []
        for t, p, pr, c, g in zip(times, probs, precips, codes, gusts):
            if (
                (p is not None and p >= 45)
                or (c in (71, 73, 75, 80, 81, 82, 95, 96, 99))
                or (g is not None and g >= 45)
            ):
                hour_label = t.split("T")[-1] if "T" in t else t
                desc = WEATHER_CODE_MAP.get(c, "Unsettled")
                storm_hours.append(
                    f"- {hour_label}: {desc}, Precip Prob {p}%, Precip {pr} mm, Gusts {g} km/h"
                )

        if max_rain_prob >= 70 or any(c in (95, 96, 99) for c in codes) or (max_gust or 0) >= 55:
            storm_risk = "HIGH STORM / SEVERE PRECIPITATION RISK"
        elif max_rain_prob >= 35 or (max_gust or 0) >= 38:
            storm_risk = "MODERATE PRECIPITATION / GUSTY WIND RISK"
        else:
            storm_risk = "LOW STORM RISK (STABLE CONDITIONS)"

        daily = wx.get("daily", {})
        d_dates = daily.get("time", [])[:7]
        d_codes = daily.get("weather_code", [])[:7]
        d_max = daily.get("temperature_2m_max", [])[:7]
        d_min = daily.get("temperature_2m_min", [])[:7]
        d_rain = daily.get("precipitation_probability_max", [])[:7]
        d_wind = daily.get("wind_speed_10m_max", [])[:7]

        week_lines = []
        for dt_str, dc, tmax, tmin, drain, dwind in zip(
            d_dates, d_codes, d_max, d_min, d_rain, d_wind
        ):
            try:
                day_lbl = datetime.strptime(dt_str, "%Y-%m-%d").strftime("%a %b %d")
            except Exception:
                day_lbl = dt_str
            cond_lbl = WEATHER_CODE_MAP.get(dc, "Clear")
            week_lines.append(
                f"- {day_lbl}: {cond_lbl} | High {tmax}°C / Low {tmin}°C | Precip {drain or 0}% | Wind {dwind or 0} km/h"
            )

        location_label = ", ".join(part for part in [resolved_name, admin1, country] if part)
        storm_breakdown = (
            "\n".join(storm_hours[:6])
            if storm_hours
            else "- No significant rain, snow, or storm spikes in the next 24 hours."
        )
        week_breakdown = "\n".join(week_lines) if week_lines else "- 7-day data unavailable."

        google_section = (
            f"VERIFIED GOOGLE LIVE WEATHER (PRIMARY SOURCE):\n{google_live}\n\n"
            if google_live
            else ""
        )

        return (
            f"{google_section}"
            f"LOCATION: {location_label} ({lat:.2f}, {lon:.2f})\n"
            f"OBSERVATION TIME: {curr.get('time', 'N/A')} ({wx.get('timezone', 'local')})\n"
            f"CURRENT CONDITION: {condition}\n"
            f"TEMPERATURE: {curr.get('temperature_2m')} °C (Feels like {curr.get('apparent_temperature')} °C)\n"
            f"HUMIDITY: {curr.get('relative_humidity_2m')}%\n"
            f"WIND: {curr.get('wind_speed_10m')} km/h (Gusts up to {curr.get('wind_gusts_10m')} km/h)\n"
            f"SURFACE PRESSURE: {curr.get('surface_pressure')} hPa\n"
            f"24H PEAK PRECIP PROBABILITY: {max_rain_prob}%\n"
            f"24H PEAK WIND GUSTS: {max_gust} km/h\n"
            f"STORM ASSESSMENT: {storm_risk}\n"
            f"NOTABLE 24H WINDOWS:\n{storm_breakdown}\n"
            f"7-DAY UPCOMING FORECAST:\n{week_breakdown}"
        )
    except Exception as exc:
        if google_live:
            return f"LOCATION: {target_city}\nVERIFIED GOOGLE LIVE WEATHER:\n{google_live}"
        return f"Telemetry lookup failed for '{city}': {exc}"


@tool
def get_live_weather_and_storm_telemetry(city: str) -> str:
    """Fetch live weather (grounded with Google Search + Open-Meteo), wind, humidity, pressure, and 7-day forecast."""
    return fetch_live_weather_telemetry_text(city)


def _write_minimal_fallback_pdf(pdf_path: Path, title: str, body: str) -> None:
    """Zero-dependency pure-Python PDF writer so PDF generation never fails."""
    clean_lines = [title, "=" * min(len(title), 65), ""]
    for raw_line in body.splitlines():
        ascii_line = raw_line.encode("latin-1", "replace").decode("latin-1")
        wrapped = textwrap.wrap(ascii_line, width=82) or [""]
        clean_lines.extend(wrapped)
    clean_lines = clean_lines[:52]

    content_ops = ["BT", "/F1 10 Tf", "50 760 Td", "13 TL"]
    for line in clean_lines:
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        content_ops.append(f"({escaped}) Tj")
        content_ops.append("T*")
    content_ops.append("ET")
    stream_bytes = "\n".join(content_ops).encode("latin-1")

    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream_bytes)} >> stream\n".encode("latin-1")
        + stream_bytes
        + b"\nendstream endobj\n",
    ]

    header = b"%PDF-1.4\n"
    offsets = []
    body_blob = bytearray(header)
    for obj in objects:
        offsets.append(len(body_blob))
        body_blob.extend(obj)

    xref_offset = len(body_blob)
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1")]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("latin-1"))

    trailer = (
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("latin-1")

    pdf_path.write_bytes(bytes(body_blob) + b"".join(xref) + trailer)


@tool
def save_weather_bulletin_pdf(city_or_topic: str, headline: str, bulletin_body: str) -> str:
    """Save a formatted news-feed weather & storm PDF bulletin into generated_reports/."""
    safe_slug = (
        re.sub(r"[^a-zA-Z0-9]+", "_", city_or_topic.strip()).strip("_")
        or "Weather_Report"
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_path = REPORTS_DIR / f"{safe_slug}_{timestamp}.pdf"

    clean_headline = re.sub(r"[#*_`]+", "", headline).strip()
    clean_body = re.sub(r"[#*_`]+", "", bulletin_body).strip()
    issued_stamp = (
        f"SkyNotes Meteorological Dispatch  |  "
        f"Issued {datetime.now().strftime('%B %d, %Y at %I:%M %p')}"
    )

    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=16)
        pdf.add_page()

        pdf.set_fill_color(38, 92, 68)
        pdf.rect(0, 0, 210, 24, style="F")
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_xy(14, 8)
        pdf.cell(0, 8, "SKYNOTES WEATHER & STORM DISPATCH")

        pdf.set_text_color(88, 105, 96)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_xy(14, 29)
        pdf.cell(0, 6, issued_stamp.encode("latin-1", "replace").decode("latin-1"))

        pdf.set_text_color(22, 34, 28)
        pdf.set_font("Helvetica", "B", 15)
        pdf.set_xy(14, 38)
        pdf.multi_cell(
            182, 8, clean_headline.encode("latin-1", "replace").decode("latin-1")
        )

        pdf.ln(3)
        pdf.set_draw_color(215, 227, 220)
        pdf.line(14, pdf.get_y(), 196, pdf.get_y())
        pdf.ln(5)

        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(35, 45, 40)
        pdf.multi_cell(
            182, 6.5, clean_body.encode("latin-1", "replace").decode("latin-1")
        )
        pdf.output(str(pdf_path))
    except Exception:
        full_text = f"{issued_stamp}\n\n{clean_headline}\n\n{clean_body}"
        _write_minimal_fallback_pdf(
            pdf_path, "SKYNOTES WEATHER & STORM DISPATCH", full_text
        )

    return f"PDF saved successfully at: {pdf_path.as_posix()}"


# =========================================================
# 2. FAST GEMINI BRIEFING & RESPONSE PARSER
# =========================================================

def extract_final_text(result) -> str:
    """Safely extract clean readable text from LangChain AIMessage / content blocks without metadata."""
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()

    content = getattr(result, "content", None)
    if content is not None:
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict):
                    txt = block.get("text") or block.get("content") or ""
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt)
                else:
                    txt = getattr(block, "text", None)
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt)
            joined = "\n".join(p.strip() for p in parts if p and p.strip())
            if joined:
                return joined

    if isinstance(result, dict):
        messages = result.get("messages")
        if isinstance(messages, list) and messages:
            for msg in reversed(messages):
                role = getattr(msg, "type", None) or (
                    msg.get("role") if isinstance(msg, dict) else None
                )
                msg_content = (
                    getattr(msg, "content", None)
                    if not isinstance(msg, dict)
                    else msg.get("content")
                )
                if role in ("ai", "assistant", None) and msg_content:
                    extracted = extract_final_text(msg_content)
                    if extracted:
                        return extracted
        for key in ("output", "final_response", "report", "text"):
            val = result.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    raw_str = str(result).strip()
    marker = "' additional_kwargs={"
    if raw_str.startswith("content=[{'type': 'text', 'text': '") and marker in raw_str:
        inner = raw_str[len("content=[{'type': 'text', 'text': '") : raw_str.index(marker)]
        return inner.encode("utf-8").decode("unicode_escape").strip()
    return raw_str


@st.cache_resource
def load_fast_weather_llm(model_name: str = "gemini-3.1-flash-lite"):
    api_key = get_google_api_key()
    return ChatGoogleGenerativeAI(
        model=model_name,
        api_key=api_key,
        vertexai=False,
        temperature=0.1,
        max_retries=1,
        timeout=30,
    )


def _invoke_gemini_with_fallback(prompt: str) -> str:
    """Invoke Gemini with automatic model fallback and generous timeout so 504 errors don't happen."""
    last_exc = None
    for model_name in ("gemini-3.1-flash-lite", "gemini-3.0-flash", "gemini-flash-latest"):
        try:
            llm = load_fast_weather_llm(model_name)
            ai_msg = llm.invoke(prompt)
            text = extract_final_text(ai_msg)
            if text:
                return text
        except Exception as exc:
            last_exc = exc
            continue
    raise RuntimeError(str(last_exc))


@st.cache_data(ttl=300, show_spinner=False)
def _cached_llm_briefing(user_query: str, telemetry_report: str) -> str:
    """Cache concise LLM weather bulletin for 5 minutes so repeated queries respond immediately."""
    city_title = _extract_city_name(user_query) or user_query.strip()
    prompt = (
        "You are SkyNotes' meteorological editor. Prioritize 'VERIFIED GOOGLE LIVE WEATHER' numbers if present "
        "so your temperature, condition, wind, humidity, and weekly outlook match Google Weather accurately.\n"
        "Write a crisp 2-part weather & storm bulletin:\n"
        "Line 1: A short punchy newspaper headline (plain text, no markdown symbols).\n"
        "Line 2+: A clean markdown summary with bullet points for Current Condition, Temperature, Humidity, Wind, "
        "Surface Pressure, 24h Peak Rain/Storm Risk, and a concise 2-sentence storm & weekly outlook.\n\n"
        f"USER QUERY: {user_query}\n\n"
        f"LIVE TELEMETRY:\n{telemetry_report}"
    )
    try:
        return _invoke_gemini_with_fallback(prompt)
    except Exception:
        return f"### {city_title} — Live Telemetry Bulletin\n\n```\n{telemetry_report}\n```"


def generate_fast_forecast_and_pdf(user_query: str) -> tuple[str, Path | None]:
    """Fast 1-pass pipeline: fetch grounded telemetry, format concise briefing, and save PDF."""
    telemetry_report = fetch_live_weather_telemetry_text(user_query)
    city_title = _extract_city_name(user_query) or user_query.strip()
    report_md = _cached_llm_briefing(user_query, telemetry_report)

    lines = [ln.strip() for ln in report_md.splitlines() if ln.strip()]
    headline = re.sub(r"[#*_`]+", "", lines[0]) if lines else f"{city_title} Weather & Storm Bulletin"
    body = "\n".join(lines[1:]) if len(lines) > 1 else telemetry_report

    save_weather_bulletin_pdf.invoke(
        {
            "city_or_topic": city_title,
            "headline": headline,
            "bulletin_body": f"{body}\n\n--- 7-DAY & RAW TELEMETRY ---\n{telemetry_report}",
        }
    )
    return report_md, find_latest_pdf()


def answer_weather_agent_question(question: str, active_city: str, chat_history: list[dict]) -> str:
    """Answer any conversational weather question using live grounded telemetry + chat context."""
    target_city = _extract_city_name(question)
    if not target_city or target_city.lower() in ("it", "there", "today", "tomorrow", "week", "weather"):
        target_city = active_city or "Lahore"
    telemetry_report = fetch_live_weather_telemetry_text(target_city)

    recent_turns = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in chat_history[-4:]
    )
    prompt = (
        "You are SkyNotes' friendly, expert Weather & Storm AI Agent. "
        "Use the LIVE TELEMETRY below (prioritizing VERIFIED GOOGLE LIVE WEATHER if present) to answer the user's question accurately, concisely, and helpfully. "
        "You can answer questions about travel, clothing, rain/snow/storm timing, wind, temperature, or multi-day plans.\n\n"
        f"ACTIVE STATION: {active_city}\n"
        f"RECENT CHAT:\n{recent_turns}\n\n"
        f"USER QUESTION: {question}\n\n"
        f"LIVE TELEMETRY:\n{telemetry_report}"
    )
    try:
        return _invoke_gemini_with_fallback(prompt)
    except Exception as exc:
        return f"I couldn't reach the AI model right now ({exc}), but here is the live telemetry for **{target_city}**:\n\n```\n{telemetry_report}\n```"


# =========================================================
# 3. SKYNOTES CLOUD ZINE UI (MATCHA THEME + 7-DAY FORECAST)
# =========================================================

@st.cache_data(ttl=300, show_spinner=False)
def _fetch_pin_telemetry(city_name: str) -> dict:
    """Fetch live hourly & 7-day forecast telemetry for radar, 24h scrubber, and weekly cards."""
    clean_city = _extract_city_name(city_name) or "Lahore"
    try:
        loc = _geocode_location(clean_city)
        if not loc:
            return {}
        wx = _http_get_json(
            "https://api.open-meteo.com/v1/forecast",
            {
                "latitude": loc["latitude"],
                "longitude": loc["longitude"],
                "current": (
                    "temperature_2m,relative_humidity_2m,wind_gusts_10m,"
                    "surface_pressure,weather_code"
                ),
                "hourly": "temperature_2m,precipitation_probability,weather_code",
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_probability_max,wind_speed_10m_max"
                ),
                "forecast_days": 7,
                "timezone": "auto",
            },
            attempts=2,
        )
        curr = wx.get("current", {})
        hourly = wx.get("hourly", {}) or {}
        daily = wx.get("daily", {}) or {}
        temps = (hourly.get("temperature_2m") or [])[:25]
        probs = (hourly.get("precipitation_probability") or [])[:25]
        codes = (hourly.get("weather_code") or [])[:24]

        peak_rain = max([p for p in probs[:24] if p is not None], default=0)
        has_storm = any(c in (95, 96, 99) for c in codes if c is not None)

        weekly_days = []
        d_dates = (daily.get("time") or [])[:7]
        d_codes = (daily.get("weather_code") or [])[:7]
        d_max = (daily.get("temperature_2m_max") or [])[:7]
        d_min = (daily.get("temperature_2m_min") or [])[:7]
        d_rain = (daily.get("precipitation_probability_max") or [])[:7]
        d_wind = (daily.get("wind_speed_10m_max") or [])[:7]

        for idx, (dt_str, dc, tmax, tmin, drain, dwind) in enumerate(
            zip(d_dates, d_codes, d_max, d_min, d_rain, d_wind)
        ):
            try:
                dt_obj = datetime.strptime(dt_str, "%Y-%m-%d")
                day_name = "Today" if idx == 0 else dt_obj.strftime("%a")
                date_short = dt_obj.strftime("%b %d")
            except Exception:
                day_name = dt_str
                date_short = ""
            weekly_days.append(
                {
                    "day": day_name,
                    "date": date_short,
                    "icon": WEATHER_ICON_MAP.get(dc, "🌤️"),
                    "condition": WEATHER_CODE_MAP.get(dc, "Clear"),
                    "max": round(float(tmax), 1) if tmax is not None else 0,
                    "min": round(float(tmin), 1) if tmin is not None else 0,
                    "rain": int(drain) if drain is not None else 0,
                    "wind": round(float(dwind), 0) if dwind is not None else 0,
                }
            )

        return {
            "name": loc.get("name", clean_city),
            "temp": curr.get("temperature_2m"),
            "humidity": curr.get("relative_humidity_2m") or 0,
            "gusts": curr.get("wind_gusts_10m") or 0,
            "pressure": curr.get("surface_pressure") or 1014,
            "code": curr.get("weather_code", 0),
            "peak_rain": int(peak_rain),
            "has_storm": bool(has_storm),
            "hourly_temps": temps,
            "hourly_probs": probs,
            "weekly_days": weekly_days,
        }
    except Exception:
        return {}


def inject_cloud_zine_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,700;1,9..144,500&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root, .stApp, [data-testid="stAppViewContainer"] {
            --primary-color: #265C44 !important;
            --st-primary-color: #265C44 !important;
            --zine-bg: #F3F7F4;
            --zine-surface: #FFFFFF;
            --zine-tint: #E4EFE8;
            --zine-deep: #265C44;
            --zine-hover: #1C4633;
            --zine-soft: #D3E6DA;
            --ink: #16221C;
            --muted: #586960;
            --line: #D7E3DC;
        }

        .stApp {
            background-color: #F3F7F4;
            background-image:
                radial-gradient(circle at 12% 10%, rgba(163, 206, 179, 0.28) 0%, transparent 38%),
                radial-gradient(circle at 88% 18%, rgba(186, 222, 200, 0.24) 0%, transparent 42%),
                radial-gradient(#C7D8CE 0.85px, transparent 0.85px);
            background-size: 100% 100%, 100% 100%, 20px 20px;
            color: #16221C;
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }

        [data-testid="stSidebar"] {
            background-color: #E8F0EB;
            border-right: 1px solid var(--line);
        }

        .zine-headline {
            font-family: 'Fraunces', Georgia, serif;
            font-size: clamp(1.85rem, 3.2vw, 2.55rem);
            font-weight: 700;
            line-height: 1.12;
            color: var(--ink);
            margin: 0 0 0.45rem 0;
            letter-spacing: -0.02em;
        }

        .zine-headline em {
            font-style: italic;
            color: var(--zine-deep);
            font-weight: 500;
        }

        .zine-deck {
            color: var(--muted);
            font-size: 0.92rem;
            line-height: 1.55;
            margin: 0;
        }

        .pin-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--zine-deep);
            font-weight: 600;
            margin-bottom: 0.35rem;
        }

        .pin-stat-sub {
            font-size: 0.84rem;
            color: var(--muted);
            margin-top: 0.25rem;
            line-height: 1.5;
        }

        .dispatch-banner {
            background: var(--zine-tint);
            border: 1px solid #B5D2C1;
            border-radius: 18px;
            padding: 0.75rem 1.15rem;
            margin-bottom: 0.75rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            align-items: center;
            justify-content: space-between;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            color: var(--zine-deep);
        }

        .live-dot-pill {
            background: var(--zine-deep);
            color: #FFFFFF;
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            font-weight: 600;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #D7E3DC !important;
            border-radius: 24px !important;
            padding: 1.15rem 1.3rem !important;
            box-shadow: 0 12px 28px -18px rgba(22, 34, 28, 0.12) !important;
        }

        div[data-testid="stForm"] {
            background: linear-gradient(160deg, #E2EFE7 0%, #F8FBF9 100%) !important;
            border: 1.5px solid #B5D2C1 !important;
            border-radius: 24px !important;
            padding: 1.25rem 1.4rem !important;
            box-shadow: 0 12px 28px -18px rgba(38, 92, 68, 0.16) !important;
        }

        div[data-testid="stTextInput"] input {
            background-color: #FFFFFF !important;
            border: 1.5px solid #BBD5C6 !important;
            border-radius: 15px !important;
            color: var(--ink) !important;
            padding: 0.65rem 0.95rem !important;
            font-size: 0.95rem !important;
        }

        div[data-testid="stTextInput"] input:focus {
            border-color: var(--zine-deep) !important;
            box-shadow: 0 0 0 3px rgba(38, 92, 68, 0.15) !important;
        }

        div[data-testid="stFormSubmitButton"] button,
        button[data-testid="baseButton-primary"],
        button[kind="primary"] {
            background-color: #265C44 !important;
            background: #265C44 !important;
            color: #FFFFFF !important;
            border: 1px solid #265C44 !important;
            border-radius: 999px !important;
            padding: 0.58rem 1.4rem !important;
            font-weight: 600 !important;
        }

        div[data-testid="stFormSubmitButton"] button:hover,
        button[data-testid="baseButton-primary"]:hover,
        button[kind="primary"]:hover {
            background-color: #1C4633 !important;
            background: #1C4633 !important;
            border-color: #1C4633 !important;
            color: #FFFFFF !important;
        }

        div[data-testid="stDownloadButton"] button,
        div[data-testid="stButton"] button:not([kind="primary"]) {
            border-radius: 999px !important;
            border: 1px solid #C0D8CA !important;
            background-color: #FFFFFF !important;
            color: var(--ink) !important;
            font-weight: 500 !important;
        }

        div[data-testid="stDownloadButton"] button:hover,
        div[data-testid="stButton"] button:not([kind="primary"]):hover {
            border-color: var(--zine-deep) !important;
            color: var(--zine-deep) !important;
            background-color: var(--zine-tint) !important;
        }

        div[data-testid="stSlider"] [role="slider"] {
            background-color: #265C44 !important;
            border-color: #265C44 !important;
        }
        div[data-testid="stSlider"] [data-testid="stThumbValue"] {
            color: #265C44 !important;
            font-weight: 700 !important;
        }
        div[data-testid="stProgress"] div[role="progressbar"] > div > div,
        div[data-testid="stProgress"] div[role="progressbar"] > div {
            background-color: #265C44 !important;
        }
        div[data-testid="stCheckbox"] input {
            accent-color: #265C44 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    components.html(
        """
        <script>
        (function() {
          const MATCHA = "#265C44";
          const MATCHA_GLOW = "rgba(38, 92, 68, 0.22)";

          function applyMatchaControls() {
            const doc = window.parent ? window.parent.document : document;
            if (!doc) return;

            doc.querySelectorAll('[data-testid="stSlider"]').forEach((sliderRoot) => {
              const thumb = sliderRoot.querySelector('[role="slider"]');
              if (thumb) {
                thumb.style.setProperty("background-color", MATCHA, "important");
                thumb.style.setProperty("border-color", MATCHA, "important");
                thumb.style.setProperty("box-shadow", `0 0 0 4px ${MATCHA_GLOW}`, "important");
              }
              const trackContainer = sliderRoot.querySelector('[data-baseweb="slider"] > div > div');
              if (trackContainer) {
                Array.from(trackContainer.children).forEach((child) => {
                  const styleAttr = child.getAttribute("style") || "";
                  if (styleAttr.includes("width") && !styleAttr.includes("100%")) {
                    child.style.setProperty("background-color", MATCHA, "important");
                  }
                });
              }
            });

            doc.querySelectorAll('[data-testid="stCheckbox"]').forEach((cbRoot) => {
              const input = cbRoot.querySelector('input[type="checkbox"]');
              const isChecked = input ? input.checked : false;
              const box =
                cbRoot.querySelector('[data-baseweb="checkbox"] > div:first-child') ||
                cbRoot.querySelector('label > span:first-child');
              if (box) {
                box.style.setProperty("border-color", MATCHA, "important");
                box.style.setProperty("background-color", isChecked ? MATCHA : "#FFFFFF", "important");
              }
            });
          }

          applyMatchaControls();
          const observer = new MutationObserver(applyMatchaControls);
          const target = (window.parent && window.parent.document && window.parent.document.body) || document.body;
          if (target) {
            observer.observe(target, { childList: true, subtree: true, attributes: true });
          }
          window.parent && window.parent.addEventListener("pointermove", applyMatchaControls, { passive: true });
          window.parent && window.parent.addEventListener("pointerup", applyMatchaControls, { passive: true });
        })();
        </script>
        """,
        height=0,
    )


def _render_live_radar_component(
    city_label: str,
    horizon_hr: int,
    slot_temp: str,
    press_val: float,
    wind_gust: float,
    slot_rain: int,
    has_storm: bool,
) -> None:
    """Render an interactive animated Doppler radar canvas."""
    safe_city = re.sub(r"[^a-zA-Z0-9\s-]", "", city_label).strip() or "Lahore"
    safe_temp = re.sub(r"[^0-9.\-°C]", "", slot_temp).strip() or "22.0°C"
    storm_flag = "true" if has_storm else "false"
    cell_count = max(1, 2 + int(slot_rain) // 28)

    radar_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        body {{
          margin: 0;
          padding: 0;
          background: transparent;
          font-family: 'JetBrains Mono', monospace;
        }}
        canvas {{
          width: 100%;
          height: 220px;
          display: block;
          border-radius: 18px;
          background: #0F241C;
          border: 1px solid #2A4E3E;
        }}
      </style>
    </head>
    <body>
      <canvas id="rc"></canvas>
      <script>
        const canvas = document.getElementById("rc");
        const ctx = canvas.getContext("2d");
        let angle = 0;

        function resize() {{
          const dpr = window.devicePixelRatio || 1;
          canvas.width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
          canvas.height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }}

        function draw() {{
          const w = canvas.clientWidth || 560;
          const h = canvas.clientHeight || 220;
          const cx = w * 0.34;
          const cy = h * 0.5;
          const maxR = Math.min(w * 0.27, h * 0.42);
          const rainProb = {int(slot_rain)};
          const stormActive = {storm_flag} || rainProb >= 55;
          const cells = {cell_count};

          ctx.clearRect(0, 0, w, h);
          ctx.fillStyle = "#0F241C";
          ctx.fillRect(0, 0, w, h);

          ctx.strokeStyle = "rgba(143, 198, 168, 0.22)";
          ctx.lineWidth = 1;
          [0.35, 0.7, 1].forEach((s) => {{
            ctx.beginPath();
            ctx.arc(cx, cy, maxR * s, 0, Math.PI * 2);
            ctx.stroke();
          }});

          ctx.beginPath();
          ctx.moveTo(cx - maxR, cy);
          ctx.lineTo(cx + maxR, cy);
          ctx.moveTo(cx, cy - maxR);
          ctx.lineTo(cx, cy + maxR);
          ctx.stroke();

          for (let i = 0; i < cells; i++) {{
            const a = ({horizon_hr} * 0.22 + i * 1.9) % (Math.PI * 2);
            const dist = maxR * (0.25 + ((i * 0.27) % 0.6));
            const bx = cx + Math.cos(a) * dist;
            const by = cy + Math.sin(a) * dist;
            const br = (stormActive ? 18 : 11) + (i % 2) * 4;
            const grad = ctx.createRadialGradient(bx, by, 2, bx, by, br);
            if (stormActive) {{
              grad.addColorStop(0, "rgba(235, 168, 52, 0.85)");
              grad.addColorStop(1, "rgba(235, 168, 52, 0)");
            }} else {{
              grad.addColorStop(0, "rgba(92, 196, 146, 0.72)");
              grad.addColorStop(1, "rgba(92, 196, 146, 0)");
            }}
            ctx.fillStyle = grad;
            ctx.beginPath();
            ctx.arc(bx, by, br, 0, Math.PI * 2);
            ctx.fill();
          }}

          angle = (angle + 0.03) % (Math.PI * 2);
          ctx.strokeStyle = "rgba(148, 224, 185, 0.85)";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(cx + Math.cos(angle) * maxR, cy + Math.sin(angle) * maxR);
          ctx.stroke();

          if (w > 360) {{
            const lx = Math.min(w - 195, cx + maxR + 24);
            ctx.fillStyle = "#D8ECE0";
            ctx.font = "600 12px 'JetBrains Mono', monospace";
            ctx.fillText("STATION: {safe_city.upper()}", lx, 52);
            ctx.font = "400 11px 'JetBrains Mono', monospace";
            ctx.fillStyle = "#9AC2AC";
            ctx.fillText("TEMP: {safe_temp}", lx, 78);
            ctx.fillText("BARO: {press_val:.0f} hPa", lx, 100);
            ctx.fillText("WIND: {wind_gust:.0f} km/h", lx, 122);
            ctx.fillText("RAIN PROB: {int(slot_rain)}%", lx, 144);
          }}

          requestAnimationFrame(draw);
        }}

        window.addEventListener("resize", resize);
        resize();
        requestAnimationFrame(draw);
      </script>
    </body>
    </html>
    """
    components.html(radar_html, height=228)


def render_weather_zine_ui():
    st.set_page_config(
        page_title="SkyNotes · Storm & Sky Workbench",
        page_icon="☁️",
        layout="wide",
    )
    inject_cloud_zine_css()

    if "query_input" not in st.session_state:
        st.session_state.query_input = "Lahore"
    if "last_report" not in st.session_state:
        st.session_state.last_report = None
    if "last_query" not in st.session_state:
        st.session_state.last_query = ""
    if "last_pdf_path" not in st.session_state:
        st.session_state.last_pdf_path = None
    if "last_run_time" not in st.session_state:
        st.session_state.last_run_time = None
    if "horizon_hour" not in st.session_state:
        st.session_state.horizon_hour = 0
    if "squall_boost" not in st.session_state:
        st.session_state.squall_boost = 0
    if "agent_chat_history" not in st.session_state:
        st.session_state.agent_chat_history = [
            {
                "role": "assistant",
                "content": "Hi! I'm your **SkyNotes Weather Agent**. Ask me anything about live weather, rain/snow chances, road trips, or storm risks in any city or valley!",
            }
        ]

    with st.sidebar:
        st.markdown("### 🗂️ Zine PDF Archive")
        st.caption("Downloaded & saved weather issues")

        pdf_files = sorted(
            REPORTS_DIR.glob("*.pdf"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not pdf_files:
            st.info("No PDF bulletins yet. Run a city check to press your first issue.")
        else:
            for idx, pdf_file in enumerate(pdf_files[:10]):
                created = datetime.fromtimestamp(pdf_file.stat().st_mtime).strftime(
                    "%b %d · %I:%M %p"
                )
                size_kb = max(1, pdf_file.stat().st_size // 1024)
                st.markdown(f"**{pdf_file.stem.replace('_', ' ')}**")
                st.caption(f"{created} · {size_kb} KB")

                col_dl, col_del = st.columns([1.45, 1.0])
                with col_dl:
                    with open(pdf_file, "rb") as f:
                        st.download_button(
                            label="Download",
                            data=f.read(),
                            file_name=pdf_file.name,
                            mime="application/pdf",
                            key=f"archive_dl_{idx}_{pdf_file.name}",
                            use_container_width=True,
                        )
                with col_del:
                    if st.button(
                        "Delete",
                        key=f"archive_del_{idx}_{pdf_file.name}",
                        use_container_width=True,
                    ):
                        try:
                            if pdf_file.exists():
                                pdf_file.unlink()
                            if st.session_state.last_pdf_path == str(pdf_file):
                                st.session_state.last_pdf_path = None
                            st.rerun()
                        except Exception as del_err:
                            st.error(f"Delete failed: {del_err}")
                st.divider()

    # 1. Top Masthead Card
    with st.container(border=True):
        st.markdown(
            """
            <div class="pin-kicker">LIVE ATMOSPHERIC RADAR &amp; 24H SIMULATION DESK</div>
            <h1 class="zine-headline">SkyNotes <em>Storm &amp; Sky</em> Workbench</h1>
            <p class="zine-deck">
                Drag the 24-hour time scrubber or test a simulated storm cell directly on the live radar sweep before dispatching your PDF bulletin.
            </p>
            """,
            unsafe_allow_html=True,
        )

    # 1b. Quick Field Picks Section
    with st.container(border=True):
        st.markdown(
            "<div class='pin-kicker' style='margin-bottom:0.55rem;'>QUICK FIELD PICKS</div>",
            unsafe_allow_html=True,
        )
        quick_cities = ["Lahore", "Islamabad", "Karachi", "Multan", "Rawalpindi"]
        chip_cols = st.columns(len(quick_cities), gap="small")
        for idx, city in enumerate(quick_cities):
            with chip_cols[idx]:
                is_selected = st.session_state.query_input.strip().lower() == city.lower()
                if st.button(
                    city,
                    key=f"chip_{city}",
                    type="primary" if is_selected else "secondary",
                    use_container_width=True,
                ):
                    st.session_state.query_input = city
                    st.session_state.squall_boost = 0
                    st.rerun()

    api_key = get_google_api_key()
    if not api_key:
        st.warning(
            "`GOOGLE_API_KEY` is missing. Add it in Streamlit Cloud **Manage app → Settings → Secrets** (`GOOGLE_API_KEY = \"...\"`)."
        )

    # 2. City or Storm Scenario Query Bar
    with st.form("weather_zine_form", clear_on_submit=False):
        st.markdown(
            "<div class='pin-kicker'>CITY OR STORM SCENARIO QUERY</div>",
            unsafe_allow_html=True,
        )
        q_col, btn_col = st.columns([3.4, 1.15], gap="medium")
        with q_col:
            user_query = st.text_input(
                "City or storm prediction query",
                key="query_input",
                label_visibility="collapsed",
                placeholder="Enter city or valley (e.g., Lahore, Naran, Neelum Valley, Hunza)...",
            )
        with btn_col:
            submitted = st.form_submit_button(
                "Dispatch Forecast & PDF", type="primary", use_container_width=True
            )

    if submitted:
        cleaned = user_query.strip()
        if not cleaned:
            st.warning("Write a city name or weather question first.")
        elif not api_key:
            st.error("Cannot run without `GOOGLE_API_KEY` configured in Secrets or `.env`.")
        else:
            try:
                with st.status(
                    "Reading live Google Weather & sky telemetry...", expanded=True
                ) as status:
                    st.write("Fetching live conditions, 7-day forecast & pressing PDF...")
                    report_text, latest_pdf = generate_fast_forecast_and_pdf(cleaned)
                    status.update(
                        label="Bulletin ready", state="complete", expanded=False
                    )

                st.session_state.last_report = report_text
                st.session_state.last_query = cleaned
                st.session_state.last_pdf_path = (
                    str(latest_pdf) if latest_pdf else None
                )
                st.session_state.last_run_time = datetime.now().strftime("%I:%M %p")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not complete forecast: {exc}")

    # Resolve live telemetry metrics for the active query
    target_source = (
        re.sub(r"[<>]", "", st.session_state.last_query)
        if st.session_state.last_query
        else (st.session_state.query_input or "Lahore")
    )
    pin_data = _fetch_pin_telemetry(target_source)

    temp_val = float(pin_data["temp"]) if pin_data.get("temp") is not None else 21.0
    gust_val = float(pin_data.get("gusts") or 12)
    press_val = float(pin_data.get("pressure") or 1015)
    peak_rain = int(pin_data.get("peak_rain") or 15)
    has_storm = bool(pin_data.get("has_storm")) or st.session_state.squall_boost > 0
    city_label = re.sub(
        r"[<>]",
        "",
        str(pin_data.get("name") or _extract_city_name(target_source) or "Lahore"),
    )

    hourly_temps = pin_data.get("hourly_temps") or []
    hourly_probs = pin_data.get("hourly_probs") or []
    horizon_hr = st.session_state.horizon_hour

    slot_temp = (
        f"{float(hourly_temps[horizon_hr]):.1f}°C"
        if horizon_hr < len(hourly_temps) and hourly_temps[horizon_hr] is not None
        else f"{temp_val:.1f}°C"
    )
    base_slot_rain = (
        int(hourly_probs[horizon_hr])
        if horizon_hr < len(hourly_probs) and hourly_probs[horizon_hr] is not None
        else peak_rain
    )
    slot_rain = min(98, base_slot_rain + st.session_state.squall_boost)

    # 3. FRONT & CENTER: Weather & Storm Bulletin + Download/Delete PDF Controls
    with st.container(border=True):
        updated_stamp = st.session_state.last_run_time or "Updated live"
        st.markdown(
            f"""
            <div class="dispatch-banner">
                <span class="live-dot-pill">● DISPATCH READY</span>
                <span>{updated_stamp}</span>
            </div>
            <div style="font-family:'Fraunces',Georgia,serif; font-size:1.45rem; font-weight:700; color:#16221C; margin-bottom:0.45rem;">
                {city_label} — 24-Hour Weather &amp; Storm Bulletin
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.last_report:
            st.markdown(st.session_state.last_report)
        else:
            st.markdown(
                f"Current scan for **{city_label}** at **+{horizon_hr:02d}h** shows **{slot_temp}**, surface pressure **{press_val:.0f} hPa**, winds near **{gust_val:.0f} km/h**, and **{slot_rain}%** storm/rain probability. Click **Dispatch Forecast & PDF** above to generate a full AI meteorological briefing and downloadable PDF."
            )

        pdf_path = (
            Path(st.session_state.last_pdf_path)
            if st.session_state.last_pdf_path
            else find_latest_pdf()
        )
        if pdf_path and pdf_path.exists():
            dl_col, del_col = st.columns([2.2, 1.0], gap="small")
            with dl_col:
                with open(pdf_path, "rb") as pdf_file:
                    st.download_button(
                        label=f"📄 Download PDF · {pdf_path.name}",
                        data=pdf_file.read(),
                        file_name=pdf_path.name,
                        mime="application/pdf",
                        type="primary",
                        key=f"front_dl_{pdf_path.name}",
                        use_container_width=True,
                    )
            with del_col:
                if st.button(
                    "🗑️ Delete PDF",
                    key=f"front_del_{pdf_path.name}",
                    use_container_width=True,
                ):
                    try:
                        pdf_path.unlink()
                        st.session_state.last_pdf_path = None
                        st.rerun()
                    except Exception as err:
                        st.error(f"Could not delete PDF: {err}")

    # 4. Upcoming 7-Day Full Week Forecast Section
    weekly_days = pin_data.get("weekly_days") or []
    with st.container(border=True):
        st.markdown(
            f"""
            <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:0.5rem; margin-bottom:0.65rem;">
                <div>
                    <div class="pin-kicker" style="margin-bottom:0.15rem;">UPCOMING 7-DAY FORECAST · {city_label.upper()}</div>
                    <div style="font-family:'Fraunces',Georgia,serif; font-size:1.3rem; font-weight:700; color:#16221C;">
                        Full Week Weather &amp; Precipitation Outlook
                    </div>
                </div>
                <span style="background:#E4EFE8; color:#265C44; font-family:'JetBrains Mono',monospace; font-size:0.72rem; font-weight:600; padding:0.25rem 0.7rem; border-radius:999px;">
                    7-DAY SYNOPTIC OUTLOOK
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if weekly_days:
            day_cols = st.columns(len(weekly_days), gap="small")
            for idx, day_info in enumerate(weekly_days):
                with day_cols[idx]:
                    card_bg = "#E4EFE8" if idx == 0 else "#F7FAF8"
                    card_border = "#265C44" if idx == 0 else "#D7E3DC"
                    st.markdown(
                        f"""
                        <div style="background:{card_bg}; border:1px solid {card_border}; border-radius:18px; padding:0.75rem 0.6rem; text-align:center;">
                            <div style="font-family:'JetBrains Mono',monospace; font-size:0.74rem; font-weight:700; color:#16221C;">{day_info['day']}</div>
                            <div style="font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:#586960; margin-bottom:0.35rem;">{day_info['date']}</div>
                            <div style="font-size:1.45rem; line-height:1.2; margin:0.2rem 0;">{day_info['icon']}</div>
                            <div style="font-size:0.72rem; color:#265C44; font-weight:600; min-height:2.1em; display:flex; align-items:center; justify-content:center;">{day_info['condition']}</div>
                            <div style="font-family:'Fraunces',Georgia,serif; font-size:1.05rem; font-weight:700; color:#16221C; margin-top:0.25rem;">
                                {day_info['max']:.0f}° <span style="font-size:0.82rem; font-weight:500; color:#586960;">/ {day_info['min']:.0f}°</span>
                            </div>
                            <div style="font-family:'JetBrains Mono',monospace; font-size:0.66rem; color:#586960; margin-top:0.3rem;">
                                💧 {day_info['rain']}% · 💨 {day_info['wind']:.0f}k
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            st.caption("Loading 7-day forecast cards...")

    # 5. Ask the Weather Agent Section (with Download & Delete PDF options)
    with st.container(border=True):
        st.markdown(
            f"""
            <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:0.5rem; margin-bottom:0.5rem;">
                <div>
                    <div class="pin-kicker" style="margin-bottom:0.15rem;">INTERACTIVE METEOROLOGY ASSISTANT · {city_label.upper()}</div>
                    <div style="font-family:'Fraunces',Georgia,serif; font-size:1.35rem; font-weight:700; color:#16221C;">
                        💬 Ask the Weather Agent
                    </div>
                </div>
                <span style="background:#E4EFE8; color:#265C44; font-family:'JetBrains Mono',monospace; font-size:0.72rem; font-weight:600; padding:0.25rem 0.7rem; border-radius:999px;">
                    LIVE GROUNDED Q&amp;A
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        sample_qs = [
            f"Will it rain in {city_label} today?",
            "Is it safe to travel to Naran this week?",
            f"What should I wear in {city_label} tonight?",
        ]
        sq_cols = st.columns(len(sample_qs) + 1, gap="small")
        selected_sample = None
        for idx, sq in enumerate(sample_qs):
            with sq_cols[idx]:
                if st.button(sq, key=f"sample_q_{idx}", use_container_width=True):
                    selected_sample = sq
        with sq_cols[-1]:
            if st.button("🧹 Clear Chat", key="clear_agent_chat", use_container_width=True):
                st.session_state.agent_chat_history = [
                    {
                        "role": "assistant",
                        "content": "Chat cleared! Ask me any weather, storm, or travel question.",
                    }
                ]
                st.session_state.agent_pdf_path = None
                st.rerun()

        for msg in st.session_state.agent_chat_history:
            with st.chat_message(msg["role"], avatar="🌿" if msg["role"] == "assistant" else "🧭"):
                st.markdown(msg["content"])

        with st.form("ask_agent_form", clear_on_submit=True):
            ask_col, send_col = st.columns([4.0, 1.0], gap="small")
            with ask_col:
                agent_prompt = st.text_input(
                    "Ask any weather question",
                    label_visibility="collapsed",
                    placeholder="Ask anything... e.g., Is there any snowfall chance today in New York?",
                )
            with send_col:
                ask_submitted = st.form_submit_button(
                    "Ask Agent", type="primary", use_container_width=True
                )

        final_question = selected_sample or (agent_prompt.strip() if ask_submitted else "")
        if final_question:
            if not api_key:
                st.error("Cannot run without `GOOGLE_API_KEY` configured in Secrets or `.env`.")
            else:
                st.session_state.agent_chat_history.append(
                    {"role": "user", "content": final_question}
                )
                with st.spinner("Checking live atmospheric telemetry & drafting answer..."):
                    reply = answer_weather_agent_question(
                        final_question,
                        city_label,
                        st.session_state.agent_chat_history,
                    )
                    q_city = _extract_city_name(final_question) or city_label
                    save_weather_bulletin_pdf.invoke(
                        {
                            "city_or_topic": f"Agent_{q_city}",
                            "headline": f"Weather Q&A: {final_question[:65]}",
                            "bulletin_body": f"Question: {final_question}\n\n{reply}",
                        }
                    )
                    latest_agent_pdf = find_latest_pdf()
                    st.session_state.agent_pdf_path = (
                        str(latest_agent_pdf) if latest_agent_pdf else None
                    )
                st.session_state.agent_chat_history.append(
                    {"role": "assistant", "content": reply}
                )
                st.rerun()

        # Download & Delete PDF controls inside the Ask the Agent query section
        agent_pdf_str = st.session_state.get("agent_pdf_path")
        agent_pdf = Path(agent_pdf_str) if agent_pdf_str else None
        if agent_pdf and agent_pdf.exists():
            a_dl_col, a_del_col = st.columns([2.2, 1.0], gap="small")
            with a_dl_col:
                with open(agent_pdf, "rb") as apdf_file:
                    st.download_button(
                        label=f"📄 Download Agent PDF · {agent_pdf.name}",
                        data=apdf_file.read(),
                        file_name=agent_pdf.name,
                        mime="application/pdf",
                        type="primary",
                        key=f"agent_dl_{agent_pdf.name}",
                        use_container_width=True,
                    )
            with a_del_col:
                if st.button(
                    "🗑️ Delete PDF",
                    key=f"agent_del_{agent_pdf.name}",
                    use_container_width=True,
                ):
                    try:
                        agent_pdf.unlink()
                        st.session_state.agent_pdf_path = None
                        st.rerun()
                    except Exception as err:
                        st.error(f"Could not delete PDF: {err}")

    # 6. LAST SECTION: Doppler Cell Radar + 24-Hour Timeline Scrubber + Field Carry Checklist
    radar_col, ctrl_col = st.columns([1.45, 1.0], gap="medium")

    with ctrl_col:
        with st.container(border=True):
            top_l, top_r = st.columns([2.2, 1.0])
            with top_l:
                st.markdown(
                    "<div class='pin-kicker'>24-HOUR TIMELINE SCRUBBER</div>",
                    unsafe_allow_html=True,
                )
            with top_r:
                hr_badge = (
                    "+00h (Now)"
                    if st.session_state.horizon_hour == 0
                    else f"+{st.session_state.horizon_hour:02d}h"
                )
                st.markdown(
                    f"<div style='text-align:right;'><span style='background:#E4EFE8; color:#265C44; font-family:JetBrains Mono,monospace; font-size:0.72rem; font-weight:600; padding:0.2rem 0.6rem; border-radius:999px;'>{hr_badge}</span></div>",
                    unsafe_allow_html=True,
                )

            horizon_hr = st.slider(
                "Forecast horizon (+hours)",
                min_value=0,
                max_value=24,
                value=st.session_state.horizon_hour,
                step=1,
                label_visibility="collapsed",
                key="horizon_hour_slider",
            )
            st.session_state.horizon_hour = horizon_hr

            st.markdown(
                "<div style='display:flex; justify-content:space-between; font-family:JetBrains Mono,monospace; font-size:0.7rem; color:#586960; margin-top:-0.35rem; margin-bottom:0.55rem;'><span>Now</span><span>+6h</span><span>+12h</span><span>+18h</span><span>+24h</span></div>",
                unsafe_allow_html=True,
            )

            slot_temp = (
                f"{float(hourly_temps[horizon_hr]):.1f}°C"
                if horizon_hr < len(hourly_temps) and hourly_temps[horizon_hr] is not None
                else f"{temp_val:.1f}°C"
            )
            base_slot_rain = (
                int(hourly_probs[horizon_hr])
                if horizon_hr < len(hourly_probs) and hourly_probs[horizon_hr] is not None
                else peak_rain
            )
            slot_rain = min(98, base_slot_rain + st.session_state.squall_boost)

            st.markdown(
                f"<div style='display:flex; justify-content:space-between; font-family:JetBrains Mono,monospace; font-size:0.72rem; margin-bottom:0.25rem;'><span style='color:#586960;'>STORM INTENSITY AT SELECTED HOUR</span><span style='color:#265C44; font-weight:700;'>{slot_rain}%</span></div>",
                unsafe_allow_html=True,
            )
            st.progress(min(max(slot_rain, 0), 100) / 100.0)
            st.markdown(
                f"<div class='pin-stat-sub'>At +{horizon_hr:02d}h in {city_label}, conditions read {slot_temp} and {press_val:.0f} hPa with {slot_rain}% rain chance.</div>",
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown(
                "<div class='pin-kicker'>FIELD CARRY CHECKLIST</div>",
                unsafe_allow_html=True,
            )
            st.checkbox(
                "Light wind/rain outer layer",
                value=True,
                key=f"carry_1_{city_label}",
            )
            st.checkbox(
                "Compact umbrella for sudden showers",
                value=slot_rain >= 35,
                key=f"carry_2_{city_label}",
            )
            st.checkbox(
                "Power bank & offline PDF bulletin",
                value=False,
                key=f"carry_3_{city_label}",
            )

    with radar_col:
        with st.container(border=True):
            radar_headline = (
                "Elevated squall & rain band activity detected"
                if slot_rain >= 55
                else "Calm boundary layer · Sparse echo activity"
            )
            st.markdown(
                f"""
                <div class="pin-kicker">DOPPLER CELL &amp; WIND VECTOR RADAR · {city_label.upper()}</div>
                <div style="font-family:'Fraunces',Georgia,serif; font-size:1.3rem; font-weight:700; color:#16221C; margin-bottom:0.45rem;">
                    {radar_headline}
                </div>
                """,
                unsafe_allow_html=True,
            )
            squall_btn_label = (
                "⚡ Clear Test Squall Cell"
                if st.session_state.squall_boost > 0
                else "⚡ Inject Test Squall Cell"
            )
            if st.button(squall_btn_label, key="toggle_squall_btn"):
                st.session_state.squall_boost = (
                    0 if st.session_state.squall_boost > 0 else 48
                )
                st.rerun()

            _render_live_radar_component(
                city_label=city_label,
                horizon_hr=horizon_hr,
                slot_temp=slot_temp,
                press_val=press_val,
                wind_gust=gust_val,
                slot_rain=slot_rain,
                has_storm=has_storm,
            )

            cell_count = max(1, 2 + slot_rain // 28)
            cell_desc = (
                "strong convective cells"
                if slot_rain >= 55
                else "light/moderate cells"
            )
            st.markdown(
                f"<div style='display:flex; justify-content:space-between; font-family:JetBrains Mono,monospace; font-size:0.72rem; color:#586960;'><span>Hour +{horizon_hr:02d}h · {slot_temp} · {press_val:.0f} hPa · Rain {slot_rain}%</span><span>Active echoes: {cell_count} {cell_desc}</span></div>",
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    render_weather_zine_ui()
