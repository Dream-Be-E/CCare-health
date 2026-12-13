"""Optional city-level hospital lookup using the Amap places service."""

from __future__ import annotations

from urllib.parse import urlencode

import requests


def hospital_map_url(city: str, keyword: str = "综合医院") -> str:
    query = urlencode({"city": city, "keyword": keyword, "src": "CCare"})
    return f"https://uri.amap.com/search?{query}"


def search_city_hospitals(city: str, api_key: str) -> list[dict[str, str]] | None:
    """Return local hospital places, or None if the provider is unavailable."""
    try:
        response = requests.get(
            "https://restapi.amap.com/v3/place/text",
            params={
                "key": api_key,
                "city": city,
                "citylimit": "true",
                "types": "090101",  # 综合医院
                "offset": 10,
            },
            timeout=(2, 3),
            allow_redirects=False,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return None

    if not isinstance(payload, dict) or str(payload.get("status")) != "1":
        return None
    places = payload.get("pois")
    if not isinstance(places, list):
        return None

    results = {}
    for place in places:
        if not isinstance(place, dict):
            continue
        name, address = place.get("name"), place.get("address")
        if (
            not isinstance(name, str)
            or "医院" not in name
            or not isinstance(address, str)
            or not address.strip()
            or str(place.get("cityname", "")).removesuffix("市") != city.removesuffix("市")
            or place.get("typecode") != "090101"
        ):
            continue
        name, address = name.strip(), address.strip()
        results[(name, address)] = {
            "name": name,
            "address": address,
            "directory_url": hospital_map_url(city, name),
        }
    return list(results.values())[:3]
