"""Health data parsers for various wearable device export formats."""

from .apple_health import AppleHealthParser
from .base import HealthDataParser
from .generic_csv import GenericCsvParser
from .generic_json import GenericJsonParser
from .google_fit import GoogleFitParser
from .huawei_health import HuaweiHealthParser
from .xiaomi_health import XiaomiHealthParser

# All available parsers in priority order (most specific first)
ALL_PARSERS = [
    AppleHealthParser,
    HuaweiHealthParser,
    XiaomiHealthParser,
    GenericJsonParser,
    GenericCsvParser,
]

__all__ = [
    "HealthDataParser",
    "GenericCsvParser",
    "GenericJsonParser",
    "AppleHealthParser",
    "HuaweiHealthParser",
    "XiaomiHealthParser",
    "GoogleFitParser",
    "ALL_PARSERS",
]
