"""Policy loading. Policies are JSON (always supported) or YAML (if PyYAML is installed)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POLICY_PATH = PROJECT_ROOT / "data" / "policy.json"
DEFAULT_POLICY_DOC = PROJECT_ROOT / "data" / "policy.md"

REQUIRED_KEYS = [
    "city_tiers", "meal_per_diem", "hotel_nightly_cap", "receipt_required_above",
    "mileage_rate_per_mile", "approval_levels", "severity",
]


class PolicyError(ValueError):
    pass


@dataclass
class Policy:
    raw: dict[str, Any]
    _city_to_tier: dict[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        missing = [k for k in REQUIRED_KEYS if k not in self.raw]
        if missing:
            raise PolicyError(f"policy is missing keys: {missing}")
        for tier, cities in self.raw["city_tiers"].items():
            for c in cities:
                self._city_to_tier[c.strip().lower()] = tier
        tiers = set(self.raw["city_tiers"])
        for key in ("meal_per_diem", "hotel_nightly_cap"):
            if not tiers.issubset(self.raw[key]):
                raise PolicyError(f"{key} must define every tier {sorted(tiers)}")
        levels = self.raw["approval_levels"]
        prev = -1.0
        for lv in levels[:-1]:
            if lv["max_amount"] is None or lv["max_amount"] <= prev:
                raise PolicyError("approval_levels must have increasing max_amount, last one null")
            prev = lv["max_amount"]
        if levels[-1]["max_amount"] is not None:
            raise PolicyError("last approval level must have max_amount null (unbounded)")

    # --- lookups -------------------------------------------------------
    def tier_for_city(self, city: str) -> str:
        return self._city_to_tier.get(str(city).strip().lower(), self.raw.get("default_tier", "tier3"))

    def per_diem(self, city: str) -> float:
        return float(self.raw["meal_per_diem"][self.tier_for_city(city)])

    def hotel_cap(self, city: str) -> float:
        return float(self.raw["hotel_nightly_cap"][self.tier_for_city(city)])

    @property
    def level_names(self) -> list[str]:
        return [lv["level"] for lv in self.raw["approval_levels"]]

    def required_approval(self, amount: float) -> str:
        for lv in self.raw["approval_levels"]:
            if lv["max_amount"] is None or amount <= lv["max_amount"]:
                return lv["level"]
        return self.raw["approval_levels"][-1]["level"]  # pragma: no cover

    def approval_rank(self, level: str | None) -> int:
        names = self.level_names
        if level is None or str(level).strip() == "" or str(level).lower() == "nan":
            return 0
        lv = str(level).strip().lower()
        return names.index(lv) if lv in names else 0

    def approval_limits(self) -> list[float]:
        return [float(lv["max_amount"]) for lv in self.raw["approval_levels"] if lv["max_amount"] is not None]

    def severity(self, violation: str) -> int:
        return int(self.raw["severity"].get(violation, 10))

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)


def load_policy(path: str | Path | None = None) -> Policy:
    p = Path(path) if path else DEFAULT_POLICY_PATH
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as e:  # pragma: no cover - depends on environment
            raise PolicyError("PyYAML is not installed; use a .json policy or pip install pyyaml") from e
        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    return Policy(raw)
