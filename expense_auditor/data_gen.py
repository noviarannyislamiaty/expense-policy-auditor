"""Seeded synthetic expense data with injected, labelled policy violations.

Everything here is fictional: employees, merchants and the client
("Copperline Consulting Group"). The generator first builds *clean* claims that
respect the policy, then injects known violations and records them in a
ground-truth table so detection precision/recall can be measured.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .policy import Policy, load_policy

START = date(2026, 1, 5)
END = date(2026, 11, 27)

FIRST = ["Avery", "Jordan", "Riley", "Morgan", "Casey", "Quinn", "Rowan", "Sasha", "Taylor", "Emery",
         "Harper", "Kai", "Logan", "Noa", "Parker", "Reese", "Sky", "Tatum", "Wren", "Zion"]
LAST = ["Ashdown", "Brightwater", "Calloway", "Dunmore", "Elsworth", "Fairbank", "Greaves", "Holloway",
        "Ingram", "Jessop", "Kettering", "Lindqvist", "Marlowe", "Northcott", "Oakes", "Pemberton"]
DEPTS = ["Advisory", "Audit", "Strategy", "Technology", "Operations"]

MERCHANTS = {
    "airfare": ["Skyward Air", "Bluecrest Airways", "Aerolis", "Meridian Wings"],
    "hotel": ["Harborview Hotel", "Lumen Suites", "Granite Inn", "Maple Court Hotel", "Stonebridge Lodge"],
    "meals": ["Bluefin Bistro", "Saffron Table", "Olive and Ash", "Corner Grind Cafe", "Juniper Noodle Bar",
              "Halcyon Diner", "Tidewater Grill"],
    "taxi": ["Gridline Cabs", "MetroGlide Rides", "Swiftline Taxi", "Beacon Car Service"],
    "office_supplies": ["Paperhaus Supplies", "DeskPoint Office", "InkWell Stationers"],
    "software": ["CloudLeaf Software", "Bytewise Licensing", "Quillstack Apps"],
    "entertainment": ["Riverside Theatre Club", "Summit Golf Range", "Lantern Bowl Lounge"],
    "alcohol": ["The Tin Lantern", "Oakbarrel Tavern", "Copper Still Bar"],
    "mileage": ["Personal vehicle"],
    "parking": ["CityPark Garage", "Northgate Parking"],
}

# Legitimate "hard negative" lines that look suspicious but follow the policy.
DECOY_COUNTS = {"flat_fee_parking": 20, "same_amount_other_merchant": 10, "monthly_subscription": 8}

INJECTION_COUNTS = {
    "meal_over_per_diem": 40,
    "hotel_over_cap": 30,
    "missing_receipt": 40,
    "alcohol_not_allowed": 25,
    "entertainment_over_cap": 15,
    "entertainment_no_attendees": 10,
    "weekend_unjustified": 30,
    "mileage_overclaim": 20,
    "approval_insufficient": 25,
    "duplicate_claim": 30,
    "split_transaction": 20,
    "round_amount": 30,
    "on_leave": 25,
    "benford_anomaly": 3,
}


@dataclass
class Dataset:
    employees: pd.DataFrame
    leave: pd.DataFrame
    expenses: pd.DataFrame
    ground_truth: pd.DataFrame


def _cents(rng, lo, hi) -> float:
    """Random amount with non-zero cents (avoids accidental round numbers)."""
    v = round(float(rng.uniform(lo, hi)), 2)
    if abs(v * 100 % 100) < 1e-9:
        v = round(v + 0.37, 2)
    return v


def merchant_variant(name: str, rng) -> str:
    """A slightly different spelling of a merchant name, as seen on duplicate claims."""
    options = [name.upper(), name + " #2", name.replace(" ", "  "), name + " Inc", name.lower() + ".",
               name.replace("Hotel", "Htl").replace("Supplies", "Supply")]
    options = [o for o in options if o != name] or [name + " #2"]
    return options[int(rng.integers(len(options)))]


class _Gen:
    def __init__(self, policy: Policy, seed: int, n_employees: int):
        self.p = policy
        self.rng = np.random.default_rng(seed)
        self.n = n_employees
        self.lines: list[dict] = []
        self.uid = 0
        self.truth: list[dict] = []
        self.leave: dict[str, list[tuple[date, date]]] = {}
        self.busy: dict[str, set[date]] = {}
        self.cities = [c for cs in policy.raw["city_tiers"].values() for c in cs]

    # ---------------------------------------------------------- helpers
    def add(self, **kw) -> dict:
        self.uid += 1
        base = dict(uid=self.uid, miles=0.0, nights=0, attendees=0, client_attendees=0,
                    justification="", receipt_attached=1, approval_level="none", description="")
        base.update(kw)
        base["approval_level"] = kw.get("approval_level", self.p.required_approval(base["amount"]))
        self.lines.append(base)
        return base

    def on_leave(self, emp: str, d: date) -> bool:
        return any(s <= d <= e for s, e in self.leave.get(emp, []))

    def rand_weekday(self, emp: str, avoid_leave=True) -> date:
        span = (END - START).days
        while True:
            d = START + timedelta(days=int(self.rng.integers(span)))
            if d.weekday() < 5 and not (avoid_leave and self.on_leave(emp, d)):
                return d

    def pick(self, cat: str) -> str:
        m = MERCHANTS[cat]
        return m[int(self.rng.integers(len(m)))]

    def receipt_for(self, amount: float) -> int:
        if amount > self.p.get("receipt_required_above"):
            return 1
        return int(self.rng.random() < 0.7)

    def label(self, vtype: str, key: str, line_uids: list[int], emp: str) -> None:
        self.truth.append(dict(violation_type=vtype, key=key, uids=line_uids, employee_id=emp))

    # ---------------------------------------------------------- build
    def employees(self) -> pd.DataFrame:
        rows = []
        for i in range(1, self.n + 1):
            emp = f"E{i:03d}"
            rows.append(dict(employee_id=emp,
                             name=f"{FIRST[i % len(FIRST)]} {LAST[(i * 7) % len(LAST)]}",
                             department=DEPTS[i % len(DEPTS)],
                             grade=["Consultant", "Senior Consultant", "Manager", "Director"][i % 4]))
            periods = []
            for _ in range(int(self.rng.integers(1, 3))):
                s = START + timedelta(days=int(self.rng.integers((END - START).days - 15)))
                periods.append((s, s + timedelta(days=int(self.rng.integers(3, 11)))))
            self.leave[emp] = periods
        return pd.DataFrame(rows)

    def trip(self, emp: str, report: str, weekend: bool = False) -> None:
        rng = self.rng
        city = self.cities[int(rng.integers(len(self.cities)))]
        while True:
            start = self.rand_weekday(emp)
            if start.weekday() > 2:
                continue
            dur = int(rng.integers(2, 6 - start.weekday()))  # stays within Mon-Fri
            days = [start + timedelta(days=k) for k in range(dur)]
            if weekend:
                days.append(days[-1] + timedelta(days=(5 - days[-1].weekday())))  # the Saturday
            busy = self.busy.setdefault(emp, set())
            if not any(self.on_leave(emp, d) or d in busy for d in days):
                busy.update(days)
                break
        tier = self.p.tier_for_city(city)
        common = dict(employee_id=emp, report_key=report, city=city)
        if tier == "tier3" and rng.random() < 0.5:
            miles = float(rng.integers(40, 320))
            amt = math.floor(miles * self.p.get("mileage_rate_per_mile") * 100) / 100
            self.add(**common, date=days[0], category="mileage", merchant="Personal vehicle", amount=amt,
                     miles=miles, receipt_attached=0, description=f"Drive to {city}")
        else:
            amt = _cents(rng, 180, 950)
            self.add(**common, date=days[0], category="airfare", merchant=self.pick("airfare"), amount=amt,
                     description=f"Return flight to {city}")
        nights = len(days) - 1
        if nights >= 1:
            rate = self.p.hotel_cap(city) * float(rng.uniform(0.55, 0.95))
            amt = round(rate * nights, 2)
            self.add(**common, date=days[0], category="hotel", merchant=self.pick("hotel"), amount=amt,
                     nights=nights, description=f"{nights} night(s) in {city}",
                     justification="Client workshop on Saturday" if weekend else "")
        for d in days:
            just = "Client workshop on Saturday" if d.weekday() >= 5 else ""
            total = self.p.per_diem(city) * float(rng.uniform(0.4, 0.88))
            k = int(rng.integers(2, 4))
            parts = rng.dirichlet(np.ones(k) * 3) * total
            for part in parts:
                amt = max(round(float(part), 2), 3.15)
                if abs(amt * 100 % 100) < 1e-9:
                    amt += 0.21
                self.add(**common, date=d, category="meals", merchant=self.pick("meals"), amount=round(amt, 2),
                         receipt_attached=self.receipt_for(amt), justification=just, description="Meal")
            for _ in range(int(rng.integers(0, 3))):
                amt = _cents(rng, 12, 60)
                self.add(**common, date=d, category="taxi", merchant=self.pick("taxi"), amount=amt,
                         receipt_attached=self.receipt_for(amt), justification=just, description="Taxi")
        if rng.random() < 0.22:
            d = days[int(rng.integers(len(days)))]
            att = int(rng.integers(2, 7))
            amt = round(att * float(rng.uniform(40, 110)), 2)
            self.add(**common, date=d, category="entertainment", merchant=self.pick("entertainment"), amount=amt,
                     attendees=att, client_attendees=int(rng.integers(1, att)),
                     justification="Client workshop on Saturday" if d.weekday() >= 5 else "",
                     description="Client dinner and event")
            if rng.random() < 0.6:
                amt = _cents(rng, 30, 140)
                self.add(**common, date=d, category="alcohol", merchant=self.pick("alcohol"), amount=amt,
                         attendees=att, client_attendees=1, receipt_attached=1,
                         justification="Client workshop on Saturday" if d.weekday() >= 5 else "",
                         description="Drinks with client")

    def misc(self, emp: str) -> None:
        for _ in range(int(self.rng.integers(2, 6))):
            d = self.rand_weekday(emp)
            if self.rng.random() < 0.15:
                cat, amt = "software", _cents(self.rng, 300, 900)
            else:
                cat, amt = "office_supplies", _cents(self.rng, 15, 240)
            self.add(employee_id=emp, report_key=f"{emp}-{d:%Y-%m}-M", city="Columbus", date=d, category=cat,
                     merchant=self.pick(cat), amount=amt, receipt_attached=self.receipt_for(amt),
                     description="Office purchase" if cat == "office_supplies" else "Software licence")

    # ---------------------------------------------------------- inject
    def inject(self) -> None:
        rng, p = self.rng, self.p
        C = INJECTION_COUNTS
        used: set[int] = set()
        emps = sorted(self.leave)

        def choose(pred, n):
            pool = [ln for ln in self.lines if ln["uid"] not in used and pred(ln)]
            idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
            out = [pool[i] for i in idx]
            used.update(ln["uid"] for ln in out)
            return out

        def fix_approval(ln):
            ln["approval_level"] = p.required_approval(ln["amount"])

        # meal over per diem, keyed by employee-day
        days = {}
        for ln in self.lines:
            if ln["category"] == "meals":
                days.setdefault((ln["employee_id"], ln["date"]), []).append(ln)
        keys = sorted(days, key=lambda k: (k[0], k[1]))
        chosen = rng.choice(len(keys), size=C["meal_over_per_diem"], replace=False)
        for i in chosen:
            emp, d = keys[i]
            group = days[(emp, d)]
            if any(g["uid"] in used for g in group):
                continue
            biggest = max(group, key=lambda g: g["amount"])
            total = sum(g["amount"] for g in group)
            target = p.per_diem(group[0]["city"]) + float(rng.uniform(10, 60))
            biggest["amount"] = round(biggest["amount"] + target - total + 0.13, 2)
            biggest["receipt_attached"] = 1
            used.update(g["uid"] for g in group)
            self.label("meal_over_per_diem", f"{emp}|{d.isoformat()}", [biggest["uid"]], emp)

        for ln in choose(lambda l: l["category"] == "hotel", C["hotel_over_cap"]):
            rate = p.hotel_cap(ln["city"]) * float(rng.uniform(1.1, 1.5))
            ln["amount"] = round(rate * ln["nights"], 2)
            fix_approval(ln)
            self.label("hotel_over_cap", "", [ln["uid"]], ln["employee_id"])

        for ln in choose(lambda l: l["amount"] > p.get("receipt_required_above") and l["category"] != "mileage",
                         C["missing_receipt"]):
            ln["receipt_attached"] = 0
            self.label("missing_receipt", "", [ln["uid"]], ln["employee_id"])

        trip_days = [ln for ln in self.lines if ln["category"] == "meals" and ln["date"].weekday() < 5]
        for _ in range(C["alcohol_not_allowed"]):
            ref = trip_days[int(rng.integers(len(trip_days)))]
            amt = _cents(rng, 20, 70)
            ln = self.add(employee_id=ref["employee_id"], report_key=ref["report_key"], city=ref["city"],
                          date=ref["date"], category="alcohol", merchant=self.pick("alcohol"), amount=amt,
                          attendees=int(rng.integers(1, 4)), client_attendees=0, receipt_attached=1,
                          description="Team drinks")
            used.add(ln["uid"])
            self.label("alcohol_not_allowed", "", [ln["uid"]], ln["employee_id"])

        for ln in choose(lambda l: l["category"] == "entertainment", C["entertainment_over_cap"]):
            ln["amount"] = round(ln["attendees"] * float(rng.uniform(130, 180)), 2)
            fix_approval(ln)
            self.label("entertainment_over_cap", "", [ln["uid"]], ln["employee_id"])

        for _ in range(C["entertainment_no_attendees"]):
            ref = trip_days[int(rng.integers(len(trip_days)))]
            amt = _cents(rng, 60, 200)
            ln = self.add(employee_id=ref["employee_id"], report_key=ref["report_key"], city=ref["city"],
                          date=ref["date"], category="entertainment", merchant=self.pick("entertainment"),
                          amount=amt, attendees=0, client_attendees=0, receipt_attached=1,
                          description="Event tickets")
            used.add(ln["uid"])
            self.label("entertainment_no_attendees", "", [ln["uid"]], ln["employee_id"])

        for _ in range(C["weekend_unjustified"]):
            emp = emps[int(rng.integers(len(emps)))]
            while True:
                d = self.rand_weekday(emp) + timedelta(days=0)
                d = d + timedelta(days=5 - d.weekday() + int(rng.integers(0, 2)))
                if not self.on_leave(emp, d) and START <= d <= END:
                    break
            amt = _cents(rng, 12, 60)
            ln = self.add(employee_id=emp, report_key=f"{emp}-{d:%Y-%m}-M", city="Columbus", date=d,
                          category="taxi", merchant=self.pick("taxi"), amount=amt,
                          receipt_attached=self.receipt_for(amt), description="Taxi")
            used.add(ln["uid"])
            self.label("weekend_unjustified", "", [ln["uid"]], emp)

        for ln in choose(lambda l: l["category"] == "mileage", C["mileage_overclaim"]):
            ln["amount"] = round(ln["miles"] * p.get("mileage_rate_per_mile") * float(rng.uniform(1.15, 1.6)), 2)
            fix_approval(ln)
            self.label("mileage_overclaim", "", [ln["uid"]], ln["employee_id"])

        for ln in choose(lambda l: l["amount"] > p.approval_limits()[0], C["approval_insufficient"]):
            rank = p.approval_rank(p.required_approval(ln["amount"]))
            ln["approval_level"] = p.level_names[rank - 1]
            self.label("approval_insufficient", "", [ln["uid"]], ln["employee_id"])

        dup_src = choose(lambda l: l["category"] in ("taxi", "airfare", "hotel"), C["duplicate_claim"])
        for src in dup_src:
            copy = {k: v for k, v in src.items() if k != "uid"}
            copy["merchant"] = merchant_variant(src["merchant"], rng)
            copy["report_key"] = f"{src['employee_id']}-{src['date']:%Y-%m}-M"
            ln = self.add(**copy)
            used.add(ln["uid"])
            self.label("duplicate_claim", "", [src["uid"], ln["uid"]], src["employee_id"])

        lim = p.approval_limits()
        for g in range(C["split_transaction"]):
            emp = emps[int(rng.integers(len(emps)))]
            d0 = self.rand_weekday(emp)
            if g % 2 == 0:
                limit, k, cat = lim[0], 2, "office_supplies"
                total = float(rng.uniform(1.2, 1.9)) * limit
            else:
                limit, k, cat = lim[1], int(rng.integers(2, 4)), "software"
                total = float(rng.uniform(1.1, 2.4)) * limit
            parts = np.full(k, total / k) * rng.uniform(0.9, 1.1, size=k)
            parts = np.clip(parts, limit * 0.3, limit * 0.97) + np.arange(k) * 1.13  # distinct amounts
            merchant = self.pick(cat)
            uids = []
            for j, part in enumerate(parts):
                d = d0 + timedelta(days=j % 2)
                if d.weekday() >= 5 or self.on_leave(emp, d):
                    d = d0
                amt = round(float(part), 2) + 0.07
                ln = self.add(employee_id=emp, report_key=f"{emp}-{d:%Y-%m}-M", city="Columbus", date=d,
                              category=cat, merchant=merchant, amount=round(amt, 2), receipt_attached=1,
                              description="Equipment purchase")
                used.add(ln["uid"])
                uids.append(ln["uid"])
            self.label("split_transaction", f"S{g:02d}", uids, emp)

        for ln in choose(lambda l: l["category"] in ("taxi", "meals", "office_supplies") and l["amount"] >= 30,
                         C["round_amount"]):
            ln["amount"] = float(math.floor(ln["amount"] / 10) * 10)
            self.label("round_amount", "", [ln["uid"]], ln["employee_id"])

        for _ in range(C["on_leave"]):
            emp = emps[int(rng.integers(len(emps)))]
            s, e = self.leave[emp][0]
            wd = [s + timedelta(days=k) for k in range((e - s).days + 1) if (s + timedelta(days=k)).weekday() < 5]
            if not wd:
                continue
            d = wd[int(rng.integers(len(wd)))]
            amt = _cents(rng, 15, 70)
            ln = self.add(employee_id=emp, report_key=f"{emp}-{d:%Y-%m}-M", city="Columbus", date=d,
                          category="taxi", merchant=self.pick("taxi"), amount=amt,
                          receipt_attached=self.receipt_for(amt), description="Taxi")
            used.add(ln["uid"])
            self.label("on_leave", "", [ln["uid"]], emp)

        # Benford: a few employees pad claims just under the receipt threshold
        fabricators = [emps[i] for i in rng.choice(len(emps), size=C["benford_anomaly"], replace=False)]
        for emp in fabricators:
            for _ in range(18):
                d = self.rand_weekday(emp)
                amt = _cents(rng, 60, 74.9)
                ln = self.add(employee_id=emp, report_key=f"{emp}-{d:%Y-%m}-M", city="Columbus", date=d,
                              category="taxi", merchant=self.pick("taxi"), amount=amt, receipt_attached=0,
                              description="Taxi")
                used.add(ln["uid"])
            self.label("benford_anomaly", emp, [], emp)

    def decoys(self) -> None:
        """Legitimate look-alikes: flat round parking fees, same amount at a different merchant on the
        same day, and identical monthly subscriptions. They are NOT violations and are not labelled."""
        rng = self.rng
        emps = sorted(self.leave)
        for _ in range(DECOY_COUNTS["flat_fee_parking"]):
            emp = emps[int(rng.integers(len(emps)))]
            d = self.rand_weekday(emp)
            self.add(employee_id=emp, report_key=f"{emp}-{d:%Y-%m}-M", city="Columbus", date=d,
                     category="parking", merchant=self.pick("parking"), amount=float(rng.choice([20.0, 30.0, 40.0])),
                     receipt_attached=1, description="Client site parking (flat fee)")
        for _ in range(DECOY_COUNTS["same_amount_other_merchant"]):
            emp = emps[int(rng.integers(len(emps)))]
            d = self.rand_weekday(emp)
            amt = _cents(rng, 12, 40)
            m1, m2 = rng.choice(MERCHANTS["taxi"], size=2, replace=False)
            for m in (m1, m2):
                self.add(employee_id=emp, report_key=f"{emp}-{d:%Y-%m}-M", city="Columbus", date=d,
                         category="taxi", merchant=str(m), amount=amt, receipt_attached=1, description="Taxi")
        for _ in range(DECOY_COUNTS["monthly_subscription"]):
            emp = emps[int(rng.integers(len(emps)))]
            amt = _cents(rng, 20, 60)
            for month in (3, 4, 5):
                d = date(2026, month, 10)
                while d.weekday() >= 5 or self.on_leave(emp, d):
                    d += timedelta(days=1)
                self.add(employee_id=emp, report_key=f"{emp}-{d:%Y-%m}-M", city="Columbus", date=d,
                         category="software", merchant="Quillstack Apps", amount=amt, receipt_attached=1,
                         description="Monthly design tool subscription")

    def finish(self, employees: pd.DataFrame) -> Dataset:
        df = pd.DataFrame(self.lines)
        df = df.sort_values(["employee_id", "date", "uid"]).reset_index(drop=True)
        df["line_id"] = [f"L{i:05d}" for i in range(1, len(df) + 1)]
        rkeys = {k: f"R{i:04d}" for i, k in enumerate(dict.fromkeys(df["report_key"]), start=1)}
        df["report_id"] = df["report_key"].map(rkeys)
        uid2line = dict(zip(df["uid"], df["line_id"]))
        df["date"] = df["date"].map(lambda d: d.isoformat())
        cols = ["line_id", "report_id", "employee_id", "date", "category", "merchant", "city", "amount",
                "receipt_attached", "miles", "nights", "attendees", "client_attendees", "approval_level",
                "justification", "description"]
        expenses = df[cols].copy()
        truth_rows = []
        for t in self.truth:
            lids = [uid2line[u] for u in t["uids"]]
            key = t["key"]
            if t["violation_type"] == "duplicate_claim":
                key = "|".join(sorted(lids))
            elif not key or t["violation_type"] == "split_transaction":
                key = key or lids[0]
            truth_rows.append(dict(violation_type=t["violation_type"], key=key, line_ids=";".join(lids),
                                   employee_id=t["employee_id"]))
        leave = pd.DataFrame([dict(employee_id=e, start_date=s.isoformat(), end_date=en.isoformat())
                              for e, ps in self.leave.items() for s, en in ps])
        return Dataset(employees, leave, expenses, pd.DataFrame(truth_rows))


def generate(policy: Policy | None = None, seed: int = 42, n_employees: int = 80) -> Dataset:
    policy = policy or load_policy()
    g = _Gen(policy, seed, n_employees)
    employees = g.employees()
    for emp in employees["employee_id"]:
        for t in range(int(g.rng.integers(3, 6))):
            g.trip(emp, f"{emp}-T{t}", weekend=bool(g.rng.random() < 0.08))
        g.misc(emp)
    g.inject()
    g.decoys()
    return g.finish(employees)


def write_dataset(ds: Dataset, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds.employees.to_csv(out / "employees.csv", index=False)
    ds.leave.to_csv(out / "leave.csv", index=False)
    ds.expenses.to_csv(out / "expenses.csv", index=False)
    ds.ground_truth.to_csv(out / "ground_truth.csv", index=False)
