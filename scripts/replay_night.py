"""Replay a Night Watch JSON fixture (including out-of-order waves & delays) against a server.

Usage:
    # Run in-process (no server needed):
    python scripts/replay_night.py 250test.json

    # Run against a live HTTP server:
    python scripts/replay_night.py 250test.json --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from night_watch.app import create_app


def _delivery_label(idx: int, event: Any) -> str:
    if isinstance(event, dict):
        sid = event.get("session_id", "?")
        seq = event.get("seq", "?")
        etype = event.get("type", "?")
        return f"delivery #{idx} ({sid} seq={seq} {etype})"
    return f"delivery #{idx} (non-object {type(event).__name__})"


def compare_delivery(
    idx: int,
    expected_status: int,
    expected_body: dict[str, Any],
    actual_status: int,
    actual_body: dict[str, Any],
    event: Any = None,
) -> list[str]:
    """Compare graded fields between expected and actual response."""
    label = _delivery_label(idx, event) if event is not None else f"delivery #{idx}"
    errors: list[str] = []
    if actual_status != expected_status:
        errors.append(
            f"[{label}] status mismatch: expected {expected_status}, got {actual_status} ({actual_body})"
        )
        return errors

    if expected_status != 200:
        if actual_body.get("error") != expected_body.get("error"):
            errors.append(
                f"[{label}] error code mismatch: expected {expected_body}, got {actual_body}"
            )
        return errors

    for key in ("decision", "reason_codes", "matched_rules", "actions", "balance_after"):
        if key in expected_body:
            if actual_body.get(key) != expected_body[key]:
                errors.append(
                    f"[{label}] field '{key}' mismatch: expected {expected_body[key]!r}, got {actual_body.get(key)!r}"
                )

    if "facts" in expected_body:
        actual_facts = actual_body.get("facts")
        if actual_facts != expected_body["facts"]:
            errors.append(
                f"[{label}] field 'facts' mismatch:\n  expected: {expected_body['facts']!r}\n  got:      {actual_facts!r}"
            )
    if "explanation" in expected_body:
        expl = actual_body.get("explanation")
        if not isinstance(expl, str) or not expl.strip():
            errors.append(
                f"[{label}] field 'explanation' must be a non-empty string, got {expl!r}"
            )

    return errors


async def replay_fixture_detailed(
    fixture_path: Path,
    base_url: str | None = None,
    ooo_stagger_ms: int = 30,
) -> tuple[list[str], dict[str, Any]]:
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    deliveries: list[dict[str, Any]] = data["deliveries"]
    waves: list[dict[str, Any]] = data.get("waves", [])

    app = None
    if base_url is not None:
        client_cm = httpx.AsyncClient(base_url=base_url, timeout=15.0)
    else:
        app = create_app()
        transport = httpx.ASGITransport(app=app)
        client_cm = httpx.AsyncClient(
            transport=transport, base_url="http://testserver", timeout=15.0
        )

    errors: list[str] = []
    passed_deliveries = 0
    failed_deliveries = 0
    max_latency_s = 0.0
    max_latency_label = ""
    slow_requests: list[tuple[float, str]] = []
    t_start = time.perf_counter()

    try:
        async with client_cm as client:
            health_resp = await client.get("/health")
            if health_resp.status_code != 200 or health_resp.json() != {"status": "ok"}:
                errors.append(
                    f"GET /health failed: {health_resp.status_code} {health_resp.text}"
                )
                return errors, {"total": len(deliveries), "passed": 0, "failed": 0}

            i = 0
            while i < len(deliveries):
                d = deliveries[i]
                if d.get("wave") == "ooo" and "block" in d:
                    block_idx = d["block"]
                    block_items: list[tuple[int, dict[str, Any]]] = []
                    while (
                        i < len(deliveries)
                        and deliveries[i].get("wave") == "ooo"
                        and deliveries[i].get("block") == block_idx
                    ):
                        block_items.append((i, deliveries[i]))
                        i += 1

                    by_seq = {
                        item["event"]["seq"]: (idx, item) for idx, item in block_items
                    }
                    order = waves[block_idx]["order"]
                    ordered_items = [by_seq[s] for s in order]
                    # Cap total OOO stagger at <= 80 ms (spec: at most 100 ms total stagger).
                    if len(ordered_items) > 1:
                        step_s = min(
                            ooo_stagger_ms / 1000.0, 0.08 / (len(ordered_items) - 1)
                        )
                    else:
                        step_s = 0.0

                    async def _send_with_delay(
                        delay_s: float, idx: int, item: dict[str, Any]
                    ) -> tuple[int, dict[str, Any], httpx.Response, float]:
                        extra_ms = item.get("delay_before_ms", 0)
                        total_delay = delay_s + (extra_ms / 1000.0 if extra_ms else 0.0)
                        if total_delay > 0:
                            await asyncio.sleep(total_delay)
                        t0 = time.perf_counter()
                        resp = await client.post("/decide", json=item["event"])
                        return idx, item, resp, time.perf_counter() - t0

                    tasks = [
                        asyncio.create_task(
                            _send_with_delay(pos * step_s, idx, item)
                        )
                        for pos, (idx, item) in enumerate(ordered_items)
                    ]
                    results = await asyncio.gather(*tasks)
                    for idx, item, resp, dt in results:
                        lbl = _delivery_label(idx, item["event"])
                        if dt > max_latency_s:
                            max_latency_s = dt
                            max_latency_label = lbl
                        if dt > 7.5:
                            slow_requests.append((dt, lbl))
                        d_errs = compare_delivery(
                            idx,
                            item["status"],
                            item["body"],
                            resp.status_code,
                            resp.json(),
                            event=item["event"],
                        )
                        if d_errs:
                            failed_deliveries += 1
                            errors.extend(d_errs)
                        else:
                            passed_deliveries += 1
                else:
                    delay_ms = d.get("delay_before_ms", 0)
                    if delay_ms:
                        await asyncio.sleep(delay_ms / 1000.0)
                    t0 = time.perf_counter()
                    resp = await client.post("/decide", json=d["event"])
                    dt = time.perf_counter() - t0
                    lbl = _delivery_label(i, d["event"])
                    if dt > max_latency_s:
                        max_latency_s = dt
                        max_latency_label = lbl
                    if dt > 7.5:
                        slow_requests.append((dt, lbl))
                    d_errs = compare_delivery(
                        i,
                        d["status"],
                        d["body"],
                        resp.status_code,
                        resp.json(),
                        event=d["event"],
                    )
                    if d_errs:
                        failed_deliveries += 1
                        errors.extend(d_errs)
                    else:
                        passed_deliveries += 1
                    i += 1
    finally:
        if app is not None:
            app.state.engine.close()

    stats = {
        "total": len(deliveries),
        "passed": passed_deliveries,
        "failed": failed_deliveries,
        "elapsed_s": time.perf_counter() - t_start,
        "max_latency_s": max_latency_s,
        "max_latency_label": max_latency_label,
        "slow_requests": slow_requests,
    }
    return errors, stats


async def replay_fixture(
    fixture_path: Path,
    base_url: str | None = None,
    ooo_stagger_ms: int = 30,
) -> list[str]:
    errors, _ = await replay_fixture_detailed(
        fixture_path, base_url=base_url, ooo_stagger_ms=ooo_stagger_ms
    )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a Night Watch fixture JSON.")
    parser.add_argument("fixture", type=Path, help="Path to Night JSON file.")
    parser.add_argument(
        "--url",
        default=None,
        help="Optional live server base URL (e.g. http://127.0.0.1:8000). Runs in-process if omitted.",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=40,
        help="Max error lines to print on failure.",
    )
    args = parser.parse_args()

    errors, stats = asyncio.run(
        replay_fixture_detailed(args.fixture, base_url=args.url)
    )
    summary = (
        f"{stats['passed']}/{stats['total']} deliveries passed "
        f"in {stats['elapsed_s']:.2f}s | max latency: {stats['max_latency_s']:.2f}s ({stats['max_latency_label']})"
    )
    if stats.get("slow_requests"):
        print(f"WARNING: {len(stats['slow_requests'])} request(s) exceeded 7.5s:")
        for dt, lbl in stats["slow_requests"]:
            print(f"  ! {dt:.2f}s — {lbl}")
    if errors:
        print(f"FAILED ({len(errors)} error(s)) | {summary}")
        for err in errors[: args.max_errors]:
            print("  -", err)
        if len(errors) > args.max_errors:
            print(f"  ... and {len(errors) - args.max_errors} more error(s)")
        sys.exit(1)
    print(f"PASSED: {args.fixture} | {summary}")


if __name__ == "__main__":
    main()
