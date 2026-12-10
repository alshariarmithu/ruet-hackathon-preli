"""Replay a Night Watch JSON fixture (including out-of-order waves) against a server.

Usage:
    # Run in-process (no server needed):
    python scripts/replay_night.py tests/fixtures/night_0_initial_ruleset.json

    # Run against a live HTTP server:
    python scripts/replay_night.py tests/fixtures/night_0_initial_ruleset.json --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from night_watch.app import create_app


def compare_delivery(
    idx: int,
    expected_status: int,
    expected_body: dict[str, Any],
    actual_status: int,
    actual_body: dict[str, Any],
) -> list[str]:
    """Compare graded fields between expected and actual response."""
    errors: list[str] = []
    if actual_status != expected_status:
        errors.append(
            f"[delivery #{idx}] status mismatch: expected {expected_status}, got {actual_status} ({actual_body})"
        )
        return errors

    if expected_status != 200:
        if actual_body.get("error") != expected_body.get("error"):
            errors.append(
                f"[delivery #{idx}] error code mismatch: expected {expected_body}, got {actual_body}"
            )
        return errors

    for key in ("decision", "reason_codes", "matched_rules", "actions", "balance_after"):
        if key in expected_body:
            if actual_body.get(key) != expected_body[key]:
                errors.append(
                    f"[delivery #{idx}] field '{key}' mismatch: expected {expected_body[key]!r}, got {actual_body.get(key)!r}"
                )

    if "facts" in expected_body:
        actual_facts = actual_body.get("facts")
        if actual_facts != expected_body["facts"]:
            errors.append(
                f"[delivery #{idx}] field 'facts' mismatch:\n  expected: {expected_body['facts']!r}\n  got:      {actual_facts!r}"
            )
    if "explanation" in expected_body:
        expl = actual_body.get("explanation")
        if not isinstance(expl, str) or not expl.strip():
            errors.append(
                f"[delivery #{idx}] field 'explanation' must be a non-empty string, got {expl!r}"
            )

    return errors


async def replay_fixture(
    fixture_path: Path,
    base_url: str | None = None,
    ooo_stagger_ms: int = 30,
) -> list[str]:
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    deliveries: list[dict[str, Any]] = data["deliveries"]
    waves: list[dict[str, Any]] = data.get("waves", [])

    if base_url is not None:
        client_cm = httpx.AsyncClient(base_url=base_url, timeout=10.0)
    else:
        app = create_app()
        transport = httpx.ASGITransport(app=app)
        client_cm = httpx.AsyncClient(
            transport=transport, base_url="http://testserver", timeout=10.0
        )

    errors: list[str] = []
    async with client_cm as client:
        # Check /health first
        health_resp = await client.get("/health")
        if health_resp.status_code != 200 or health_resp.json() != {"status": "ok"}:
            errors.append(
                f"GET /health failed: {health_resp.status_code} {health_resp.text}"
            )
            return errors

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

                # Order deliveries within the OOO wave according to waves[block_idx]["order"].
                by_seq = {item["event"]["seq"]: (idx, item) for idx, item in block_items}
                order = waves[block_idx]["order"]
                ordered_items = [by_seq[s] for s in order]

                async def _send_with_delay(
                    delay_s: float, idx: int, item: dict[str, Any]
                ) -> tuple[int, dict[str, Any], httpx.Response]:
                    if delay_s > 0:
                        await asyncio.sleep(delay_s)
                    resp = await client.post("/decide", json=item["event"])
                    return idx, item, resp

                tasks = [
                    asyncio.create_task(
                        _send_with_delay(pos * (ooo_stagger_ms / 1000.0), idx, item)
                    )
                    for pos, (idx, item) in enumerate(ordered_items)
                ]
                results = await asyncio.gather(*tasks)
                for idx, item, resp in results:
                    errors.extend(
                        compare_delivery(
                            idx,
                            item["status"],
                            item["body"],
                            resp.status_code,
                            resp.json(),
                        )
                    )
            else:
                resp = await client.post("/decide", json=d["event"])
                errors.extend(
                    compare_delivery(
                        i,
                        d["status"],
                        d["body"],
                        resp.status_code,
                        resp.json(),
                    )
                )
                i += 1

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a Night Watch fixture JSON.")
    parser.add_argument("fixture", type=Path, help="Path to Night JSON file.")
    parser.add_argument(
        "--url",
        default=None,
        help="Optional live server base URL (e.g. http://127.0.0.1:8000). Runs in-process if omitted.",
    )
    args = parser.parse_args()

    errors = asyncio.run(replay_fixture(args.fixture, base_url=args.url))
    if errors:
        print(f"FAILED ({len(errors)} error(s)):")
        for err in errors:
            print("  -", err)
        sys.exit(1)
    print(f"PASSED: {args.fixture}")


if __name__ == "__main__":
    main()
