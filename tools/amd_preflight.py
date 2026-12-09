"""Read-only AMD Developer Cloud access/capacity check; never prints the PAT.

python3 tools/amd_preflight.py --output results/amd/preflight.json
Reads AMD_PAT from the process environment or this checkout's .env.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import urllib.error
import urllib.request

BASE = "https://api.devcloud.amd.com/v2/"


def token(root):
    value = os.environ.get("AMD_PAT")
    if value:
        return value
    for line in (root / ".env").read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if line.startswith("AMD_PAT="):
            values = shlex.split(line.split("=", 1)[1], comments=True)
            if len(values) == 1 and values[0]:
                return values[0]
    raise RuntimeError("AMD_PAT is missing or empty")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    credential = token(Path(__file__).resolve().parents[1])

    def get(path):
        request = urllib.request.Request(BASE + path, headers={
            "Authorization": "Bearer " + credential, "Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=25) as response:
            return json.load(response)

    try:
        account = get("account")["account"]
        droplets = get("droplets?per_page=200")
        sizes = get("sizes?per_page=200")
        regions = get("regions?per_page=200")
        if any(x.get("links", {}).get("pages", {}).get("next") for x in (droplets, sizes, regions)):
            raise RuntimeError("Paginated response: capacity check is incomplete")
    except urllib.error.HTTPError as error:
        raise SystemExit(f"AMD API HTTP {error.code}; credentials withheld") from None

    gpu_sizes = [s for s in sizes["sizes"] if s.get("gpu_info") or "gpu" in s["slug"]]
    configurations = []
    for size in gpu_sizes:
        eligible = sorted(r["slug"] for r in regions["regions"]
                          if r.get("available") and size["slug"] in r.get("sizes", [])
                          and r["slug"] in size.get("regions", []))
        configurations.append(dict(slug=size["slug"], available=size.get("available"),
            gpu_info=size.get("gpu_info"), price_hourly=size.get("price_hourly"),
            size_advertised_regions=size.get("regions", []), eligible_regions=eligible))
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(), api=BASE,
        account_status=account.get("status"), droplet_limit=account.get("droplet_limit"),
        existing_instance_count=len(droplets["droplets"]), configurations=configurations,
        eligible_gpu_region_found=any(c["available"] and c["eligible_regions"] for c in configurations),
        instances_created=0,
        scope="Read-only account-specific catalog check. Empty regions may reflect capacity, entitlement or API catalog behavior; no launch was attempted.")
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
