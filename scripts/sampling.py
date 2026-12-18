"""Check the published sampling-offset diagnostic or recompute it from a local AVAX tape."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.influence import download
from src.intraday import ROOT, digest, encode
from src.intraday.sampling import EVENT, MODELS, SITE, STEPS, replay
from src.intraday.sampling_check import verify
from src.intraday.study import private
from src.intraday.verify import match, read_json, require


def reference():
    require(digest(SITE) in SITE.parent.with_suffix(".md").read_text(encoding="utf-8"), "sampling digest")
    result = read_json(SITE)
    verify(result)
    return result


def main(argv=None):
    cmd = argparse.ArgumentParser(description=__doc__)
    action = cmd.add_subparsers(dest="action", required=True)
    action.add_parser("verify", help="check the published summaries offline")
    run = action.add_parser("replay", help="recompute from checked local archives")
    run.add_argument("--cache", type=Path, default=ROOT / "data_cache" / "replication")
    run.add_argument("--trades", type=Path, help="folder for the daily ZIP, defaults to --cache")
    run.add_argument("--out", type=Path, help="write aggregates to a new JSON file")
    run.add_argument("--check", action="store_true", help="compare against the published summary")
    run.add_argument("--download", action="store_true", help="allow missing archives to be fetched")
    args = cmd.parse_args(argv)
    if args.action == "verify":
        result = reference()
        print("Verified summary identities and previous refit values offline.")
    else:
        cache, trades = private(args.cache), private(args.trades or args.cache)
        out = private(args.out) if args.out else None
        if out and out.exists():
            raise FileExistsError(out)
        if args.download:
            download(cache, trades)
        result = replay(cache, trades)
        verify(result)
        if args.check or not out:
            match(result, reference(), "sampling replay", replay=True)
            print("Reproduced 48 clock distributions and 28 weekly fits from trades and bars.")
        if out:
            out.parent.mkdir(exist_ok=True, parents=True)
            with out.open("xb") as f:
                f.write(encode(result))
    print("Post hoc AVAX measurement diagnostic. All original forecast scores remain unchanged.")
    for step in STEPS:
        d = result["hours"][EVENT.hour]["steps"][str(step)]
        print(
            f"{step:3}s  UTC {d['ordinary']:.6f}  phase mean {d['mean']:.6f}  larger {d['above_us'] / (step * 1e4):.4f}%"
        )
    print("Mean QLIKE    " + "".join(f"{name:>12}" for name in MODELS))
    for name, fits in result["refits"].items():
        print(f"{name:14}" + "".join(f"{fits[m]['loss']:12.5f}" for m in MODELS))


if __name__ == "__main__":
    main()
