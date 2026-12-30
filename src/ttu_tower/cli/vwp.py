"""ttu-vwp-download: fetch a radar's VAD wind profiles for the configured period, once.

Resumable: days already present are skipped, so rerun after an interruption or
a failed day. The table (vwp.parquet) is rebuilt from the stored days at the end.
"""
import argparse
import sys

from ttu_tower.vwp import config as vwp_config
from ttu_tower.vwp import download, store


def main(argv=None):
    p = argparse.ArgumentParser(prog="ttu-vwp-download", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=vwp_config.DEFAULT_PATH, help="vwp config (default: %(default)s)")
    p.add_argument("--build-only", action="store_true", help="only rebuild the table from the stored days")
    args = p.parse_args(argv)
    cfg = vwp_config.load(args.config)
    failed = [] if args.build_only else download.run(cfg)
    report = store.build(cfg)
    print(f"{cfg.table_path}: {report['products'].sum()} products from {report['stored'].sum()} of {len(report)} days, "
          f"{report['unreadable'].sum()} unreadable")
    if failed:
        print(f"{len(failed)} days failed (rerun to retry): {', '.join(map(str, failed))}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
