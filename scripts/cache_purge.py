"""eval:cache-purge: delete the local entries of services behind a caching proxy (docs/architecture.md §5.5).

    eval:cache-purge [--dir .cache] (--list | --layer <uid> | --all)

It takes the cache directory and not a config file, so that it works without the key variables, and
it uses no network. Entries of direct services are kept.
"""

from __future__ import annotations

import argparse
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from benchmark.common.cache import CacheStateError, DiskCache
from benchmark.common.logging_setup import get_logger, setup_logging

log = get_logger(__name__)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="eval:cache-purge", description="Delete the cached entries of proxied services."
    )
    parser.add_argument("--dir", default=".cache", help="the cache directory (cache.dir)")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="list the namespaces; change nothing")
    action.add_argument("--layer", help="delete every epoch of this layer uid")
    action.add_argument("--all", action="store_true", help="delete every proxied namespace")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    setup_logging(timestamp=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    if not (Path(args.dir) / "inference.sqlite").is_file():
        log.error("there is no cache in %r", args.dir)
        return 1
    try:
        cache = DiskCache(args.dir, read_only=args.list)
        try:
            if args.list:
                namespaces = cache.proxied_summary()
                for proxy_url, layer, epoch, entries in namespaces:
                    log.info("%s layer %s epoch %s: %d entries", proxy_url, layer, epoch, entries)
                log.info("%d proxied namespace(s)", len(namespaces))
                return 0
            deleted = cache.delete_proxied(layer=args.layer)  # None with --all: every layer
            cache.compact()
            log.info("deleted %d entries", deleted)
            return 0
        finally:
            cache.close()
    except (CacheStateError, sqlite3.DatabaseError) as exc:
        log.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
