"""Shared CLI for hardware examples. Run scripts from an installed checkout."""

import argparse
import logging
import math
from pathlib import Path

from robomaster_async import ConnectionConfig


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or not 0 < seconds <= 3600:
        raise argparse.ArgumentTypeError("seconds must be finite, > 0 and <= 3600")
    return seconds


def parser(description):
    result = argparse.ArgumentParser(description=description)
    result.add_argument(
        "--conn", choices=("sta", "ap"), default="sta", help="sta: router; ap: RoboMaster hotspot"
    )
    result.add_argument("--ip", help="Robot IPv4; AP default 192.168.2.1; STA default discovery")
    result.add_argument("--local-ip", help="PC IPv4 on the robot's network")
    result.add_argument(
        "--local-port",
        type=int,
        default=0,
        help="PC UDP port; default: random free port in 10100..10500",
    )
    result.add_argument(
        "--timeout", type=positive_seconds, default=3, help="Command ACK timeout, seconds"
    )
    result.add_argument(
        "--no-prepare",
        action="store_true",
        help="Diagnostic exception: skip mode change and recenter",
    )
    result.add_argument("--debug", action="store_true", help="Log packet headers and payload hex")
    result.add_argument("--log-file", help="Also write logs here")
    return result


def config(args):
    handlers = [logging.StreamHandler()]
    if args.log_file:
        path = Path(args.log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )
    if args.no_prepare:
        logging.warning("Diagnostic mode: automatic CHASSIS_LEAD and recenter DISABLED")
    return ConnectionConfig(
        conn_type=args.conn,
        robot_ip=args.ip,
        local_ip=args.local_ip,
        local_port=args.local_port,
        command_timeout=args.timeout,
        prepare_on_connect=not args.no_prepare,
    )


def run(main, args):
    import asyncio

    try:
        asyncio.run(main(args))
    except KeyboardInterrupt:
        print("Interrupted; cleanup attempted.")
    except Exception:
        logging.exception("Hardware check failed")
        raise SystemExit(1) from None
