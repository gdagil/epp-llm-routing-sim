#!/usr/bin/env python3
"""Convenience shim for clone-and-run without installation.

Equivalent to ``python -m epp_routing_sim`` / the ``epp-routing-sim`` console
script. See ``epp_routing_sim/cli.py`` for the actual logic.
"""

from epp_routing_sim.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
