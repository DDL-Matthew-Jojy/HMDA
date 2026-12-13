"""Startup preflight for the web app.

Checks only what the four pages actually need: the v2 report artifacts and a
configured model endpoint. It deliberately does not touch the raw parquets -
the app never reads them, and loading 18.7M rows to prove they exist would be
the single largest memory event in the container.
"""
import argparse
import json

from backend import model_api
from backend.reports_v2 import Reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-endpoint', action='store_true',
                        help='Fail if the Model API is not configured.')
    args = parser.parse_args()

    checks = dict(Reports().available())
    endpoint = model_api.status()
    checks['model_endpoint'] = 'ready' if endpoint['configured'] else endpoint['configuration_error']

    print(json.dumps(checks, indent=2))
    required = [v for k, v in checks.items()
                if k != 'model_endpoint' or args.require_endpoint]
    raise SystemExit(0 if all(v == 'ready' for v in required) else 1)


if __name__ == '__main__':
    main()
