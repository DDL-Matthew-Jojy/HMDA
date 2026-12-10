"""Governance CLI: promotion gate, named approval, and the Domino governance bundle.

    python scripts/governance.py status                       # registry + bundles + mechanism
    python scripts/governance.py check --version 4            # read-only, mutates nothing
    python scripts/governance.py approve --version 4 --approver jane_doe --reason "..."
    python scripts/governance.py bundle --version 4           # bundle + evidence attachments
    python scripts/governance.py archive --version 3 --reason "superseded" --superseded-by 4

`check` is safe to run at any time: it reads the run artifacts behind a
registered version and prints every criterion with its observed value and
threshold. `approve` runs the same gate and refuses to write anything unless it
passes.

Two different Domino APIs are involved and they do not share a host:

* the public API (`$DOMINO_API_HOST`, `X-Domino-Api-Key`) for Jobs, Model APIs
  and the registry's Domino-side view;
* the governance API, which is **not** routed through `$DOMINO_API_HOST` - it
  lives on the external cluster URL under `/api/governance/v1` and takes a
  short-lived bearer token from the workspace token service. The cluster URL is
  derived from the token's own `iss` claim, so nothing is hard-coded per
  deployment.

No credentials are stored; both come from what Domino injects into the execution.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.approval import (ALIAS_APPROVED, Evidence, PromotionGate, PromotionRefused,
                               Thresholds, approve, archive, promotion_mechanisms)

# The gate's output is an audit record; a progress bar does not belong in it.
os.environ.setdefault('MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR', 'false')

DEFAULT_MODEL = os.getenv('HMDA_REGISTERED_MODEL', 'hmda-denial-lightgbm')
DEFAULT_POLICY = os.getenv('HMDA_GOVERNANCE_POLICY', 'Model Risk Management (Simple)')
TOKEN_SERVICE = 'http://localhost:8899/access-token'

# Evidence attached to the bundle, in the order a reviewer reads it.
EVIDENCE_FILES = [
    ('docs/GOVERNANCE.md', 'Governance control flow', 'Control flow, SR 11-7 / NIST AI RMF mapping, roles and change management.'),
    ('docs/SECURITY.md', 'Security and data flow', 'What leaves the perimeter, who can access what, and the audit trail.'),
    ('docs/V2_PIPELINE.md', 'Pipeline design', 'Leakage policy, feature contract, tuning and calibration.'),
    ('pipeline/config.py', 'Leakage and feature policy', 'LEAKY_COLUMNS, PROTECTED_COLUMNS and the fail-closed leakage guard.'),
    ('pipeline/fairness.py', 'Fairness methodology', 'Four axes, intersections, error-side measures and the proxy probe.'),
    ('pipeline/approval.py', 'Promotion gate', 'The machine-checkable criteria and the separation-of-duties rule.'),
    ('jobs/preflight_check.py', 'Pre-training gate', 'Schema, leakage, class balance and drift checks that run before training.'),
]


# ---------------------------------------------------------------------------
# transports
# ---------------------------------------------------------------------------
def api(path, method='GET', payload=None):
    """Thin wrapper over the Domino public API (same shape as scripts/domino_ops.py)."""
    import requests
    host = os.environ.get('DOMINO_API_HOST', os.environ['DOMINO_URL']).rstrip('/')
    response = requests.request(method, f'{host}{path}', timeout=120,
                                headers={'X-Domino-Api-Key': os.environ['DOMINO_USER_API_KEY'],
                                         'Content-Type': 'application/json'},
                                json=payload)
    response.raise_for_status()
    return response.json() if response.content else {}


def access_token():
    import requests
    response = requests.get(TOKEN_SERVICE, timeout=10)
    response.raise_for_status()
    return response.text.strip()


def cluster_url(token):
    """Derive the external cluster URL from the JWT `iss` claim.

    `$DOMINO_API_HOST` is the in-cluster proxy and does not route to the
    governance service, and `$DOMINO_URL` is not guaranteed in every execution
    type, so the token tells us where it lives.
    """
    payload = token.split('.')[1]
    payload += '=' * (-len(payload) % 4)
    issuer = json.loads(base64.urlsafe_b64decode(payload))['iss']
    return re.sub(r'/auth/realms/.*', '', issuer)


def governance(path, method='GET', payload=None, token=None):
    """Thin wrapper over /api/governance/v1. Raises with the server's own message."""
    import requests
    token = token or access_token()
    base = f'{cluster_url(token)}/api/governance/v1'
    response = requests.request(method, f'{base}{path}', timeout=120,
                                headers={'Authorization': f'Bearer {token}',
                                         'Content-Type': 'application/json'},
                                json=payload)
    if response.status_code == 404 and 'text/html' in response.headers.get('content-type', ''):
        raise SystemExit(f'Governance API not available on this deployment: {base}{path} returned 404. '
                         'Domino Governance (policies and bundles) is not enabled here; '
                         'the promotion gate still works, but there is nowhere to file the evidence.')
    if not response.ok:
        raise SystemExit(f'Governance API {method} {path} failed: HTTP {response.status_code} '
                         f'{response.text[:400]}')
    return response.json() if response.content else {}


def registry_client():
    """An MlflowClient pointed at the Domino-injected tracking proxy.

    `pipeline.tracking.client()` fails fast with `search_experiments`, which is
    the right liveness probe for a training run but the wrong one here: this CLI
    only ever touches the Model Registry, and on this deployment the experiments
    search route can be unavailable while the registry routes are healthy. The
    loopback-URI validation is reused; only the probe differs.
    """
    import mlflow
    from mlflow import MlflowClient
    from pipeline.tracking import tracking_uri
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    handle = MlflowClient(tracking_uri=uri)
    handle.get_registered_model(DEFAULT_MODEL)   # fail fast if the registry is not reachable
    return handle


def thresholds_from(args):
    base = Thresholds()
    return Thresholds(min_holdout_auc_pr=args.min_auc_pr if args.min_auc_pr is not None else base.min_holdout_auc_pr,
                      min_denial_recall=args.min_denial_recall if args.min_denial_recall is not None else base.min_denial_recall)


def print_result(result):
    machine = [c for c in result.criteria if not c.requires_human]
    human = [c for c in result.criteria if c.requires_human]
    print(f'{result.name} v{result.version}  run {result.run_id}')
    print(f'created by: {result.created_by or "unknown"}\n')
    print('machine-enforced criteria')
    for criterion in machine:
        print(f'  {criterion}')
    print('\nhuman criteria (a person must supply these)')
    for criterion in human:
        print(f'  {criterion}')
    verdict = 'PASS - promotion permitted' if result.passed else 'FAIL - promotion refused'
    print(f'\ndecision: {verdict}')
    if result.failures:
        print(f'failing: {", ".join(c.name for c in result.failures)}')


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def check(args):
    """Evaluate the gate without touching anything. Exit 1 when it would refuse."""
    evidence = Evidence.from_registry(registry_client(), args.name, args.version)
    result = PromotionGate(thresholds_from(args)).evaluate(
        evidence, approver=args.approver, allow_self_approval=args.allow_self_approval,
        reason=args.reason or '')
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, default=str))
    else:
        print_result(result)
    return 0 if result.passed else 1


def approve_command(args):
    client = registry_client()
    try:
        record = approve(client, args.name, args.version, approver=args.approver,
                         reason=args.reason, thresholds=thresholds_from(args),
                         allow_self_approval=args.allow_self_approval, alias=args.alias)
    except PromotionRefused as exc:
        print_result(exc.result)
        raise SystemExit(f'\nRefused: {exc}. Nothing was written to the registry.') from None
    print(json.dumps(record, indent=2, default=str))
    print(f'\n{args.name} v{args.version} now carries alias @{args.alias}, approved by {args.approver}.')
    return 0


def archive_command(args):
    record = archive(registry_client(), args.name, args.version, reason=args.reason,
                     superseded_by=args.superseded_by)
    print(json.dumps(record, indent=2, default=str))
    return 0


def find_policy(token, wanted):
    policies = governance('/policy-overviews', token=token).get('data', [])
    for policy in policies:
        if wanted.lower() in {policy['id'].lower(), policy['name'].lower()}:
            return policy
    names = sorted({p['name'] for p in policies if not p.get('archived')})
    raise SystemExit(f'No governance policy matches {wanted!r}. Available (first 25):\n  ' +
                     '\n  '.join(names[:25]) + '\nPass --policy with one of these, or set HMDA_GOVERNANCE_POLICY.')


def remote_branch():
    """The remote branch a Job would build from, as (commit, short name).

    `origin/HEAD` is not set in this clone, and the working branch has no
    upstream because the credential cannot push, so neither of the obvious
    lookups works. Fall back through the upstream, then the usual default
    branch names.
    """
    import subprocess

    def git(*args):
        result = subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else ''

    candidates = [git('rev-parse', '--abbrev-ref', '--symbolic-full-name', '@{upstream}'),
                  'origin/HEAD', 'origin/main', 'origin/master']
    for candidate in [c for c in candidates if c]:
        commit = git('rev-parse', '--verify', f'{candidate}^{{commit}}')
        if commit:
            return commit, candidate.split('/', 1)[-1]
    return '', ''


def pushed_files(paths):
    """Split evidence files by whether the remote can actually resolve them.

    A `Report` attachment is a (branch, commit, filename) pointer that the
    platform resolves server-side. The Git credential provisioned here is
    read-only, so anything committed locally is invisible to the server and the
    attachment would dangle. See docs/SECURITY.md, "Residual risks".
    """
    import subprocess
    commit, branch = remote_branch()
    if not commit:
        return '', '', [], list(paths)
    resolvable, dangling = [], []
    for path in paths:
        probe = subprocess.run(['git', 'cat-file', '-e', f'{commit}:{path}'], cwd=ROOT,
                               capture_output=True)
        (resolvable if probe.returncode == 0 else dangling).append(path)
    return commit, branch, resolvable, dangling


def bundle(args):
    """Create (or reuse) a governance bundle and attach the evidence for a version."""
    token = access_token()
    policy = find_policy(token, args.policy)
    project = os.environ['DOMINO_PROJECT_ID']
    name = args.bundle_name or f'{args.name} v{args.version}'

    existing = [b for b in governance(f'/bundles?projectId={project}', token=token).get('data', [])
                if b.get('projectId') == project and b.get('name') == name and b.get('state') != 'Archived']
    if existing:
        record = existing[0]
        print(f'Reusing bundle {record["id"]} ({name}).')
    else:
        record = governance('/bundles', method='POST', token=token, payload={
            'projectId': project, 'name': name, 'policyId': policy['id'],
            'description': (f'HMDA denial-risk classifier, registry version {args.version}. '
                            'Retrospective portfolio monitoring only; not underwriting. '
                            'Evidence: model card, fairness report, SHAP report, leakage policy, '
                            'preflight gate result and the promotion-gate approval record.')})
        print(f'Created bundle {record["id"]} under policy {policy["name"]!r}.')
    bundle_id = record['id']

    attached = [{'type': 'ModelVersion', 'identifier': {'name': args.name, 'version': int(args.version)},
                 'name': f'{args.name} v{args.version}',
                 'description': ('Registered model version. Carries the governance.* tags written by '
                                 'the promotion gate and, on its originating MLflow run, run.json, '
                                 'model_card.json, fairness.json, shap_lightgbm.json, '
                                 'logistic_coefficients.json and the approval record.')}]
    commit, branch, resolvable, dangling = pushed_files([f for f, _, _ in EVIDENCE_FILES])
    descriptions = {path: (label, note) for path, label, note in EVIDENCE_FILES}
    for path in resolvable:
        label, note = descriptions[path]
        attached.append({'type': 'Report',
                         'identifier': {'branch': branch, 'commit': commit, 'source': 'git',
                                        'filename': path},
                         'name': label, 'description': note})

    results = []
    for payload in attached:
        governance(f'/bundles/{bundle_id}/attachments', method='POST', token=token, payload=payload)
        results.append(payload['name'])
    print(json.dumps({'bundle_id': bundle_id, 'policy': policy['name'],
                      'stage': record.get('stage'), 'attached': results,
                      'not_attached': dangling}, indent=2))
    if dangling:
        print('\nNot attached - these files are committed locally but not on the remote, so the '
              'platform cannot resolve a (branch, commit, filename) pointer to them:\n  ' +
              '\n  '.join(dangling) +
              '\nThis is the read-only Git credential problem documented in docs/SECURITY.md. '
              'Grant Contents: Read and write, push the branch, then rerun this command.')
    print(f'\nReview at {cluster_url(token)}/governance/bundle/{bundle_id}')
    return 0


def status(args):
    """Everything a reviewer needs to answer "what is approved right now?"."""
    client = registry_client()
    versions = sorted(client.search_model_versions(f"name='{args.name}'"),
                      key=lambda v: int(v.version), reverse=True)
    rows = []
    for version in versions:
        tags = dict(version.tags or {})
        rows.append({'version': version.version, 'run_id': version.run_id,
                     'created_by': tags.get('mlflow.domino.user', ''),
                     'aliases': list(getattr(version, 'aliases', []) or []),
                     'approved': tags.get('governance.approved', 'false'),
                     'approved_by': tags.get('governance.approved_by', ''),
                     'approved_at': tags.get('governance.approved_at', ''),
                     'self_approval_override': tags.get('governance.self_approval_override', ''),
                     'gate_digest': tags.get('governance.gate_digest', ''),
                     'holdout_auc_pr': tags.get('hmda.holdout_auc_pr', ''),
                     'model_sha256': tags.get('hmda.model_sha256', '')[:16]})

    project = os.environ['DOMINO_PROJECT_ID']
    try:
        token = access_token()
        bundles = [{'id': b['id'], 'name': b['name'], 'policy': b.get('policyName'),
                    'stage': b.get('stage'), 'state': b.get('state')}
                   for b in governance(f'/bundles?projectId={project}', token=token).get('data', [])
                   if b.get('projectId') == project]
    except SystemExit as exc:
        bundles = [{'unavailable': str(exc)}]

    endpoints = [{'name': m['name'], 'id': m['id'], 'active_version': m.get('activeVersionNumber'),
                  'registry_version': (m.get('activeVersion') or {}).get('registeredModelVersion'),
                  'status': m.get('activeVersionStatus')}
                 for m in api(f'/v4/modelManager/getModels?projectId={project}')]

    print(json.dumps({'registered_model': args.name, 'versions': rows,
                      'promotion_mechanisms': promotion_mechanisms(client),
                      'governance_bundles': bundles, 'model_apis': endpoints}, indent=2, default=str))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--name', default=DEFAULT_MODEL, help='registered model name')
    sub = parser.add_subparsers(dest='command', required=True)

    def add_gate_arguments(target):
        target.add_argument('--version', required=True, help='registered model version')
        target.add_argument('--approver', default=None, help='the person signing off, by Domino username')
        target.add_argument('--reason', default=None, help='written rationale, recorded on the version')
        target.add_argument('--allow-self-approval', action='store_true',
                            help='permit the version creator to approve their own version; recorded in the audit trail')
        target.add_argument('--min-auc-pr', type=float, default=None, help='override the holdout AUC-PR floor')
        target.add_argument('--min-denial-recall', type=float, default=None, help='override the denial recall floor')

    checker = sub.add_parser('check', help='evaluate the promotion gate; writes nothing')
    add_gate_arguments(checker)
    checker.add_argument('--json', action='store_true', help='emit the full audit record as JSON')
    checker.set_defaults(func=check)

    approver = sub.add_parser('approve', help='run the gate and record a named approval on the version')
    add_gate_arguments(approver)
    approver.add_argument('--alias', default=ALIAS_APPROVED, help='registry alias to set on success')
    approver.set_defaults(func=approve_command)

    archiver = sub.add_parser('archive', help='demote a superseded version')
    archiver.add_argument('--version', required=True)
    archiver.add_argument('--reason', required=True)
    archiver.add_argument('--superseded-by', default=None)
    archiver.set_defaults(func=archive_command)

    bundler = sub.add_parser('bundle', help='create a Domino governance bundle and attach the evidence')
    bundler.add_argument('--version', required=True)
    bundler.add_argument('--policy', default=DEFAULT_POLICY, help='governance policy name or id')
    bundler.add_argument('--bundle-name', default=None)
    bundler.set_defaults(func=bundle)

    reporter = sub.add_parser('status', help='registry versions, approvals, bundles and endpoints')
    reporter.set_defaults(func=status)

    args = parser.parse_args()
    for name in ['approver', 'reason', 'allow_self_approval', 'min_auc_pr', 'min_denial_recall']:
        setattr(args, name, getattr(args, name, None))
    raise SystemExit(args.func(args))


if __name__ == '__main__':
    main()
