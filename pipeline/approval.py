"""Model-registry promotion gate: machine-checkable criteria plus a named human approver.

"Someone looks at the fairness report and nods" is not a control: it leaves no
record of what was checked, against what threshold, or by whom. This module
replaces that with a state machine whose output *is* the audit record.

    evidence = Evidence.from_registry(client, 'hmda-denial-lightgbm', 4)
    result = PromotionGate().evaluate(evidence, approver='someone_else')
    if result.passed:
        approve(client, 'hmda-denial-lightgbm', 4, approver=..., reason=...)

Two things are deliberately separated:

* the gate (`PromotionGate.evaluate`) is pure and offline - it reads the run's
  own artifacts and returns a pass/fail per criterion with the observed value
  and the threshold it was compared against. It never mutates the registry, so
  `check` is safe to run against production at any time.
* promotion (`approve`) refuses to run unless the gate passed, then writes the
  decision onto the model version itself - tags plus a JSON artifact on the
  originating run - so the approval cannot drift away from the thing approved.

Promotion state is carried by registry **aliases**, not `current_stage`.
MLflow 3.x deprecates `transition_model_version_stage`; the Domino-hosted
tracking server still answers that route, but aliases are the supported
mechanism and are what `promotion_mechanisms()` reports first. Nothing here
writes a stage.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

from pipeline.config import LEAKY_COLUMNS, PROTECTED_COLUMNS

# Alias vocabulary. `candidate` is set by training; the gate moves a version to
# `approved`, a deploy moves it to `production`, and a superseded version is
# demoted to `archived` (see docs/GOVERNANCE.md, "Change management").
ALIAS_CANDIDATE = 'candidate'
ALIAS_APPROVED = 'approved'
ALIAS_PRODUCTION = 'production'
ALIAS_ARCHIVED = 'archived'

RUN_SUMMARY_ARTIFACT = 'run.json'
FAIRNESS_ARTIFACT = 'reports/fairness.json'
MODEL_CARD_ARTIFACT = 'models/model_card.json'
BIAS_ARTIFACT = 'reports/bias_decomposition.json'
LEGAL_ARTIFACT = 'reports/legal_compliance.json'
APPROVAL_ARTIFACT_DIR = 'governance'

# The MLflow tag value limit is 5000 characters; the full criteria blob is
# stored as an artifact and only a compact digest goes on the version.
TAG_VALUE_LIMIT = 5000


class PromotionRefused(RuntimeError):
    """The gate said no. Carries the failing criteria so the caller can print them."""

    def __init__(self, result):
        self.result = result
        failed = ', '.join(c.name for c in result.criteria if not c.passed)
        super().__init__(f'Promotion gate failed: {failed}')


# ---------------------------------------------------------------------------
# Criteria
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Criterion:
    """One machine-checkable condition, recorded whether it passed or not.

    A gate that only records its failures cannot be used as evidence that the
    passing checks were actually performed, so every criterion is emitted with
    the value observed and the threshold it was compared against.
    """
    name: str
    passed: bool
    observed: object
    threshold: object
    detail: str
    requires_human: bool = False

    def to_dict(self):
        return {'criterion': self.name, 'passed': self.passed, 'observed': self.observed,
                'threshold': self.threshold, 'detail': self.detail,
                'requires_human': self.requires_human}

    def __str__(self):
        return f'[{"PASS" if self.passed else "FAIL"}] {self.name}: {self.detail}'


@dataclass(frozen=True)
class Thresholds:
    """Promotion floors. Changing any of these forces re-approval - see GOVERNANCE.md."""
    min_holdout_auc_pr: float = 0.45
    min_denial_recall: float = 0.35
    min_disparate_impact_ratio: float = 0.80          # four-fifths rule, 29 CFR 1607.4(D)
    calibration_band: tuple = (0.80, 1.25)            # mean predicted / observed, per group
    required_fairness_axes: tuple = tuple(PROTECTED_COLUMNS)
    model_key: str = 'lightgbm_tuned'
    holdout_split: str = 'holdout'

    def to_dict(self):
        return {'min_holdout_auc_pr': self.min_holdout_auc_pr,
                'min_denial_recall': self.min_denial_recall,
                'min_disparate_impact_ratio': self.min_disparate_impact_ratio,
                'calibration_band': list(self.calibration_band),
                'required_fairness_axes': list(self.required_fairness_axes),
                'model_key': self.model_key, 'holdout_split': self.holdout_split}


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------
@dataclass
class Evidence:
    """Everything the gate reads, pulled once so the gate itself stays offline.

    `created_by` is the identity that produced the version. It is the trainer,
    and the separation-of-duties rule below refuses to let that identity sign
    off on its own work.
    """
    name: str
    version: str
    run_id: str
    created_by: str
    run_summary: dict = field(default_factory=dict)
    fairness: dict = field(default_factory=dict)
    model_card: dict = field(default_factory=dict)
    model_sha256: str = ''
    source: dict = field(default_factory=dict)
    # The ECOA criteria need the data-vs-model decomposition; without it the
    # amplification check has nothing to read and fails closed rather than
    # passing a version nobody checked for prohibited-basis amplification.
    bias_decomposition: dict = field(default_factory=dict)
    legal_compliance: dict = field(default_factory=dict)

    @classmethod
    def from_registry(cls, client, name, version, download_dir=None):
        """Load the run artifacts behind a registered version. Fails loudly if absent."""
        model_version = client.get_model_version(name, str(version))
        tags = dict(model_version.tags or {})
        root = Path(download_dir or tempfile.mkdtemp(prefix='hmda-governance-'))
        root.mkdir(parents=True, exist_ok=True)

        def artifact(path, required=True):
            try:
                local = client.download_artifacts(model_version.run_id, path, str(root))
            except Exception as exc:                 # noqa: BLE001 - surfaced as a gate failure
                if required:
                    raise RuntimeError(
                        f'{name} v{version}: run {model_version.run_id} has no {path!r}. '
                        'The version was not produced by pipeline/train.py, or its artifacts '
                        'were pruned; it cannot be promoted.') from exc
                return {}
            return json.loads(Path(local).read_text())

        return cls(name=name, version=str(version), run_id=model_version.run_id,
                   created_by=tags.get('mlflow.domino.user') or tags.get('mlflow.user', ''),
                   run_summary=artifact(RUN_SUMMARY_ARTIFACT),
                   fairness=artifact(FAIRNESS_ARTIFACT),
                   model_card=artifact(MODEL_CARD_ARTIFACT, required=False),
                   bias_decomposition=artifact(BIAS_ARTIFACT, required=False),
                   legal_compliance=artifact(LEGAL_ARTIFACT, required=False),
                   model_sha256=tags.get('hmda.model_sha256', ''),
                   source={'git_commit': tags.get('mlflow.source.git.commit', ''),
                           'git_branch': tags.get('mlflow.source.git.branch', ''),
                           'source_type': tags.get('mlflow.source.type', ''),
                           'domino_run_id': tags.get('mlflow.domino.run_id', ''),
                           'domino_run_number': tags.get('mlflow.domino.run_number', ''),
                           'environment_revision_id': tags.get('mlflow.domino.environment_revision_id', ''),
                           'hardware_tier': tags.get('mlflow.domino.hardware_tier', ''),
                           'dataset_info': tags.get('mlflow.domino.dataset_info', '')})

    def holdout(self, model_key, split='holdout'):
        return ((self.run_summary.get('results') or {}).get(model_key) or {}).get(split) or {}

    def fairness_report(self, model_key):
        return self.fairness.get(model_key) or {}


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------
@dataclass
class GateResult:
    name: str
    version: str
    run_id: str
    criteria: list
    thresholds: Thresholds
    approver: str = ''
    created_by: str = ''
    self_approval_override: bool = False
    evaluated_at: str = ''

    @property
    def passed(self):
        return all(c.passed for c in self.criteria)

    @property
    def failures(self):
        return [c for c in self.criteria if not c.passed]

    def to_dict(self):
        return {'registered_model': self.name, 'version': self.version, 'run_id': self.run_id,
                'decision': 'pass' if self.passed else 'fail',
                'evaluated_at': self.evaluated_at,
                'approver': self.approver, 'created_by': self.created_by,
                'self_approval_override': self.self_approval_override,
                'thresholds': self.thresholds.to_dict(),
                'criteria': [c.to_dict() for c in self.criteria],
                'failed_criteria': [c.name for c in self.failures]}

    def digest(self):
        """One compact line per criterion, small enough for an MLflow tag."""
        return '; '.join(f'{c.name}={"pass" if c.passed else "fail"}' for c in self.criteria)


class PromotionGate:
    """Refuses promotion unless every criterion passes.

    All criteria are evaluated even after the first failure: a reviewer needs the
    whole picture, and a gate that short-circuits produces a record that cannot
    be compared across versions.
    """

    def __init__(self, thresholds=None):
        self.thresholds = thresholds or Thresholds()

    def evaluate(self, evidence, approver=None, allow_self_approval=False, reason=''):
        t = self.thresholds
        criteria = [
            *self._performance(evidence),
            self._leakage(evidence),
            *self._fairness(evidence),
            *self._legal(evidence),
            self._approver(evidence, approver, allow_self_approval),
            self._reason(reason),
        ]
        return GateResult(name=evidence.name, version=evidence.version, run_id=evidence.run_id,
                          criteria=criteria, thresholds=t, approver=approver or '',
                          created_by=evidence.created_by,
                          self_approval_override=bool(allow_self_approval),
                          evaluated_at=datetime.now(timezone.utc).isoformat())

    # -- performance --------------------------------------------------------
    def _performance(self, evidence):
        t = self.thresholds
        holdout = evidence.holdout(t.model_key, t.holdout_split)
        out = []
        for name, key, floor in [('holdout_auc_pr', 'auc_pr', t.min_holdout_auc_pr),
                                 ('holdout_denial_recall', 'denial_recall', t.min_denial_recall)]:
            value = holdout.get(key)
            if value is None:
                out.append(Criterion(name, False, None, floor,
                                     f'{t.model_key}.{t.holdout_split}.{key} is absent from run.json'))
                continue
            out.append(Criterion(name, value >= floor, round(float(value), 6), floor,
                                 f'{key} {value:.4f} on the {t.holdout_split} split '
                                 f'({"at or above" if value >= floor else "below"} the {floor} floor)'))
        return out

    # -- leakage ------------------------------------------------------------
    def _leakage(self, evidence):
        """Re-derive the leakage verdict here rather than trusting a logged boolean.

        The training job already calls `assert_no_leakage`, but the gate exists to
        catch the case where that call was removed, so it checks the recorded
        feature list against the policy independently.
        """
        features = list(evidence.run_summary.get('features') or [])
        if not features:
            return Criterion('leakage_policy', False, None, 'no feature in LEAKY_COLUMNS or PROTECTED_COLUMNS',
                             'run.json records no feature list; the leakage policy cannot be verified')
        leaky = sorted(f for f in features if f.split('__')[-1] in LEAKY_COLUMNS)
        protected = sorted(f for f in features if f.split('__')[-1] in PROTECTED_COLUMNS)
        violations = leaky + protected
        detail = (f'{len(features)} features, none outcome-bearing and none a protected attribute'
                  if not violations else
                  f'blocked columns reached the model inputs: {", ".join(violations)}')
        return Criterion('leakage_policy', not violations, violations,
                         'no feature in LEAKY_COLUMNS or PROTECTED_COLUMNS', detail)

    # -- fairness -----------------------------------------------------------
    def _fairness(self, evidence):
        t = self.thresholds
        report = evidence.fairness_report(t.model_key)
        axes = report.get('axes') or {}
        missing = [axis for axis in t.required_fairness_axes if axis not in axes]
        out = [Criterion('fairness_axes_present', not missing, sorted(axes),
                         list(t.required_fairness_axes),
                         'every required fairness axis is reported' if not missing
                         else f'fairness report is missing: {", ".join(missing)}')]
        if missing:
            # Without the full axis set the two measures below would silently pass
            # on a partial report, which is the failure mode this gate exists to stop.
            out.append(Criterion('disparate_impact_ratio', False, None, t.min_disparate_impact_ratio,
                                 'not evaluated: the fairness report is incomplete'))
            out.append(Criterion('group_calibration_ratio', False, None, list(t.calibration_band),
                                 'not evaluated: the fairness report is incomplete'))
            return out

        out.append(self._disparate_impact(axes))
        out.append(self._calibration(axes))
        return out

    def _disparate_impact(self, axes):
        floor = self.thresholds.min_disparate_impact_ratio
        worst, offenders = None, []
        for axis, payload in axes.items():
            for row in payload.get('comparisons') or []:
                ratio = row.get('disparate_impact_ratio', row.get('adverse_impact_ratio'))
                if ratio is None:
                    continue
                if worst is None or ratio < worst[0]:
                    worst = (float(ratio), axis, row.get('group', ''))
                if ratio < floor:
                    offenders.append(f'{axis}/{row.get("group", "")}={ratio:.3f}')
        if worst is None:
            return Criterion('disparate_impact_ratio', False, None, floor,
                             'no eligible group comparison carried a disparate impact ratio')
        ratio, axis, group = worst
        detail = (f'lowest ratio {ratio:.4f} ({axis}: {group})'
                  if not offenders else f'below the four-fifths floor: {", ".join(offenders)}')
        return Criterion('disparate_impact_ratio', not offenders, round(ratio, 6), floor, detail)

    def _calibration(self, axes):
        """Calibration ratio = mean predicted denial score / observed denial rate.

        A group below the band is under-predicted: the portfolio review would
        under-flag exactly the applicants whose observed denial rate is highest.
        Groups under the fairness module's support thresholds are excluded,
        because a ratio on ~30 denials is noise, not a finding.
        """
        low, high = self.thresholds.calibration_band
        observed, offenders = {}, []
        for axis, payload in axes.items():
            for row in payload.get('groups') or []:
                if row.get('small_group') or row.get('demographic_unavailable'):
                    continue
                ratio = row.get('calibration_ratio')
                if ratio is None:
                    continue
                label = f'{axis}/{row.get("group", "")}'
                observed[label] = round(float(ratio), 4)
                if not low <= ratio <= high:
                    offenders.append(f'{label}={ratio:.3f}')
        if not observed:
            return Criterion('group_calibration_ratio', False, None, [low, high],
                             'no eligible group carried a calibration ratio')
        detail = (f'{len(observed)} eligible groups inside [{low}, {high}]' if not offenders else
                  f'outside [{low}, {high}]: {", ".join(offenders)}')
        return Criterion('group_calibration_ratio', not offenders, observed, [low, high], detail)

    # -- the human ----------------------------------------------------------
    def _legal(self, evidence):
        """The ECOA / Regulation B criteria, re-derived rather than trusted.

        A logged `legal_compliance.json` says what the training run concluded.
        This recomputes from the same evidence, so a run cannot certify its own
        lawfulness - the same reason the leakage criterion is re-derived from the
        recorded feature list rather than read from a boolean.
        """
        from pipeline.legal import ComplianceGate, LegalEvidence

        report = evidence.fairness_report(self.thresholds.model_key)
        labels = {str(g.get('group')) for axis in (report.get('axes') or {}).values()
                  for g in (axis.get('groups') or [])}
        result = ComplianceGate().evaluate(LegalEvidence(
            features=list(evidence.run_summary.get('features') or []),
            proxy_probe=report.get('proxy_probe'),
            decomposition=evidence.bias_decomposition,
            artifacts={'run.json': evidence.run_summary, 'fairness.json': evidence.fairness,
                       'model_card.json': evidence.model_card},
            group_labels=tuple(sorted(labels)),
            model_key=self.thresholds.model_key,
            run_id=evidence.run_id))
        # The behavioural disparate-treatment check needs a live scorer, which the
        # registry gate does not hold. It is reported by the training run instead;
        # dropping it here keeps this gate honest about what it actually verified.
        return [c for c in result.criteria if c.name != 'disparate_treatment_scoring_path']

    def _approver(self, evidence, approver, allow_self_approval):
        """Separation of duties: the identity that trained the version cannot sign it off."""
        approver = (approver or '').strip()
        creator = (evidence.created_by or '').strip()
        if not approver:
            return Criterion('named_human_approver', False, None, 'a named approver, not the version creator',
                             'no approver supplied; promotion requires a named person', requires_human=True)
        if approver.lower() == creator.lower() and creator:
            if not allow_self_approval:
                return Criterion('named_human_approver', False, approver,
                                 'a named approver, not the version creator',
                                 f'{approver} created this version; separation of duties forbids '
                                 'self-approval (override with --allow-self-approval, which is recorded)',
                                 requires_human=True)
            return Criterion('named_human_approver', True, approver,
                             'a named approver, not the version creator',
                             f'{approver} created this version and self-approved under an explicit '
                             'override; this is recorded in the audit trail', requires_human=True)
        return Criterion('named_human_approver', True, approver,
                         'a named approver, not the version creator',
                         f'approved by {approver}; version was created by {creator or "unknown"}',
                         requires_human=True)

    def _reason(self, reason):
        reason = (reason or '').strip()
        return Criterion('approval_reason_recorded', bool(reason), reason or None,
                         'a non-empty written rationale',
                         'rationale recorded' if reason else 'no written rationale supplied',
                         requires_human=True)


# ---------------------------------------------------------------------------
# Registry writes
# ---------------------------------------------------------------------------
def promotion_mechanisms(client):
    """Report which promotion mechanisms the tracking server actually answers.

    MLflow 3.x deprecates stage transitions in favour of aliases, but deployments
    differ in what they expose, so this probes rather than assumes. Both probes
    are read-only or deliberately invalid: nothing is promoted.
    """
    import mlflow
    result = {'mlflow_version': mlflow.__version__, 'aliases': False, 'stages': False,
              'preferred': 'alias'}
    registry = os.getenv('MLFLOW_TRACKING_URI', '') or getattr(client, 'tracking_uri', '')
    try:
        client.get_model_version_by_alias('__hmda_governance_probe__', '__probe__')
        result['aliases'] = True
    except Exception as exc:                        # noqa: BLE001 - the message is the probe
        text = str(exc)
        result['aliases'] = 'ENDPOINT_NOT_FOUND' not in text and 'Not Implemented' not in text
    try:
        import requests
        response = requests.post(f'{registry.rstrip("/")}/api/2.0/mlflow/model-versions/transition-stage',
                                 json={'name': '__hmda_governance_probe__', 'version': '1',
                                       'stage': '__probe__', 'archive_existing_versions': False},
                                 timeout=15)
        # An existing route answers with an MLflow error code - it rejects the bogus
        # stage, or the probe model. A missing route returns ENDPOINT_NOT_FOUND or
        # the platform's HTML 404 page, neither of which carries `error_code`.
        body = response.text
        result['stages'] = ('"error_code"' in body and 'ENDPOINT_NOT_FOUND' not in body)
        result['stages_note'] = (f'HTTP {response.status_code}: {body[:160]} '
                                 '(deprecated in MLflow 3.x; this project uses aliases)')
    except Exception as exc:                        # noqa: BLE001
        result['stages_note'] = f'probe failed: {exc}'
    return result


def approval_record(result, reason, extra=None):
    """The artifact that is the decision. Everything a later reviewer needs is in here."""
    payload = result.to_dict()
    payload['reason'] = reason
    payload['recorded_by_process'] = {
        'domino_project_id': os.getenv('DOMINO_PROJECT_ID', ''),
        'domino_project_name': os.getenv('DOMINO_PROJECT_NAME', ''),
        'domino_run_id': os.getenv('DOMINO_RUN_ID', ''),
        'domino_starting_username': os.getenv('DOMINO_STARTING_USERNAME', ''),
    }
    payload.update(extra or {})
    return payload


def approve(client, name, version, approver, reason, thresholds=None,
            allow_self_approval=False, alias=ALIAS_APPROVED, evidence=None):
    """Run the gate and, only if it passes, record the approval on the version.

    The decision lands in three places on purpose: tags (searchable from the
    registry UI), a JSON artifact on the originating run (the full criteria), and
    an alias (what a deployment resolves). A ticket in another system is not one
    of them.
    """
    evidence = evidence or Evidence.from_registry(client, name, version)
    gate = PromotionGate(thresholds)
    result = gate.evaluate(evidence, approver=approver, allow_self_approval=allow_self_approval,
                           reason=reason)
    if not result.passed:
        raise PromotionRefused(result)

    record = approval_record(result, reason, extra={
        'model_sha256': evidence.model_sha256, 'source': evidence.source,
        'alias': alias, 'promotion_mechanism': 'alias'})

    target = Path(tempfile.mkdtemp(prefix='hmda-approval-')) / f'approval_v{evidence.version}.json'
    target.write_text(json.dumps(record, indent=2, default=str))
    client.log_artifact(evidence.run_id, str(target), APPROVAL_ARTIFACT_DIR)

    criteria_json = json.dumps([c.to_dict() for c in result.criteria], default=str)
    tags = {
        'governance.approved': 'true',
        'governance.approved_by': approver,
        'governance.approved_at': result.evaluated_at,
        'governance.approval_reason': reason,
        'governance.created_by': evidence.created_by,
        'governance.self_approval_override': str(bool(allow_self_approval)).lower(),
        'governance.gate_decision': 'pass',
        'governance.gate_digest': result.digest(),
        'governance.gate_thresholds': json.dumps(result.thresholds.to_dict()),
        'governance.approval_artifact': f'{APPROVAL_ARTIFACT_DIR}/{target.name}',
        'governance.alias': alias,
    }
    if len(criteria_json) <= TAG_VALUE_LIMIT:
        tags['governance.gate_criteria'] = criteria_json
    for key, value in tags.items():
        client.set_model_version_tag(name, str(version), key, value)
    client.set_registered_model_alias(name, alias, str(version))
    record['tags'] = tags
    return record


def archive(client, name, version, reason, superseded_by=None, alias=ALIAS_ARCHIVED):
    """Demote a superseded version. The version is never deleted - the record outlives it."""
    tags = {'governance.archived': 'true',
            'governance.archived_at': datetime.now(timezone.utc).isoformat(),
            'governance.archive_reason': reason}
    if superseded_by:
        tags['governance.superseded_by'] = str(superseded_by)
    for key, value in tags.items():
        client.set_model_version_tag(name, str(version), key, value)
    client.set_registered_model_alias(name, alias, str(version))
    return {'registered_model': name, 'version': str(version), 'alias': alias, 'tags': tags}
