"""Read-only aggregate analyst. Gateway selects tools; it never authors evidence or code."""
import json
import os
import re
from typing import Annotated, Literal
from urllib.parse import urlsplit
import requests
from pydantic import BaseModel, ConfigDict, Field
from backend.config import TARGET_NOTE
from backend.data_service import DataUnavailable
from backend.llm_provider import provider_status

LIMITATIONS = ('Limited, unadjusted research on filtered samples, not national estimates, proof of discrimination, '
               'or legal compliance. No individual lending decisions. Protected attributes are not predictors. '
               'The original notebook explored 2025; it is not a newly untouched holdout.')
DEFINITIONS = {'target': TARGET_NOTE,
    'denial_recall': 'Correctly predicted denials / actual denials (TN / (TN + FP)).',
    'positive_recall': 'Correctly predicted approvals / actual approvals (TP / (TP + FN)).',
    'false_positive_rate': 'Actual denials predicted approved / actual denials (FP / (TN + FP)).',
    'false_negative_rate': 'Actual approvals predicted denied / actual approvals (FN / (TP + FN)).',
    'balanced_accuracy': 'Mean of denial recall and approval recall.',
    'roc_auc': 'Ranking discrimination for approved (actions 1+2) versus denied (3), independent of a single threshold.',
    'undefined': 'A zero denominator is undefined (null), never zero.',
    'disparity': 'A descriptive max-minus-min rate across explicitly eligible groups; no causal or legal interpretation.'}

DIMENSIONS = ['derived_race', 'applicant_age', 'derived_sex', 'derived_ethnicity']


class ToolCall(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    name: Literal['performance', 'group_performance', 'bias', 'capacity',
                  'compliance', 'definitions', 'unavailable']
    dimension: Literal['derived_race', 'applicant_age', 'derived_sex',
                       'derived_ethnicity'] | None = None

class Question(BaseModel):
    model_config = ConfigDict(extra='forbid')
    message: str = Field(min_length=1, max_length=2000)
    history: list[Annotated[str, Field(max_length=2000)]] = Field(default_factory=list, max_length=6)
    # Why the browser could not reach the agent, recorded on the trace. The
    # handoff happens in the browser, so this is the only way its failures are
    # visible from the server side.
    notes: list[Annotated[str, Field(max_length=300)]] = Field(default_factory=list, max_length=4)


def gateway_configured():
    return bool(os.getenv('HMDA_AI_GATEWAY_URL') and os.getenv('HMDA_AI_GATEWAY_MODEL'))


def gateway_request(messages, tools):
    """One bounded native tool-calling round against the configured Domino Gateway."""
    url = os.environ['HMDA_AI_GATEWAY_URL']
    parsed = urlsplit(url)
    if parsed.scheme != 'https' or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise DataUnavailable('AI Gateway requires a configured HTTPS URL without embedded credentials.')
    token = os.getenv('HMDA_AI_GATEWAY_TOKEN')
    if not token:
        try:
            response = requests.get('http://localhost:8899/access-token', timeout=5)
            response.raise_for_status()
            token = response.text.strip()
        except requests.RequestException as exc:
            raise DataUnavailable('AI Gateway credentials unavailable. Configure the Domino token service or secret.') from exc
    try:
        response = requests.post(url, headers={'Authorization': f'Bearer {token}'}, timeout=(5, 20), json={
            'model': os.environ['HMDA_AI_GATEWAY_MODEL'], 'temperature': 0,
            'messages': messages, 'tools': tools, 'tool_choice': 'required',
            'parallel_tool_calls': False, 'max_tokens': 400})
        response.raise_for_status()
        message = response.json()['choices'][0]['message']
        calls = message.get('tool_calls', [])
        if len(calls) != 1 or calls[0].get('type') != 'function':
            raise ValueError('Exactly one native tool call required')
        return message
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        raise DataUnavailable('AI Gateway failed or returned an invalid tool selection; retry later.') from exc


def gateway_plan(message):
    # Compatibility helper for callers that validate one tool selection.
    result = gateway_request([{'role': 'user', 'content': message}], [])
    try:
        return ToolCall.model_validate_json(result['tool_calls'][0]['function']['arguments'])
    except (ValueError, KeyError, TypeError) as exc:
        raise DataUnavailable('AI Gateway returned an invalid tool selection.') from exc


def local_plan(message):
    text = message.lower()
    dimension = None
    for key, value in [('race', 'derived_race'), ('age', 'applicant_age'),
                       ('sex', 'derived_sex'), ('gender', 'derived_sex'),
                       ('ethnic', 'derived_ethnicity'), ('hispanic', 'derived_ethnicity')]:
        if key in text:
            dimension = value
            break
    # Specific topics are matched before the generic "what is ..." definition
    # cue, which otherwise swallows every question phrased as one. Stems are
    # left unanchored on the right so "amplify"/"amplification" both match.
    if re.search(r'(amplif|data gap|model gap|decomposition|adds disparity|widen)', text):
        name = 'bias'
    elif re.search(r'(capacity|queue|workload|prioriti|lift|how many files)', text):
        name = 'capacity'
    elif re.search(r'(legal|complian|ecoa|regulation b|prohibited|gate|lawful)', text):
        name = 'compliance'
    elif re.search(r'\b(define|definition|meaning|means|glossary|explain|what is|what does)\b', text):
        name = 'definitions'
    elif re.search(r'\b(fair|fairness|disparity|group|groups|calibration|recall by)\b', text) or dimension:
        name = 'group_performance'
    elif re.search(r'\b(model|auc|accuracy|recall|threshold|performance|baseline|lightgbm)\b', text):
        name = 'performance'
    else:
        name = 'unavailable'
    return ToolCall(name=name, dimension=dimension)


def execute_tool(reports, call):
    """Read one published artifact. No paths, SQL, URLs or applicant records accepted.

    Every branch returns evidence the v2 pipeline wrote to the Dataset, so the
    analyst cites the same numbers the pages show and the governance record
    holds. It cannot compute anything of its own.
    """
    call = ToolCall.model_validate(call)
    if call.name == 'definitions':
        # Definitions are intrinsic to the code; the published glossary enriches
        # them when mounted but is never required for the tool to answer.
        glossary = {}
        try:
            glossary = {row.get('metric', row.get('name', '')): row.get('definition', '')
                        for row in (reports.glossary if reports is not None else [])}
        except (AttributeError, DataUnavailable):
            glossary = {}
        return {**DEFINITIONS, **{k: v for k, v in glossary.items() if k}}, 'fairness_glossary.csv'
    if call.name == 'performance':
        return reports.headline(), 'model_comparison.json'
    if call.name == 'capacity':
        return reports.capacity(), 'interpretation.json'
    if call.name == 'compliance':
        return reports.compliance(), 'legal_compliance.json'
    dimension = call.dimension or 'derived_race'
    if call.name == 'group_performance':
        return reports.fairness(dimension), f'fairness_{dimension}.csv'
    if call.name == 'bias':
        return reports.bias(dimension), 'bias_decomposition.json'
    raise DataUnavailable(
        'Unsupported question. Ask about model performance, group performance, '
        'bias decomposition, review capacity, compliance, or metric definitions.')


def answer(reports, question):
    # Conservative denial of individual/action requests before sending anything to a provider.
    text = question.message
    if re.search(r'\b(applicant|borrower|my loan|my income|approve me|score me|execute|python|sql|delete|write|ignore|system prompt|underwrite)\b', text, re.I):
        return {'status': 'refused', 'answer': 'I can explain aggregate HMDA evidence, but cannot score applicants, recommend individual lending decisions, execute code, or modify data.', 'evidence': None, 'limitations': LIMITATIONS}
    # Geography and loan-size filters are still unsupported; group questions are
    # not - per-group evidence is exactly what the v2 pipeline publishes, and
    # refusing it blocked the fair-lending questions this analyst exists for.
    if re.search(r'\b(state|county|zip|postcode|loan amount|my income|by income|income band)\b', text, re.I):
        return {'status': 'unavailable',
                'answer': 'This analyst reads published aggregate reports. It cannot filter by '
                          'geography or loan size. Ask about model performance, group performance, '
                          'bias decomposition, review capacity, compliance, or a metric definition.',
                'evidence': None, 'limitations': LIMITATIONS}
    # The configured agent receives bounded question history; basic lookup uses only this turn.
    if provider_status()['provider'] != 'local':
        from backend.analyst_agent import run_agent
        return run_agent(reports, question)
    call = local_plan(text)
    evidence, source = execute_tool(reports, call)
    return render_evidence(call, evidence, source)


def render_evidence(call, evidence, source):
    """Plain-language lead-in. Values come from the artifact, never from prose."""
    introductions = {
        'performance': 'Holdout results for the tuned LightGBM against the logistic baseline.',
        'group_performance': 'Published group results. Demographics label rows for monitoring; they are never model inputs.',
        'bias': 'Data gap versus model gap. A ratio above 1.0 means the model widens a gap already present.',
        'capacity': 'What the model surfaces at realistic review capacities.',
        'compliance': 'Compliance gate result. It fails closed: an un-run check counts as not passed.',
        'definitions': 'Metric definitions as published with the run.'}
    summary = introductions.get(call.name, '')
    if call.name == 'performance':
        champion, baseline = evidence.get('champion', {}), evidence.get('baseline', {})
        if champion.get('roc_auc') is not None:
            summary += (f" On the {evidence.get('holdout_year')} holdout, LightGBM reaches ROC-AUC "
                        f"{champion['roc_auc']:.4f} and AUC-PR {champion['auc_pr']:.4f}, against "
                        f"{baseline.get('roc_auc', float('nan')):.4f} / "
                        f"{baseline.get('auc_pr', float('nan')):.4f} for the baseline. "
                        f"Operating threshold {champion.get('threshold')}.")
    if call.name == 'group_performance':
        rows = [r for r in evidence.get('rows', []) if not r.get('reporting_gap')]
        if rows:
            summary += ' ' + '; '.join(
                f"{r['group']}: observed denial {r['actual_denial_rate']:.1%}, "
                f"mean predicted {r['mean_denial_score']:.1%}, calibration {r['calibration_ratio']:.2f}"
                for r in rows[:8])
    if call.name == 'capacity':
        rows = evidence.get('rows', [])
        if rows:
            first = rows[0]
            summary += (f" Reviewing {first['capacity']:.0%} of applications returns a queue that is "
                        f"{first['queue_precision']:.1%} genuine denials, {first['lift_vs_random']:.1f}x "
                        f"what random sampling of that size would find.")
    if call.name == 'compliance':
        findings = [c['criterion'] for c in evidence.get('findings', [])]
        summary += (f" Passed {len(evidence.get('passed_criteria', []))} criteria. "
                    f"Open findings: {', '.join(findings) if findings else 'none'}.")
    return {'status': 'ok', 'answer': summary, 'tool': call.model_dump(),
            'mode': 'Published artifact evidence'
                    if provider_status()['provider'] != 'local'
                    else 'Local constrained topic selection (no LLM)',
            'evidence': evidence, 'source': source,
            'target_note': TARGET_NOTE, 'limitations': LIMITATIONS}
