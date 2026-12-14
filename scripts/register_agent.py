"""Register the HMDA analyst agent in the Model Registry, evidence included.

A Domino Model API is built from project files and cannot mount the Domino
Dataset the App reads, so the agent's evidence has to travel with the model.
Committing a copy of the reports into Git would work and is wrong: it puts a
second, mutable copy of published evidence in the repository, where it can
drift from the run that produced it.

Instead the reports ride along as MLflow model artifacts, which is where
published evidence already lives. The digests are checked against `run.json`
before anything is logged, so a drifted snapshot cannot be registered.

    python scripts/snapshot_reports.py      # refresh and verify the evidence
    python scripts/register_agent.py        # register a new version
    python scripts/domino_ops.py publish-agent --registered-model-version N

Scope: aggregate retrospective research. The agent scores no applicant.
"""
import os
import sys
from pathlib import Path

import mlflow.pyfunc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_NAME = os.getenv('HMDA_AGENT_MODEL_NAME', 'hmda-analyst-agent')
SNAPSHOT = ROOT / 'reports-v2-snapshot'


class AnalystAgent(mlflow.pyfunc.PythonModel):
    """pyfunc wrapper: one bounded, cited tool loop per input row."""

    def load_context(self, context):
        # Named explicitly: a Model API has none of a deployed App's automatic
        # trace routing, and an unnamed experiment emits against experiment 0,
        # which rejects the spans. Set before importing backend.tracing, which
        # reads the variable at module load.
        os.environ.setdefault('HMDA_TRACE_EXPERIMENT', 'HMDA Analyst Agent')
        os.environ['HMDA_REPORT_V2_DIR'] = context.artifacts['reports']
        from backend.reports_v2 import Reports
        self._reports = Reports(context.artifacts['reports'])

    def predict(self, context, model_input, params=None):
        from backend.analyst import Question, answer
        rows = model_input.to_dict('records') if hasattr(model_input, 'to_dict') else list(model_input)
        out = []
        for row in rows:
            history = row.get('history') or []
            if isinstance(history, str):
                history = [history]
            try:
                question = Question(message=row.get('message', ''), history=list(history))
            except Exception as exc:
                out.append({'status': 'refused', 'evidence': None,
                            'answer': 'The question could not be read. Send a non-empty message '
                                      'of at most 2000 characters.',
                            'error_type': type(exc).__name__})
                continue
            out.append(answer(self._reports, question))
        return out


def main():
    if not (SNAPSHOT / 'model_comparison.json').is_file():
        print('FAILED: run scripts/snapshot_reports.py first.')
        return 1
    import mlflow
    from mlflow.models import infer_signature
    import pandas as pd

    example = pd.DataFrame([{'message': 'How does the model perform across race groups?'}])
    signature = infer_signature(example, [{'status': 'ok', 'answer': '', 'evidence': None}])
    with mlflow.start_run(run_name='register-analyst-agent') as run:
        info = mlflow.pyfunc.log_model(
            name='agent',
            python_model=AnalystAgent(),
            artifacts={'reports': str(SNAPSHOT)},
            code_paths=[str(ROOT / 'backend')],
            signature=signature,
            input_example=example,
            pip_requirements=['mlflow==3.2.0', 'pandas', 'pydantic', 'requests'],
            registered_model_name=MODEL_NAME,
        )
        print(f'run {run.info.run_id}')
    print(f'registered {MODEL_NAME} -> {info.model_uri}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
