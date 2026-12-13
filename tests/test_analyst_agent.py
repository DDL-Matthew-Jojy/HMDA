import json
from contextlib import contextmanager
import pytest
from backend.analyst import Question, ToolCall, answer
from backend.analyst_agent import run_agent
from backend import tracing
from backend.reports_v2 import Reports


@pytest.fixture
def reports():
    live = Reports()
    if any(v != 'ready' for v in live.available().values()):
        pytest.skip('published reports not mounted')
    return live


def action(name, arguments, identity='call1'):
    return {'role':'assistant','tool_calls':[{'id':identity,'type':'function',
            'function':{'name':name,'arguments':json.dumps(arguments)}}]}


def test_agent_observes_results_and_combines_tools(reports):
    seen=[]
    def gateway(messages, tools):
        seen.append(messages.copy())
        if len(seen)==1: return action('read_hmda',{'name':'performance'})
        observation=json.loads(messages[-1]['content'])
        if len(seen)==2:
            assert observation['data']['champion']['model']=='lightgbm_tuned'
            assert observation['id']=='E1'
            return action('read_hmda',{'name':'definitions'},'call2')
        assert observation['id']=='E2' and 'target' in observation['data']
        return action('finish_analysis',{'evidence_ids':['E1','E2'],'conclusion':'supported'},'call3')
    result=run_agent(reports,Question(message='Review performance and explain target'),request=gateway)
    assert result['status']=='ok' and result['steps']==3
    assert len(result['evidence'])==2 and 'ROC-AUC' in result['answer']
    assert result['trace'][1]['tool']['name']=='definitions'
    assert result['citations'][0]=={'evidence_id':'E1','tool':'performance',
                                    'artifacts':['model_comparison.json','model_selection.json']}


def test_fairness_execution_is_traced_and_cited(monkeypatch,reports):
    monkeypatch.delenv('HMDA_DISABLE_DOMINO_TRACING',raising=False)

    spans, root_outputs = [], []

    class Span:
        def __init__(self,name,span_type):
            self.name,self.span_type=name,span_type
            self.inputs,self.outputs={},{}
        def set_inputs(self,value): self.inputs=value
        def set_outputs(self,value): self.outputs=value

    @contextmanager
    def fake_span(name,span_type):
        span=Span(name,span_type)
        spans.append(span)
        yield span

    def fake_add_tracing(name,span_type):
        assert name=='hmda_analyst_request' and span_type=='AGENT'
        def decorate(function):
            def invoke():
                value=function()
                root_outputs.append(value)
                return value
            return invoke
        return decorate

    monkeypatch.setattr(tracing,'_load_add_tracing',lambda:fake_add_tracing)
    monkeypatch.setattr(tracing,'_start_span',fake_span)
    calls=iter([
        action('read_hmda',{'name':'group_performance','dimension':'derived_race'}),
        action('finish_analysis',{'evidence_ids':['E1'],'conclusion':'supported'},'call2'),
    ])
    result=run_agent(reports,Question(message='Compare model evidence by demographic group.'),
                     request=lambda *args:next(calls))

    span=next(s for s in spans if s.name=='group_performance')
    expected=['fairness_derived_race.csv','fairness_summary.csv']
    assert span.span_type=='TOOL'
    assert span.inputs=={'tool':'group_performance','dimension':'derived_race','evidence_id':'E1'}
    assert span.outputs=={'status':'ok','evidence_id':'E1','artifacts':expected}
    assert result['citations']==[{'evidence_id':'E1','tool':'group_performance','artifacts':expected}]
    assert 'observed denial' in result['answer']
    assert root_outputs[0]['citations']==result['citations']
    # Group rates are evidence the server rendered; raw rows never leave in the trace payload.
    assert 'data' not in root_outputs[0]


def test_missing_tracing_dependencies_fall_back(monkeypatch):
    monkeypatch.delenv('HMDA_DISABLE_DOMINO_TRACING',raising=False)
    monkeypatch.setattr(tracing,'_load_add_tracing',lambda:(_ for _ in ()).throw(ImportError()))
    calls=[]
    assert tracing.trace_agent_call(lambda:calls.append('ran') or {'status':'ok'})=={'status':'ok'}
    assert calls==['ran']


def test_unavailable_span_exporter_does_not_block_tool(monkeypatch):
    monkeypatch.delenv('HMDA_DISABLE_DOMINO_TRACING',raising=False)
    monkeypatch.setattr(tracing,'_start_span',lambda *args:(_ for _ in ()).throw(RuntimeError()))
    token=tracing._TRACE_ACTIVE.set(True)
    try:
        with tracing.child_span('fairness','TOOL',{'year':2025}):
            executed=True
    finally:
        tracing._TRACE_ACTIVE.reset(token)
    assert executed


@pytest.mark.parametrize('bad',[
    action('shell',{'command':'rm -rf /'}),
    action('read_hmda',{'name':'overview','sql':'SELECT *'}),
    action('finish_analysis',{'evidence_ids':['invented'],'conclusion':'supported'}),
    action('finish_analysis',{'evidence_ids':['E1'],'conclusion':'supported','answer':'AUC 0.99'}),
])
def test_invalid_actions_and_fabricated_evidence_fail_closed(bad):
    result=run_agent(None,Question(message='Show outcomes'),request=lambda *args:bad)
    assert result['status']=='error' and result['evidence']==[]


def test_tool_failure_observed_and_not_hidden():
    from backend.data_service import DataUnavailable
    class Missing:
        """performance is unavailable; definitions still answers."""
        glossary=[]
        def headline(self): raise DataUnavailable('Published report unavailable')
    calls=iter([action('read_hmda',{'name':'performance'}),
                action('read_hmda',{'name':'definitions'},'c2'),
                action('finish_analysis',{'evidence_ids':['E2'],'conclusion':'supported'},'c3')])
    seen=[]
    def gateway(messages,tools):
        seen.append(messages.copy());return next(calls)
    result=run_agent(Missing(),Question(message='Review performance'),request=gateway)
    assert result['status']=='insufficient'
    assert json.loads(seen[1][-1]['content'])['status']=='unavailable'
    assert result['trace'][0]['status']=='unavailable'


def test_repetition_stops():
    result=run_agent(None,Question(message='Define target'),request=lambda *args:action('read_hmda',{'name':'definitions'}))
    assert result['status']=='error' and result['steps']==2


def test_bounded_tool_budget(reports):
    axes=['derived_race','applicant_age','derived_sex','derived_ethnicity']
    count=0
    def gateway(*args):
        nonlocal count
        count+=1
        arguments=({'name':'group_performance','dimension':axes[count-1]} if count<=4
                   else {'name':'performance'} if count==5 else {'name':'definitions'})
        return action('read_hmda',arguments,str(count))
    result=run_agent(reports,Question(message='Review every dimension'),request=gateway)
    assert count==6 and len(result['evidence'])==5 and result['status']=='error'


def test_configured_path_uses_agent(monkeypatch,reports):
    from backend import analyst_agent
    monkeypatch.setenv('HMDA_AI_GATEWAY_URL','https://example.test/gateway')
    monkeypatch.setenv('HMDA_AI_GATEWAY_MODEL','test')
    calls=iter([action('read_hmda',{'name':'definitions'}),action('finish_analysis',{'evidence_ids':['E1'],'conclusion':'supported'})])
    monkeypatch.setattr(analyst_agent,'gateway_request',lambda *args:next(calls))
    result=answer(reports,Question(message='Explain target',history=['Show model performance']))
    assert result['steps']==2 and 'agent' in result['mode']
