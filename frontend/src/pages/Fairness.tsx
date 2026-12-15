import { useState } from 'react'
import { useApi, pct, num, dec } from '../lib/api'
import { Panel, State, Notice, Chart } from '../components/UI'

const blue='#1c598f', slate='#8eafd0'

/** The model never sees a prohibited basis. This states that plainly and then
 *  reports what the measurement found anyway, including where it fell short. */
function Standard(){
 const detail=useApi('model/detail')
 const fields:string[]=detail.data?.excluded_protected_attributes||[]
 return <Panel title="What this model is not allowed to do"
   subtitle="Equal Credit Opportunity Act and Regulation B, 12 CFR 1002">
  <p className="body-copy">Race, ethnicity, sex and age are <strong>prohibited bases</strong> under 12 CFR 1002.2(z). The model does not train on them, score on them, or receive them at request time. There is no setting that turns this on.</p>
  <State request={detail}>
   <div className="compliance-item">
    <strong><span className="status-dot pass"/>Not used as features</strong>
    <p>{fields.length} demographic fields — {fields.join(', ')} — are excluded from the feature set. The pipeline asserts this on every run; the assertion failing stops training.</p>
   </div>
   <div className="compliance-item">
    <strong><span className="status-dot pass"/>Refused at the endpoint</strong>
    <p>The deployed model rejects a request carrying a demographic field with an error naming the field, rather than quietly dropping it. You can run that check live from the Classifier page.</p>
   </div>
   <div className="compliance-item">
    <strong><span className="status-dot pass"/>Kept for measurement only</strong>
    <p>Demographics are retained to <em>audit</em> outcomes, which is what HMDA requires (Regulation C, 12 CFR 1003.4(a)(10)). Measuring disparity needs the labels; scoring does not get them.</p>
   </div>
   <div className="compliance-item">
    <strong><span className="status-dot pass"/>Group-conditional scoring refused</strong>
    <p>Fitting a different threshold or model per group would be disparate treatment even if it narrowed a gap. The pipeline refuses those remedies by name rather than leaving them available.</p>
   </div>
  </State>
  <p className="chart-note">Fairness through awareness — adjusting a score because of someone's race — is unlawful in US mortgage underwriting. Everything below measures outcomes of a model that cannot see these fields.</p>
 </Panel>
}

/** "Joint" on derived_race is not a group. HMDA assigns it when the applicant
 *  and co-applicant report different races, so a rate for it describes a mix of
 *  people rather than anyone's experience, and it cannot be read the way the
 *  named groups can. It is excluded from the group displays and the exclusion
 *  is stated on screen. The published artifacts still contain it: they are the
 *  frozen record, and the analyst still reads them. */
const COMPOSITE_GROUPS = new Set(['Joint'])
const named = (rows:any[]) => rows.filter((r:any)=>!COMPOSITE_GROUPS.has(r.group))
const dropped = (rows:any[]) => rows.filter((r:any)=>COMPOSITE_GROUPS.has(r.group)).map((r:any)=>r.group)
const CompositeNote = ({names}:{names:string[]}) => names.length
  ? <p className="chart-note">{names.join(', ')} {names.length>1?'are':'is'} not shown: HMDA assigns {names.length>1?'these':'this'} when the applicant and co-applicant report different races, so the row describes a mix of people rather than one group. The published reports still include {names.length>1?'them':'it'}.</p>
  : null

/** Predicted risk against what actually happened, per group. This lives with
 *  the other demographic cuts rather than on Overview: it is the same claim as
 *  the calibration ratios below it, and the dimension picker belongs in one
 *  place when the compliance story is what is being judged. */
function Performance(){
 const dimensions=useApi('dimensions')
 const [dimension,setDimension]=useState('derived_race')
 const performance=useApi(`performance?dimension=${dimension}`)
 const rows=(performance.data?.rows||[]).filter((r:any)=>!r.reporting_gap)
 const gaps=(performance.data?.rows||[]).filter((r:any)=>r.reporting_gap)
 // Observed rate vs the model's MEAN PREDICTED RISK. These are the two
 // quantities that should agree. Charting the flagged rate here instead
 // invited the false reading that the model undercounts every group: the
 // flagged rate is a function of the 0.28 threshold, not of accuracy.
 const chart=rows.map((r:any)=>({name:r.group,actual_denial_rate:r.actual_denial_rate,mean_denial_score:r.mean_denial_score}))
 const worst=rows.reduce((a:any,r:any)=>!a||Math.abs((r.calibration_ratio??1)-1)>Math.abs((a.calibration_ratio??1)-1)?r:a,null)
 return <Panel title="Predicted risk against what happened"
   subtitle="Pick a dimension. Groups come from HMDA fields held out of training — they label rows for monitoring and are never model inputs.">
  <State request={dimensions}>
   <div className="segmented" role="group" aria-label="Choose a dimension">
    {(dimensions.data?.dimensions||[]).map((d:any)=>
      <button key={d.value} aria-pressed={d.value===dimension} onClick={()=>setDimension(d.value)}>{d.label}</button>)}
   </div>
  </State>
  <State request={performance}>
   <p className="chart-note">These two bars should agree. <strong>Observed denial rate</strong> is what actually happened in the 2025 holdout; <strong>average predicted risk</strong> is the mean probability the model assigned to that group. Where they line up, the model has the level roughly right.</p>
   <Chart data={chart} percent horizontal height={Math.max(230,chart.length*52)} series={[
     {key:'actual_denial_rate',name:'Observed denial rate',color:blue},
     {key:'mean_denial_score',name:'Average predicted risk',color:slate}]}/>
   {worst&&<p className="chart-note">Closest agreement is a calibration ratio of 1.00. The widest miss on this dimension is <strong>{worst.group}</strong> at {dec(worst.calibration_ratio,2)} — the model {(worst.calibration_ratio??1)<1?'under-states':'over-states'} risk for that group. A ratio that moves in different directions across groups is a fair-lending finding in its own right, not just a tuning detail.</p>}
   <div className="table-wrap"><table>
    <thead><tr><th>Group</th><th>Records</th><th>Observed denial rate</th><th>Model-flagged rate</th><th>Separation (ROC-AUC)</th><th>Denial recall</th><th>Calibration ratio</th></tr></thead>
    <tbody>{rows.map((r:any)=><tr key={r.group}>
     <td><strong>{r.group}</strong>{r.small_group&&<span className="badge warning">small sample</span>}</td>
     <td>{num(r.n)}</td><td>{pct(r.actual_denial_rate)}</td><td>{pct(r.predicted_denial_rate)}</td>
     <td>{dec(r.roc_auc)}</td><td>{pct(r.denial_recall)}</td><td>{dec(r.calibration_ratio,2)}</td></tr>)}
    </tbody></table></div>
   {gaps.length>0&&<p className="chart-note">Not shown above: {gaps.map((g:any)=>`${g.group} (${num(g.n)} records)`).join(', ')}. These describe gaps in HMDA reporting rather than groups of people, so a difference against them is a data-quality finding, not a fair-lending one.</p>}
   <p className="chart-note"><strong>Model-flagged rate</strong> is how often the score crossed the {''}operating threshold. It sits below the observed rate for every group by construction: with a denial base rate near 9%, only the clearest cases clear the bar. It is a function of where the threshold is set, not a measure of accuracy — compare it with denial recall, not with the observed rate.</p>
   <p className="chart-note">Full fairness measures, including where the model adds disparity, are on the Fairness page.</p>
  </State>
 </Panel>
}

function Measured(){
 const dimensions=useApi('dimensions')
 const [dimension,setDimension]=useState('derived_race')
 const fairness=useApi(`fairness?dimension=${dimension}`)
 const shown=(fairness.data?.rows||[]).filter((r:any)=>!r.reporting_gap)
 const rows=named(shown)
 const omitted=dropped(shown)
 const chart=rows.map((r:any)=>({name:r.group,false_positive_rate:r.false_positive_rate,denial_recall:r.denial_recall}))
 return <Panel title="Measured outcomes by group"
   subtitle="Error rates, calibration and treatment equality on the 2025 holdout.">
  <State request={dimensions}>
   <div className="segmented" role="group" aria-label="Choose a dimension">
    {(dimensions.data?.dimensions||[]).map((d:any)=>
      <button key={d.value} aria-pressed={d.value===dimension} onClick={()=>setDimension(d.value)}>{d.label}</button>)}
   </div>
  </State>
  <State request={fairness}>
   <Chart data={chart} percent horizontal height={Math.max(230,chart.length*52)} series={[
     {key:'denial_recall',name:'Denial recall (caught)',color:blue},
     {key:'false_positive_rate',name:'False positive rate',color:slate}]}/>
   <div className="table-wrap"><table>
    <thead><tr><th>Group</th><th>Records</th><th>Denial recall</th><th>False positive rate</th><th>False negative rate</th><th>Calibration ratio</th><th>Treatment equality</th></tr></thead>
    <tbody>{rows.map((r:any)=><tr key={r.group}>
     <td><strong>{r.group}</strong>{r.small_group&&<span className="badge warning">small sample</span>}</td>
     <td>{num(r.n)}</td><td>{pct(r.denial_recall)}</td><td>{pct(r.false_positive_rate)}</td>
     <td>{pct(r.false_negative_rate)}</td><td>{dec(r.calibration_ratio,2)}</td><td>{dec(r.treatment_equality_fp_over_fn,2)}</td></tr>)}
    </tbody></table></div>
   <CompositeNote names={omitted}/>
   <p className="chart-note"><strong>False positive rate</strong> is an approved applicant the model flagged — the error that would cost someone a loan if this drove decisions. <strong>Calibration ratio</strong> compares predicted to observed risk; 1.00 is exact. <strong>Treatment equality</strong> is the ratio of false positives to false negatives within the group.</p>
  </State>
 </Panel>
}

function Decomposition(){
 const [dimension,setDimension]=useState('derived_race')
 const bias=useApi(`bias?dimension=${dimension}`)
 const dimensions=useApi('dimensions')
 const allGroups=bias.data?.rows||[]
 const groups=named(allGroups)
 const omittedBias=dropped(allGroups)
 return <Panel title="Does the model add disparity, or reflect it?"
   subtitle="Separating the gap already present in the data from the gap the model introduces.">
  <State request={dimensions}>
   <div className="segmented" role="group" aria-label="Choose a dimension">
    {(dimensions.data?.dimensions||[]).map((d:any)=>
      <button key={d.value} aria-pressed={d.value===dimension} onClick={()=>setDimension(d.value)}>{d.label}</button>)}
   </div>
  </State>
  <State request={bias}>
   {groups.length>0?<><p className="chart-note">Each group is compared with <strong>{bias.data?.reference_group}</strong> ({bias.data?.reference_rule}).</p>
    <div className="table-wrap"><table>
     <thead><tr><th>Group</th><th>Records</th><th>Data gap</th><th>Model gap</th><th>Amplification</th></tr></thead>
     <tbody>{groups.map((g:any)=><tr key={g.group}>
      <td><strong>{g.group}</strong></td>
      <td>{num(g.n)}</td>
      <td>{g.data_gap!=null?pct(g.data_gap):'—'}</td>
      <td>{g.model_gap!=null?pct(g.model_gap):'—'}</td>
      <td>{g.amplification_ratio!=null?`${dec(g.amplification_ratio,2)}×`:'—'}
       {g.amplification_ratio>1.25&&<span className="badge warning">above tolerance</span>}</td></tr>)}
     </tbody></table></div></>
    :<p className="chart-note">Decomposition detail for this dimension is in the published artifact.</p>}
   <CompositeNote names={omittedBias}/>
   <p className="chart-note"><strong>Data gap</strong> is the denial-rate difference already in the historical record against the reference group, after accounting for {(bias.data?.legitimate_factors||[]).join(', ')||'legitimate factors'}. <strong>Model gap</strong> is the difference in what the model predicts for those same applications. An amplification ratio above 1.0 means the model widens a gap that was already there; the gate tolerance is 1.25×.</p>
   {bias.data?.data_vs_model_note&&<p className="chart-note">{bias.data.data_vs_model_note}</p>}
   {bias.data?.does_not_prove&&<Notice>{Array.isArray(bias.data.does_not_prove)?bias.data.does_not_prove.join(' '):bias.data.does_not_prove}</Notice>}
  </State>
 </Panel>
}

export function Fairness(){
 return <><Performance/><Measured/><Decomposition/><Standard/></>
}
