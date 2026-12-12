import { useState } from 'react'
import { useApi, pct, num, dec } from '../lib/api'
import { Panel, Stat, State, Notice, Chart } from '../components/UI'

const blue='#1c598f', slate='#8eafd0'

/** How the model performed across the data, sliced by a held-out demographic
 *  field. These fields label rows for monitoring; none of them is a model input. */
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
 return <Panel title="How the model performed across the data"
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

function Headline(){
 const headline=useApi('model/headline')
 const d=headline.data
 return <State request={headline}>
  {d&&<><div className="stats">
   <Stat label="Separation (ROC-AUC)" value={dec(d.champion?.roc_auc)} note={`LightGBM on the ${d.holdout_year} holdout`}/>
   <Stat label="Precision-recall (AUC-PR)" value={dec(d.champion?.auc_pr)} note={`Baseline logistic regression ${dec(d.baseline?.auc_pr)}`}/>
   <Stat label="Operating threshold" value={String(d.champion?.threshold ?? '—')} note="Score at or above this is flagged as denial risk"/>
   <Stat label="Training rows" value={num(d.training_rows?.lightgbm_tuned)} note="2021–2023 applications, every row"/>
  </div>
  <p className="body-copy">{d.headline}</p>
  <p className="body-copy">Read that in proportion. A ROC-AUC near 0.82 is moderate, not strong: at the operating threshold the model catches roughly half of the applications that were actually denied, so it is a screening and monitoring aid rather than anything that could stand in for underwriting. Public HMDA carries no credit score, assets, reserves or employment history — the variables an underwriter leans on hardest — which bounds how well any model fit to this data can do.</p>
  {d.caveat&&<Notice>{d.caveat}</Notice>}
  <p className="chart-note">{d.target_note}</p></>}
 </State>
}

/** AUC answers "how well does it rank?"; a reviewer asks "what do I find if I
 *  can only look at 1% of files?". That is the number worth leading with. */
function Capacity(){
 const capacity=useApi('capacity')
 const d=capacity.data
 const top=(d?.rows||[])[0]
 return <Panel title="What the model is actually useful for"
   subtitle="Capture and precision at realistic review capacities, against random sampling.">
  <State request={capacity}>
   {d&&<>
   <p className="body-copy">No team reviews every file. The honest test of a screening model is what it surfaces when you can review only a small share — and here the ranking is doing real work even though the headline AUC is moderate.</p>
   {top&&<div className="stats">
     <Stat label="Review capacity" value={`${Math.round(top.capacity*100)}%`} note={`${num(top.reviews)} of ${num(d.population)} applications`}/>
     <Stat label="Of those flagged, truly denied" value={pct(top.queue_precision,1)} note="Queue precision at that cut"/>
     <Stat label="Better than random" value={`${dec(top.lift_vs_random,1)}×`} note="Denials found versus sampling at random"/>
     <Stat label="Denial base rate" value={pct(d.prevalence)} note={`${num(d.denials)} denials in the holdout`}/>
   </div>}
   <div className="table-wrap"><table>
    <thead><tr><th>If you can review…</th><th>Files</th><th>Share of all denials found</th><th>Of those reviewed, truly denied</th><th>Versus random</th></tr></thead>
    <tbody>{(d.rows||[]).map((r:any)=><tr key={r.capacity}>
     <td><strong>{Math.round(r.capacity*100)}% of applications</strong></td>
     <td>{num(r.reviews)}</td><td>{pct(r.capture_rate,1)}</td>
     <td>{pct(r.queue_precision,1)}</td><td>{dec(r.lift_vs_random,1)}×</td></tr>)}
    </tbody></table></div>
   <p className="chart-note">Read the first row as: reviewing the 1% of applications the model scores highest returns a queue that is {top?pct(top.queue_precision,1):'—'} genuine denials, about {top?dec(top.lift_vs_random,1):'—'}× what random sampling of the same size would find. Precision falls as the queue grows, which is the trade-off to decide deliberately rather than inherit from a default.</p>
   <p className="chart-note">The operating threshold of {d.threshold} was chosen on the 2024 validation split by maximising denial F1 — which weights a missed denial and a wasted review equally. That is a business dial, not a property of the model; a different cost ratio should move it.</p>
   </>}
  </State>
 </Panel>
}

function ModelDetail(){
 const detail=useApi('model/detail')
 const d=detail.data
 const leaky=Object.keys(d?.excluded_leaky_fields||{})
 const protectedFields:string[]=d?.excluded_protected_attributes||[]
 return <Panel title="The model: LightGBM, Optuna-tuned, Platt-calibrated"
   subtitle="Gradient-boosted decision trees, searched with Optuna and calibrated so the score reads as a probability.">
  <State request={detail}>
   {d&&<>
   <p className="body-copy">LightGBM builds an ensemble of shallow decision trees, each one correcting the errors of those before it. That suits this data: the signal is mostly in interactions and thresholds — a high debt-to-income ratio matters more at a high loan-to-value, and both matter differently by loan type — which a linear model can only approximate. Hyperparameters were searched with <strong>Optuna</strong> (tree-structured Parzen estimator) with median pruning and early stopping, so unpromising configurations were abandoned rather than trained to completion.</p>
   <p className="body-copy">Raw boosted scores are not probabilities; they are ranked well but poorly scaled. A <strong>Platt calibration</strong> step fits a logistic transform on held-out data so a score of 0.30 means roughly a 30% denial rate. That is what makes the operating threshold meaningful and the per-group calibration ratios on this page interpretable.</p>
   <div className="grid-two">
    <div><h3>Inputs ({d.features?.length||0})</h3>
     <p className="chart-note">{(d.features||[]).join(', ')}</p></div>
    <div><h3>Held out by policy</h3>
     <p className="chart-note"><strong>Prohibited bases ({protectedFields.length}):</strong> {protectedFields.join(', ')||'—'} — excluded from training and refused at the scoring endpoint.</p>
     <p className="chart-note"><strong>Leaky fields ({leaky.length}):</strong> fields only knowable after the decision, such as denial reason and rate spread. Including them would inflate accuracy and teach the model nothing.</p></div>
   </div>
   <h3>What moves the score</h3>
   <Chart data={(d.shap||[]).slice(0,10).map((s:any)=>({name:s.feature,mean_abs_shap:s.mean_abs_shap}))}
     horizontal height={380} series={[{key:'mean_abs_shap',name:'Mean |SHAP| (log-odds)',color:blue}]}/>
   <p className="chart-note">Mean absolute SHAP value: how much each input moves the score on average, regardless of direction. Debt-to-income and loan-to-value dominate — the two ratios an underwriter would look at first.</p>
   {d.split&&<><h3>Split</h3><dl>
     <dt>Train</dt><dd>{(d.split.train||[]).join(', ')||'—'}</dd>
     <dt>Validate</dt><dd>{(d.split.validation||[]).join(', ')||'—'}</dd>
     <dt>Holdout</dt><dd>{(d.split.holdout||[]).join(', ')||'—'}</dd>
   </dl><p className="chart-note">Split by year, not at random: the model is tested on applications from a year it never saw, which is how it would be used.</p></>}
   </>}
  </State>
 </Panel>
}

export function Overview(){
 return <><Headline/><Capacity/><Performance/><ModelDetail/></>
}
