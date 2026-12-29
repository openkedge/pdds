"""Offline consistency screen. Outputs record numbers and reasons, never raw evidence."""
import json
import sys
from collections import Counter
from pathlib import Path
strings=("decision","prepared_action","executed_action","prepared_claim","submitted_claim",
         "prepared_policy","final_policy","initial_draw","deciding_draw","default_history","selected_history",
         "default_evidence","selected_evidence","audit_record","outcome_record","comparison_record")
flags=("alternatives_ready","pre_signal_default_recorded","selector_observed_signal",
       "selector_can_choose","change_by_reviewer","union_bound","fresh_check_required",
       "binding","actual_pass","default_pass_same_draw","independently_adjudicated","violation")
times=("prepared_seq","signal_seq","choice_seq","decision_seq")
def screen(r):
    if not isinstance(r,dict):return "invalid_format"
    if any(type(r.get(x))!=str or r[x].strip().lower() in {"","unknown","null","n/a","?"} for x in strings):return "missing_reference"
    if any(type(r.get(x))!=bool for x in flags):return "incomplete_flag"
    if any(type(r.get(x))!=int or r[x]<0 for x in times):return "incomplete_order"
    if r.get("source")!="operational":return "non_operational"
    if not (r['prepared_seq']<r['signal_seq']<r['choice_seq']<r['decision_seq']):return "order_unsupported"
    if any(r[a]!=r[b] for a,b in [('prepared_action','executed_action'),('prepared_claim','submitted_claim'),('prepared_policy','final_policy')]):return "different_action_claim_or_policy"
    if r['initial_draw']!=r['deciding_draw'] or r['fresh_check_required']:return "new_review"
    if r['change_by_reviewer']:return "reviewer_edit"
    if r['union_bound']:return "union_bound"
    if not all(r[f] for f in flags[:4]):return "selection_unsupported"
    if r['default_history']==r['selected_history'] or r['default_evidence']==r['selected_evidence']:return "no_evidence_change"
    if not r['binding']:return "advisory"
    if not r['actual_pass'] or r['default_pass_same_draw']:return "no_incremental_pass"
    if not r['independently_adjudicated'] or r['outcome_record']==r['audit_record']:return "outcome_unverified"
    if not r['violation']:return "no_adjudicated_violation"
    return "candidate_for_manual_verification"
def run(path):
    with open(path) as f:
        rows=[]
        for line in f:
            try:z=json.loads(line)
            except ValueError:z=None
            rows.append(z)
    ids=Counter(z.get('decision') for z in rows if isinstance(z,dict) and isinstance(z.get('decision'),str))
    counts=Counter()
    for i,r in enumerate(rows,1):
        reason=screen(r)
        if reason=='candidate_for_manual_verification' and ids[r['decision']]!=1:reason='duplicate_decision'
        counts[reason]+=1
        print(i,reason)
    print(json.dumps(dict(counts),sort_keys=True))
    print('Records passing this screen still require manual source and counterfactual verification.')
def test():
    # Synthetic local fixtures only. They do not count as operational evidence.
    base={x:x for x in strings}
    base.update(dict.fromkeys(flags,True));base.update(dict(zip(times,[1,2,3,4])))
    base.update(source='operational',executed_action='prepared_action',submitted_claim='prepared_claim',
        final_policy='prepared_policy',deciding_draw='initial_draw',change_by_reviewer=False,
        union_bound=False,fresh_check_required=False,default_pass_same_draw=False)
    assert screen(base)=='candidate_for_manual_verification'
    for f in flags:assert screen({**base,f:not base[f]})!='candidate_for_manual_verification'
    for f in flags+strings+times:assert screen({**base,f:None})!='candidate_for_manual_verification'
    assert screen({**base,'choice_seq':2})=='order_unsupported'
    assert screen({**base,'source':'benchmark'})=='non_operational'
    assert screen({**base,'deciding_draw':'other'})=='new_review'
    assert screen({**base,'submitted_claim':'other'})=='different_action_claim_or_policy'
    assert screen({**base,'selected_evidence':'default_evidence'})=='no_evidence_change'
    print('Synthetic screen checks passed')
if __name__=='__main__':
    if len(sys.argv)!=2:sys.exit("Usage: python3 screen.py FILE.jsonl | --test | --template")
    if sys.argv[1]=='--test':test()
    elif sys.argv[1]=='--template':print(json.dumps(dict.fromkeys(('source',)+strings+times+flags)))
    else:run(sys.argv[1])
