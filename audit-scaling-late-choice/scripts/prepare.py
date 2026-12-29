"""Map the upstream MATH example to numeric data only, no problem or solution text exported."""
import re, json, csv, zipfile, hashlib, pathlib, sys
from math_equivalence import is_equiv

source = pathlib.Path(sys.argv[1] if len(sys.argv)>1 else "input.zip")
assert hashlib.sha256(source.read_bytes()).hexdigest()=="660ecbd24d2a10d5db58570673e79532a3d76751c44ff8b1a459636f03c77535"
def integer(s):
    return isinstance(s,str) and bool(re.fullmatch(r'[+-]?[0-9]+',s.strip()))
questions=set()
with zipfile.ZipFile(source) as z, open("observations.csv","w",newline="") as f:
    writer=csv.writer(f)
    for i in range(300):
        data=json.loads(z.read(f"solutions/problem_{i}.json"))
        assert data['dataset_name']=='math'
        questions.add(data['problem'])
        gold=data["correct_answer"]
        answers=data["extracted_answers"]
        votes=data["all_solution_vera_approvals"]
        texts=data['solutions']
        assert len(votes)==len(answers)==len(texts)==16 and gold is not None
        if i==0:
            keys=sorted(votes[0])
            assert len(keys)==6 and keys[0].startswith('gemini') and all(k.startswith('gpt-') for k in keys[1:])
            writer.writerow(['task','candidate','match','answer_group','integer_mismatch','missing','literal','solution_group']+keys)
        for j,(a,v,t) in enumerate(zip(answers,votes,texts)):
            assert sorted(v)==keys and all(type(x)==bool for x in v.values())
            literal=(a==gold)
            hit=bool(is_equiv(a or "",gold))
            integer_bad=integer(gold) and integer(a) and int(a)!=int(gold)
            assert not (integer_bad and hit)
            writer.writerow([i,j,int(hit),answers.index(a),int(integer_bad),int(not a),int(literal),texts.index(t)]+[int(v[k]) for k in keys])
assert len(questions)==300
