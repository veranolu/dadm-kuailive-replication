"""Pure-Python exact classifier; panel audit, not raw-event reconstruction."""
from itertools import product
from fractions import Fraction
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
import argparse, csv, hashlib, json

def sign(n): return (n>0)-(n<0)
def classify(c0,b0,c1,b1):
    if any(type(x) is not int or x<0 for x in (c0,b0,c1,b1)):
        raise ValueError("counts must be nonnegative Python integers")
    g=sign(c1-c0)
    d0,d1=c0+b0,c1+b1
    if min(d0,d1)==0: return g,None
    return g,sign(c1*d0-c0*d1)

def oracle(c0,b0,c1,b1):
    a,b=c0+b0,c1+b1
    if min(a,b)==0: return sign(c1-c0),None
    return sign(c1-c0),sign(Fraction(c1,b)-Fraction(c0,a))

def state(a,b,refs,fn):
    return fn(a[0],sum(a[i] for i in refs),b[0],sum(b[i] for i in refs))

def validate_panel(path):
    users=defaultdict(dict)
    with path.open(newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            k=row['user_id']; w=int(row['wave'])
            assert k and w not in users[k]
            x=tuple(Decimal(row[c]) for c in ('comment_count','click_count','like_count','gift_count'))
            assert all(q.is_finite() and q>=0 and q==int(q) for q in x)
            users[k][w]=tuple(int(q) for q in x)
    assert all(set(waves)=={1,2,3} for waves in users.values())
    refs={'CL':(2,), 'CLK':(1,2),'CLKG':(1,2,3)}
    cmp=Counter(); n=Counter(); common=Counter(); layers=Counter()
    for waves in users.values():
        for t in (1,2):
            a,b=waves[t],waves[t+1]
            n['nominal']+=1
            ls={}
            for R,ix in refs.items():
                x=state(a,b,ix,classify); y=state(a,b,ix,oracle)
                assert x==y,(R,a,b,x,y)
                cmp[R]+=1; ls[R]=x
                if x[0]==1:
                    n[R+'_growth']+=1
                    if x[1] is None:n[R+'_undefined']+=1
                    else:
                        n[R+'_admissible']+=1
                        if x[1]==-1:n[R+'_GWKP']+=1
                        if x[1]==0:n[R+'_tie']+=1
            if a[0]<b[0]:
                layer='zero_baseline' if a[0]==0 else 'positive_baseline'
                layers[layer+'_growth']+=1
                if ls['CLK'][1] is not None:
                    layers[layer+'_eligible']+=1
                    layers[layer+'_GWKP']+=int(ls['CLK'][1]==-1)
                if ls['CL'][1] is not None:
                    assert ls['CLK'][1] is not None
                    common[f"CL_{int(ls['CL'][1]==-1)}_CLK_{int(ls['CLK'][1]==-1)}"]+=1
    return {'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'users':len(users),'exact_oracle_comparisons':dict(cmp),'counts':dict(n),'common_matrix':dict(common),'layers':dict(layers)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--equal',type=Path,required=True);p.add_argument('--historical',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=p.parse_args()
    n=0
    for vals in product(range(11),repeat=4):
        assert classify(*vals)==oracle(*vals)
        n+=1
    # Values well beyond exact floating-point integer representation.
    stress=[(10**30,10**30+1,10**30+1,10**30+2),(10**30,10**30,10**30+1,10**30+2),
            (0,0,1,2),(1,0,2,0),(0,9,1,100),(1,1,3,3)]
    for vals in stress: assert classify(*vals)==oracle(*vals)
    out={'exhaustive_count_vectors_0_to_10':n,'additional_boundary_and_large_integer_cases':len(stress),'mismatches':0,
         'equal7d':validate_panel(p.equal),'historical':validate_panel(p.historical)}
    x=out['equal7d']; h=out['historical']
    assert x['counts']['CLK_admissible']==15475 and x['counts']['CLK_GWKP']==1784 and x['counts']['CLK_tie']==89
    assert x['common_matrix']=={'CL_0_CLK_0':7454,'CL_0_CLK_1':730,'CL_1_CLK_0':1830,'CL_1_CLK_1':1054}
    assert h['counts']['CLK_admissible']==16942 and h['counts']['CLK_GWKP']==2146
    assert h['common_matrix']=={'CL_0_CLK_0':7935,'CL_0_CLK_1':883,'CL_1_CLK_0':1966,'CL_1_CLK_1':1263}
    p.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
