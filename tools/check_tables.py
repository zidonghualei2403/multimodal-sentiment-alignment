"""Reconcile grouped tables without loading any private example or neural network."""
from pathlib import Path
from csv import DictReader
ROOT=Path(__file__).resolve().parents[1]/'results'
def load(n):
    with (ROOT/'controls'/(n+'.csv')).open(encoding='utf-8-sig')as f:
        return list(DictReader(f))
def eq(x,y):
    if abs(float(x)-float(y))>1e-9:
        raise ValueError((x,y))
def run():
    scores={(r['dataset'],r['split'],r['condition']):float(r['mae']) for r in load('scores')}
    n=0
    for r in load('summary'):
        ds,sp=r['dataset'],r['split']
        stem='L'+r['head']+'_'
        for name,metric in [('true','truth'),('audio','acoustic'),('off','off'),('trueshift','wrong'),('random','random')]:
            eq(scores[ds,sp,stem+name],r[metric]);n+=1
        eq(float(r['wrong'])-float(r['truth']),r['gain_wrong'])
        eq(float(r['gain_wrong'])-float(r['gain_wrong_acoustic']),r['excess_shift_gain']);n+=2
    for r in load('training_inference'):
        eq(float(r['training'])+float(r['inference']),r['total']);n+=1
    for r in load('readout_interaction'):
        eq(float(r['advantage_P_time_off'])+float(r['change_when_timing_activated']),r['advantage_P'])
        eq(sum(float(r[k+'_contribution'])for k in ('neutral','weak','strong')),r['advantage_P']);n+=2
    for r in load('paired'):
        eq(float(r['other'])-float(r['first']),r['theta'])
        eq(float(r['theta'])+float(r['critical'])*float(r['se']),r['high'])
        eq(float(r['theta'])-float(r['critical'])*float(r['se']),r['low']);n+=3
    print('Checked',n,'aggregate identities.')
if __name__=='__main__':run()
