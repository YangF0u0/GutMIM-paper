from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.interaction_response import relative_share_response

u,v,response,issue=relative_share_response({'source':.2,'target':.6,'other':.2},{'target':.5,'other':.5},'target',['target','other'])
assert not issue and math.isclose(u,.75) and math.isclose(v,.5)
assert math.isclose(response,.2)
_,_,reverse,issue=relative_share_response({'target':.5,'other':.5},{'target':.75,'other':.25},'target',['target','other'])
assert not issue and math.isclose(response,-reverse)
_,_,missing,issue=relative_share_response({'target':0.,'other':1.},{'target':0.,'other':1.},'target',['target','other'])
assert math.isnan(missing) and issue=='both_reclosed_target_shares_zero'
print('normalized_response_checks=passed')
