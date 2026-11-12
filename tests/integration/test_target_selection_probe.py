import json
from pathlib import Path
import pytest
from tools.experiments.target_selection_pilot import probe_targets, existing_probe_result


def test_narrow_fixed_populations_still_get_three_nonoverlapping_targets():
    assert probe_targets(range(2,16))==[2,8,15]
    assert probe_targets(range(25,40))==[25,32,39]
    assert probe_targets(range(40))==[8,20,31]
    with pytest.raises(ValueError):probe_targets(range(9))


def test_completed_episode_is_reused_without_changing_file(tmp_path):
    path=tmp_path/'episode.json'
    row=dict(seed=1,scene='static',goal=3,initial_state_sha256='state',steps=2,return_sum=.3)
    path.write_text(json.dumps(dict(result=row,trace=[dict(reward=.1),dict(reward=.2)])))
    before=path.read_bytes()
    assert existing_probe_result(path,1,'static',3,'state','model')==row
    assert path.read_bytes()==before
    with pytest.raises(ValueError):existing_probe_result(path,2,'static',3,'state','model')
    with pytest.raises(ValueError):existing_probe_result(path,1,'static',3,'different','model')
    row['steps']=3
    path.write_text(json.dumps(dict(result=row,trace=[])))
    with pytest.raises(ValueError):existing_probe_result(path,1,'static',3,'state','model')
