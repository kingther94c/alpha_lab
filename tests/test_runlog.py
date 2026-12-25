import numpy as np

from alpha_lab.utils import runlog


def test_a_rerun_of_the_same_configuration_is_not_a_new_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "RESULTS_DIR", tmp_path)
    assert runlog.read_runs("vol").empty

    runlog.log_run("vol", "har", params={"h": 21}, metrics={"skill": 0.03}, snapshot="s1")
    runlog.log_run("vol", "har", params={"h": 21}, metrics={"skill": 0.04}, snapshot="s1")
    runlog.log_run("vol", "har", params={"h": 5}, metrics={"skill": 0.01})
    runlog.log_run("other", "har", params={"h": 21}, metrics={})

    trials = runlog.read_runs("vol")
    assert len(trials) == 2                                         # two distinct configurations
    assert trials.loc[trials["params"] == {"h": 21}, "metrics"].iloc[0] == {"skill": 0.04}
    assert len(runlog.read_runs("vol", latest_only=False)) == 3     # every line is kept on disk
    assert len(runlog.read_runs()) == 3


def test_config_id_depends_on_values_not_python_types(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "RESULTS_DIR", tmp_path)
    for h in (21, 21.0, np.int64(21)):
        runlog.log_run("t", "m", params={"h": h}, metrics={"n": np.int64(3), "s": np.float64(0.5)})
    assert len(runlog.read_runs("t")) == 1
    assert runlog.read_runs("t")["metrics"].iloc[0] == {"n": 3, "s": 0.5}
    a = np.zeros(5000)
    b = a.copy()
    b[2500] = 1.0                                    # same abbreviated repr, different array
    for w in (a, b):
        runlog.log_run("arr", "m", params={"w": w}, metrics={})
    assert len(runlog.read_runs("arr")) == 2
