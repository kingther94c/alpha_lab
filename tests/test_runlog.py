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
