"""Refresh just the KL-reference unbalanced observations."""
import json
import os
import capture_pot as capture

old = json.loads((capture.HERE / "captured_pot.json").read_text())
for case in old:
    if case["kind"] != "unbalanced":
        capture.CASES[case["id"].rsplit("-", 1)[1]] = case
old_skips = json.loads((capture.HERE / "capture_skips.json").read_text())
for entry in old_skips:
    if not entry["test"].startswith("test/unbalanced/"):
        capture.SKIPPED[(entry["test"], entry["call"], entry["reason"])] = True
capture.observe(capture.ot.unbalanced, "sinkhorn_unbalanced", "unbalanced")
os.chdir(capture.SOURCE)
status = capture.pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider",
                             "test/unbalanced/test_sinkhorn.py",
                             "-k", "not device and not gradient and not warmstart and not barycenter and not multi"],
                            plugins=[capture.Capture()])
(capture.HERE / "captured_pot.json").write_text(json.dumps(list(capture.CASES.values()), allow_nan=False))
(capture.HERE / "capture_skips.json").write_text(json.dumps([
    dict(test=t, call=n, reason=r) for t, n, r in capture.SKIPPED], indent=2))
(capture.HERE / "capture_unbalanced_status.json").write_text(json.dumps(dict(pytest_exit=int(status), unique_inputs=len(capture.CASES))))
