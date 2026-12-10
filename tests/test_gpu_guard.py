"""scripts/gpu-guard.sh refuses with exit code 75 when the card stays short of NEED_MB (fake nvidia-smi on PATH)."""
import os
import stat
import subprocess
from pathlib import Path

GUARD = Path(__file__).resolve().parents[1] / "scripts" / "gpu-guard.sh"


def fake_smi(tmp_path, free_values):
    """A nvidia-smi that prints the next number of `free_values` on every call (the last one repeats)."""
    state = tmp_path / "calls"
    state.write_text("0")
    values = " ".join(str(v) for v in free_values)
    script = tmp_path / "nvidia-smi"
    script.write_text(f'#!/usr/bin/env bash\nn=$(cat "{state}"); v=({values}); i=$n; [ $i -ge ${{#v[@]}} ] && i=$((${{#v[@]}}-1))\n'
                      f'echo "${{v[$i]}}"; echo $((n+1)) > "{state}"\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return tmp_path


def run(tmp_path, need, free_values, wait="2"):
    bin_dir = fake_smi(tmp_path, free_values)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "GPU_GUARD_WAIT_S": wait}
    return subprocess.run(["bash", str(GUARD), str(need), "--", "echo", "started"], capture_output=True, text=True, env=env, timeout=30)


def test_starts_when_there_is_room(tmp_path):
    r = run(tmp_path, 2000, [5000])
    assert r.returncode == 0 and r.stdout.strip() == "started"


def test_refuses_with_75_when_the_card_stays_full(tmp_path):
    r = run(tmp_path, 2000, [500])
    assert r.returncode == 75
    assert "started" not in r.stdout
    assert "no room" in r.stderr and "need 2000" in r.stderr


def test_starts_when_memory_frees_during_the_wait(tmp_path):
    r = run(tmp_path, 2000, [500, 800, 3000], wait="5")
    assert r.returncode == 0 and r.stdout.strip() == "started"


def test_starts_without_a_card(tmp_path):
    empty = tmp_path / "bin"
    empty.mkdir()
    (empty / "nvidia-smi").write_text("#!/usr/bin/env bash\nexit 9\n")
    (empty / "nvidia-smi").chmod(0o755)
    env = {**os.environ, "PATH": f"{empty}:{os.environ['PATH']}", "GPU_GUARD_WAIT_S": "1"}
    r = subprocess.run(["bash", str(GUARD), "2000", "--", "echo", "started"], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 0 and r.stdout.strip() == "started"


def test_an_open_whole_card_lease_refuses_every_other_model_but_its_own_starts(tmp_path):
    # the sample overlay declares the whole-card kind "batch" (tests/fixtures/overlay/overlay.toml)
    import json
    import time
    leases = tmp_path / "leases"
    leases.mkdir()
    now = time.time()
    (leases / "abc.json").write_text(json.dumps({"id": "abc", "kind": "batch", "holder": "nightly", "models": ["batch"],
                                                 "created": now, "last_beat": now, "last_turn": now, "max_idle_s": 900, "max_total_s": 14400}))
    bin_dir = fake_smi(tmp_path, [11000])
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "GPU_GUARD_WAIT_S": "1", "GPU_LEASE_DIR": str(leases),
           "STACK_OVERLAY": str(Path(__file__).resolve().parent / "fixtures" / "overlay")}
    r = subprocess.run(["bash", str(GUARD), "900", "--", "echo", "started"], capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 75 and "started" not in r.stdout and "a batch job holds the GPU lease" in r.stderr
    r = subprocess.run(["bash", str(GUARD), "900", "--", "echo", "started"], capture_output=True, text=True,
                       env={**env, "GPU_GUARD_ROLE": "batch"}, timeout=30)
    assert r.returncode == 0 and r.stdout.strip() == "started"
