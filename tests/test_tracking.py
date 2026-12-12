import socket

from bbc.tracking import (
    dvc_file_md5,
    dvc_lock_out_md5,
    flatten,
    git_info,
    resolve_tracking_uri,
)


def test_flatten():
    assert flatten({"model": {"C": 2, "name": "logreg"}, "seed": 1}) == {
        "model.C": 2,
        "model.name": "logreg",
        "seed": 1,
    }


def test_dvc_file_md5(tmp_path):
    p = tmp_path / "x.csv.dvc"
    p.write_text("outs:\n- md5: 0123456789abcdef0123456789abcdef\n  size: 3\n  path: x.csv\n")
    assert dvc_file_md5(p) == "0123456789abcdef0123456789abcdef"
    assert dvc_file_md5(tmp_path / "missing.dvc") is None


def test_dvc_lock_out_md5(tmp_path):
    lock = tmp_path / "dvc.lock"
    lock.write_text(
        "schema: '2.0'\nstages:\n  prepare:\n    cmd: x\n    outs:\n"
        "    - path: data/processed\n      md5: abc.dir\n      size: 1\n"
    )
    assert dvc_lock_out_md5("prepare", "data/processed", lock) == "abc.dir"
    assert dvc_lock_out_md5("prepare", "other", lock) is None
    assert dvc_lock_out_md5("prepare", "data/processed", tmp_path / "none.lock") is None


def test_git_info_has_expected_keys():
    assert set(git_info()) == {"git_commit", "git_branch", "git_dirty"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_fallback_when_server_unreachable():
    uri = f"http://127.0.0.1:{_free_port()}"  # nothing listens there
    assert resolve_tracking_uri(uri, "sqlite:///fallback.db", timeout=0.5) == (
        "sqlite:///fallback.db",
        True,
    )


def test_local_uri_is_kept():
    assert resolve_tracking_uri("sqlite:///a.db", "sqlite:///b.db") == ("sqlite:///a.db", False)
