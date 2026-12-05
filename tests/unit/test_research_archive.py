import shutil

import pytest

from tools.research_archive import inventory, pack, restore


@pytest.mark.skipif(shutil.which("zstd") is None, reason="archive CLI requires zstd")
def test_archive_restores_full_tree_and_refuses_bad_checksum(tmp_path):
    source = tmp_path / "run"
    source.mkdir()
    (source / "empty-directory").mkdir()
    (source / "report.json").write_bytes(b'{"result": 7}\n')
    package = tmp_path / "package"
    pack(source, package)

    destination = tmp_path / "restored"
    restore(package, destination)
    assert inventory(source) == inventory(destination)
    with pytest.raises(FileExistsError):
        restore(package, destination)

    with (package / "files.tar.zst").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="Archive SHA-256 mismatch"):
        restore(package, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
