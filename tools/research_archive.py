"""Pack finished runs and restore them into a new directory with SHA-256 checks."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import stat
import subprocess
import tarfile


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory(root):
    records = {}
    for path in sorted(root.rglob("*")):
        mode = path.lstat().st_mode
        if stat.S_ISREG(mode):
            records[path.relative_to(root).as_posix()] = sha256(path)
        elif stat.S_ISDIR(mode):
            records[path.relative_to(root).as_posix()] = None
        else:
            raise ValueError(f"Expected a regular file or directory: {path}")
    return records


def pack(source, package):
    source = source.resolve(strict=True)
    if not source.is_dir() or package.resolve().is_relative_to(source):
        raise ValueError("The source must be a directory outside the package")
    files = inventory(source)
    package.mkdir(mode=0o700)
    archive = package / "files.tar.zst"
    try:
        with archive.open("wb") as output:
            with subprocess.Popen(["zstd", "-q", "-T2", "-6"], stdin=subprocess.PIPE, stdout=output) as job:
                with tarfile.open(fileobj=job.stdin, mode="w|", dereference=True) as tar:
                    for name in files:
                        tar.add(source / name, arcname=name, recursive=False)
                job.stdin.close()
                if job.wait():
                    raise ValueError("zstd compression failed")
        manifest = {"archive_sha256": sha256(archive), "files": files}
        (package / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(package)
        raise


def safe_member(info, destination):
    if not (info.isfile() or info.isdir()):
        raise ValueError(f"Unexpected member type: {info.name}")
    return tarfile.data_filter(info, destination).replace(mode=info.mode & 0o777)


def restore(package, destination):
    manifest = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    archive = package / "files.tar.zst"
    if sha256(archive) != manifest["archive_sha256"]:
        raise ValueError("Archive SHA-256 mismatch")
    destination.mkdir(mode=0o700)
    try:
        with subprocess.Popen(["zstd", "-qdc", "--", str(archive)], stdout=subprocess.PIPE) as job:
            with tarfile.open(fileobj=job.stdout, mode="r|") as tar:
                tar.extractall(destination, filter=safe_member)
            # Drain the compressor stream so zstd can verify its checksum and exit.
            while job.stdout.read(1024 * 1024):
                pass
            if job.wait():
                raise ValueError("zstd decompression failed")
        if inventory(destination) != manifest["files"]:
            raise ValueError("Restored tree does not match the manifest")
    except BaseException:
        shutil.rmtree(destination)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack_parser = commands.add_parser("pack", help="Archive a completed directory")
    pack_parser.add_argument("source", type=Path)
    pack_parser.add_argument("package", type=Path)
    restore_parser = commands.add_parser("restore", help="Verify and restore into a new directory")
    restore_parser.add_argument("package", type=Path)
    restore_parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.source, args.package)
    else:
        restore(args.package, args.destination)


if __name__ == "__main__":
    main()
