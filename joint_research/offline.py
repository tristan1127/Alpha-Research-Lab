"""Fail closed on network use in the owner CLI, before importing dependencies."""
import os
import sys
import tempfile


def enforce():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled",
                      DO_NOT_TRACK="1", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "alpha-research-matplotlib"))

    def audit(event, args):
        if event in {"socket.connect", "socket.bind", "socket.sendto", "socket.getaddrinfo",
                     "socket.gethostbyname", "socket.gethostbyaddr"}:
            raise RuntimeError(f"Offline research forbids {event}")
        if event in {"os.system", "os.posix_spawn", "os.spawn", "os.exec"}:
            raise RuntimeError(f"Offline research forbids child execution: {event}")
        if event == "subprocess.Popen":
            # Only the local provenance query is needed; no child downloaders.
            command = args[1]
            if not isinstance(command, (list, tuple)) or list(command) != ["git", "rev-parse", "HEAD"]:
                # Optional local font discovery already handles OSError and can
                # use bundled fonts; a missing cache must not require a child.
                raise PermissionError("Offline research forbids this subprocess")

    sys.addaudithook(audit)
