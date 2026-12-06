# Optional CPU-only Docker deployment

Docker Engine 28+ with Compose v2, or a current Docker Desktop installation, is required. This is an optional headless synthetic-demo route; native file pickers and private data/provider workflows are outside the container's acceptance scope. See [actual validation results](../docs/RELEASE_V1.0.1.md).

From the extracted project root:

```sh
docker compose -f deploy/compose.yaml up --build
```

Open **http://127.0.0.1:8765**. If that port is occupied, prefix the command with `ARL_PORT=8766` and use port 8766. Stop with Ctrl+C, then:

```sh
docker compose -f deploy/compose.yaml down
```

The host port is explicitly bound to `127.0.0.1`. The app listens on the container's interface because Docker forwards traffic; the ordinary `start.sh` launcher remains loopback-only. Keep the supplied host binding and do not publish this unauthenticated local console on a LAN or the internet. [Docker port-publishing reference](https://docs.docker.com/engine/network/port-publishing/)

The image pins the Python 3.11.18 base digest and installs the same hash-locked CPU dependencies. `.dockerignore` allows only application source, static assets, locks and licensing; `.git`, `.venv`, account settings, data, checkpoints and experiment outputs do not enter the build context. The process runs as an unprivileged user with dropped capabilities. Compose uses Docker’s ordinary bridge network with loopback-only host publication. This does not disable outbound networking. The accepted synthetic workflow makes no external data/provider requests; it also passes in a separate `--network none` container. Building the image downloads public packages.

The named `synthetic-runs` volume persists synthetic results across container recreation. `down` preserves it; do not add `--volumes` unless you intend to discard those results. Other container-local settings/logs are ephemeral. No host data directory or Docker socket is mounted. Older source versions may reject resume; keep the volume and let the versioned demo path create a new run.
