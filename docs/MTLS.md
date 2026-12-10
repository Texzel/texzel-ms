# Encrypted link to the stack (mutual TLS)

By default llama-swap answers plain HTTP on port 8090 to the whole LAN, with no login. This guide puts a Caddy container in front of
it. The container accepts only TLS 1.3, and only a caller that shows a certificate from your own small certificate authority (CA).
Then llama-swap moves to `127.0.0.1:8090`. Mutual TLS (mTLS) means both sides show a certificate: the server proves it is your stack,
and the caller proves it may use it.

In the examples, `10.0.0.5` is the address of the stack machine and `user` is your login there. Replace both.

## What is where

| Item | Place |
| --- | --- |
| The CA, its key, and every issued key | your workstation, `~/.local/share/texzel-box-ca/` (folder mode 700, keys mode 600, outside every repository; `TEXZEL_BOX_CA_DIR` moves it) |
| The server files (`server.pem`, `server.key`, `ca.pem`) | the stack machine, for example `~/.config/texzel-box-mtls/` (mode 700, keys mode 600) |
| Caddy front | `services/mtls-front/` (`compose.yml`, `Caddyfile`), container `mtls-front`, host network, port 8443 |
| A caller's files | `clients/<name>/` in the CA folder: `ca.pem`, `client.pem`, `client.key` |

The CA is only for this hop. Keep `ca.key` on the workstation. Never copy it to the stack machine.

## Make the certificates and check them (offline)

```
python3 scripts/mtls-ca.py init
python3 scripts/mtls-ca.py server --name box --san 10.0.0.5
python3 scripts/mtls-ca.py client texzel-server
python3 scripts/mtls-ca.py client laptop
python3 scripts/mtls-check.py dry-run --san 10.0.0.5
```

`server` always adds `127.0.0.1`. `dry-run` checks the files and their modes, the chain, the names, the expiry, the Caddyfile and the
compose file, runs `caddy validate` when the image is pulled, and does a real handshake on 127.0.0.1 (no certificate must fail, a good
certificate must pass). The CA lasts 10 years; server and client certificates last 1 year. `--force` makes them again.

## Switch over

Keep the old port open until the new path works.

1. Copy `server/server.pem`, `server/server.key` and `server/ca.pem` from the CA folder to the stack machine (mode 600).
2. Start the front: `cd services/mtls-front && MTLS_DIR=$HOME/.config/texzel-box-mtls docker compose up -d`.
3. Open port 8443 to the callers only, for example `sudo ufw allow from 10.0.0.0/24 to any port 8443 proto tcp`. Add
   `172.16.0.0/12` when callers run in Docker containers on the same machine.
4. Test the new path from the workstation:
   ```
   python3 scripts/mtls-check.py verify --url https://10.0.0.5:8443 \
     --ca ~/.local/share/texzel-box-ca/clients/laptop/ca.pem \
     --cert ~/.local/share/texzel-box-ca/clients/laptop/client.pem \
     --key ~/.local/share/texzel-box-ca/clients/laptop/client.key
   ```
5. Point each caller at `https://10.0.0.5:8443` with its three files. For Texzel's `config.yaml`, give each endpoint
   `tls: {ca: ..., cert: ..., key: ...}` and remove its `plain_http_lan` line.
6. Move llama-swap to loopback: in your overlay or `stack.local.toml`, set `listen = "127.0.0.1"` and `lan = false` under
   `[services.llama-swap]`, then `bin/stack install && bin/stack restart llama-swap --wait 600`.
7. Close the old port: delete the `ufw` rules for 8090.
8. Check the result:
   ```
   python3 scripts/mtls-check.py verify --url https://10.0.0.5:8443 --ca ... --cert ... --key ... \
     --plain http://10.0.0.5:8090 --ssh user@10.0.0.5
   ```
   A call with no certificate must get a TLS error, a call with the certificate must answer `/health`, plain 8090 must be closed, and
   `ss -ltn` on the machine must show 8090 on 127.0.0.1 only.

## Roll back

Do these in order: open 8090 again; set `listen = "0.0.0.0"` and `lan = true` and run `bin/stack install` and
`bin/stack restart llama-swap --wait 600`; point the callers back at `http://10.0.0.5:8090`; stop the front with
`docker compose down` in `services/mtls-front`. The certificates can stay.

## Why not the other options

* WireGuard also works, but it needs root or `NET_ADMIN`, and it proves the machine, not the service.
* A firewall alone is not enough: anything on an allowed address passes it.
