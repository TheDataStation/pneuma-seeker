# Pneuma-Seeker UI

A web chat interface for Pneuma-Seeker: ask questions about your datasets, see the information needs Pneuma-Seeker identified, the tables it prepared and the script that answers the question, and manage datasets and users.

## Running

The UI talks to a running Pneuma-Seeker server. Start it from the repository root with `proc/seeker.sh server`, or with `python -m pneuma_seeker.server.app`.

Then, from this folder:

```bash
npm install
npm run dev
```

and open http://localhost:3000. The first account you sign up with becomes the admin.

The UI expects the server at http://localhost:8770. If it runs elsewhere, set `NEXT_PUBLIC_PNEUMA_API_BASE` before starting the UI, for example:

```bash
NEXT_PUBLIC_PNEUMA_API_BASE=http://my-host:8770 npm run dev
```

## Checks

```bash
npm run build
npm run lint
npm test
```
