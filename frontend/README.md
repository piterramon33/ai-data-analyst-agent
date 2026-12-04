# Frontend

Next.js (App Router), TypeScript and Tailwind. See the [main README](../README.md) for the whole app.

```bash
npm install
npm run dev          # http://localhost:3000, expects the API at http://localhost:8000
npx tsc --noEmit
npm run build        # standalone server in .next/standalone (used by the Docker image)
```

`NEXT_PUBLIC_API_URL` sets where the browser reaches the API. It is read at build time.

| Path | What it is |
|---|---|
| `app/page.tsx` | The workspace: data panel, conversation, result tabs |
| `components/SourcePanel.tsx` | Data sources, upload, database connection and schema browser |
| `components/Conversation.tsx` | Questions, the live agent trace and answers |
| `components/ResultPanel.tsx` | Answer, SQL, Python, Table and Chart tabs |
| `components/PlotlyChart.tsx` | Plotly, loaded in the browser on first use |
| `lib/api.ts` | Typed REST client and the SSE reader (`fetch`, since the stream is a POST) |
| `lib/turns.ts` | Turns the agent's event stream into the state the UI renders |
