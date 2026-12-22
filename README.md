# Reference-Driven Video Ad Automation

A system that turns a brand's raw footage into short video ads for social media (15–20 s, vertical 9:16 by
default, with 4:5, 1:1 and 16:9 cut-downs).
It analyses every clip, scores it with fixed, published rules, plans a storyboard against a brief, renders the
video with FFmpeg and hands a human a reviewable draft with an edit report that explains every decision.

This is a capstone project for MIS492 at Boğaziçi University, built as Design Science Research. The final
report describes the research questions, the scoring model and the evaluation design; this repository is the
artefact.

## How decisions are made

The model observes and the code decides. A multimodal model never scores a clip and never decides where it goes.
It answers fixed observation questions about each clip, such as "is the product visible in the first frame?" or
"is there camera shake?", and picks a fixed answer (yes/no or three levels) with a short rationale and a
timestamp. Everything that turns those answers into a score or a cut is deterministic, unit-tested Python:

- feature scores and role scores follow the report's tables (T3.3, T3.4);
- planning keeps the top five candidates per slot by code; the model only chooses among them and must explain
  why (T3.5);
- every model reply is validated against a JSON schema and sent back at most twice for correction.

Every threshold, weight and limit lives in `config/settings/*.json`, and every entry has a `source`. About one
entry in ten cites the literature review and two in ten follow a platform practice. The rest are marked
`design decision`: values chosen while building the system on real footage. No threshold is written into the code.

## What it does

```mermaid
flowchart LR
    B[1.0 Brief] --> P[2.0 Preprocess<br/>proxy, shots, speech]
    P --> A[3.0 Analyse & score<br/>model answers, code scores]
    R[7.0 References<br/>reference ads → profile] --> B
    A --> PL[4.0 Plan<br/>storyboard, script, audio]
    PL -->|human approves| RE[5.0 Render<br/>FFmpeg + QA]
    RE --> H[Human review<br/>video + edit report]
    H -->|revisions| PL
```

1. **Brief.** The user describes the product, audience, goal, length and language, and can attach a brand kit.
2. **Preprocess.** Uploaded footage gets a proxy, shot detection (PySceneDetect), speech transcription
   (faster-whisper) and measured signals (motion, sharpness, loudness). Media is analysed only after the user
   confirms they have the rights to it.
3. **Analyse and score.** Keyframes go to the model with the indicator questions. Code turns the answers into
   feature and role scores (hook, product, demo, proof, closing…), so the clip library shows each score with
   the answers and timestamps behind it.
4. **Plan.** A storyboard is built from a template that fits the goal. The model selects among the
   code-filtered candidates and writes on-screen text and an optional voiceover script. The plan passes rule
   checks before the user can approve it, and every edit by the user is logged.
5. **Render.** FFmpeg assembles the approved plan: reframing to 9:16, colour, text styles, subtitles, end card,
   voiceover, music and sound effects. An automatic QA pass measures the rendered file (black frames,
   loudness, text legibility and timing, cut rhythm) and the result ships with an edit report: slot → clip →
   in/out points → scores → sources.

Reference ads (step 7.0) are added manually from official ad-library links and analysed with the same
questions to suggest a profile for new briefs. Competitor media is used only for internal analysis and never
appears in an output.

## Architecture

| Service | Stack |
|---|---|
| `web` | Next.js (TypeScript) panel |
| `api` | FastAPI (Python 3.12), SQLAlchemy, Alembic |
| `worker` | RQ workers: FFmpeg, PySceneDetect, faster-whisper, librosa, model calls |
| `postgres` | PostgreSQL 16 |
| `redis` | job queue |

Model access goes through a provider-agnostic `LLMProvider` interface (Gemini, GLM and Claude adapters). Which
provider and pinned model version handle which task is configured in `config/settings/llm.json`. Voiceover and
generated music go through fal.ai.

Backend modules are named after the processes in the level-1 data-flow diagram:

| Module | DFD process |
|---|---|
| `p1_brief` | 1.0 Create brief |
| `p2_preprocess` | 2.0 Preprocess media |
| `p3_analysis` | 3.0 Analyse and score clips |
| `p4_planning` | 4.0 Prepare content and audio plan |
| `p5_render` | 5.0 Produce video |
| `p7_references` | 7.0 Collect references and extract profile |
| `p8_visual` | 8.0 Generate visual (partial) |
| `p6_publish`, `p9_feedback` | 6.0 and 9.0, not implemented (see Limitations) |

The database follows the ERD in the report entity by entity (`backend/app/models/entities.py`; `USER` becomes
`app_user` because `user` is reserved in PostgreSQL). Evaluation records live in a separate schema.

## Codes used in the source

Comments, settings texts and the panel point back to the project report with short codes.

| Code | Meaning |
|---|---|
| `R1`–`R10` | Requirements of the report: brief and upload (R1), clip observation (R2), scoring in code (R3), references and profiles (R4), planning and plan checks (R5), storyboard approval and change log (R6), rendering (R7), traceability (R8), ethical and legal rules (R9), time saved (R10) |
| `UC01`–`UC30` | Use cases of the use-case diagram, for example UC04 analyse and score clips, UC10 approve storyboard, UC13 review final video and edit report |
| `T3.3`, `T3.4`, `T3.5` | Report tables: feature scores, role scores, planning criteria and plan checks |
| `DFD 1.0`–`9.0`, `D1`–`D9` | Processes and data stores of the level-1 data-flow diagram |
| `RQ1`, `RQ2` | The two research questions (see Evaluation) |
| `report §3.x` | A section of the report |
| `PQ-1`–`PQ-18` | Picture and edit checks that QA runs on a rendered video |
| `N-1`–`N-13` | Naturalness checks on narration, music, sound effects and comprehension |
| `EC-1`, `R9-EC` | End-card layout check, and end-card copy against the verified facts |

<details>
<summary>The QA checks one by one</summary>

| Check | What it measures |
|---|---|
| PQ-1 | The opening frame is crisp and lit, and the hook moves |
| PQ-2 | The hook text is visible and uses an angle, not a definition |
| PQ-3 | The hook headline stays fully opaque for its reading time |
| PQ-4 | Setup, turn, payoff and call to action appear in order, with one message |
| PQ-5 | Every headline stays fully opaque for its reading time |
| PQ-6 | The climax has a zoom or impact, on the beat, with sound |
| PQ-7 | Cuts fall on the beat, no long still stretch, the payoff lands on an accent |
| PQ-8 | The closing shot peaks late and does not end still |
| PQ-9 | One fixed picture area, designed bands, text clear of on-screen interface |
| PQ-10 | The end card shows the name, one benefit, a large call to action and the platform |
| PQ-11 | Loudness, music onset and tail, sound effects, spoken call to action |
| PQ-12 | A mix of wide and close-up slots, with no upscaled close-up |
| PQ-13 | No dark or blurry slot, bounded text coverage, room between headlines |
| PQ-14 | All ads of a set are built on the same code and settings versions |
| PQ-15 | Colour cast and exposure stay consistent across cuts |
| PQ-16 | No visible border left by stabilisation |
| PQ-17 | The ads of one set differ in footage, copy, openings and music |
| PQ-18 | No footage clip contains screen-recording artefacts |
| N-1 | Narration is continuous and covers the body without long pauses |
| N-2 | The speaking rate in syllables per second stays within limits |
| N-3 | The voice does not enter at the same offset after every cut |
| N-4 | The voiceover uses a native voice for the language |
| N-5 | The pitch range of the sentences is wide enough |
| N-6 | A steady music bed, one drop-out before the peak, a hit ending |
| N-7 | Sound effects are frequent enough, evenly spread and audible |
| N-8 | Enough slots carry an edit treatment, a text entry or a transition |
| N-9 | One font and entry animation, short headlines, text timed to its spoken word |
| N-10 | Product state never steps back between slots; the offer is on the end card |
| N-11 | A listening review of the finished audio by the model |
| N-12 | The release gate: a failed or unmeasured critical check blocks delivery |
| N-13 | A first-time viewer understands the product, its category and the brand |
| EC-1 | End-card elements sit inside the safe zone; call to action and chips are readable |
| R9-EC | The end-card copy claims no more than the verified facts |

Most of these are recommendations: `config/settings/qa.json` names them under `advisory`. The others block
delivery when they fail or cannot be measured.

</details>

## Repository layout

```
backend/app/        API, workers and the pipeline modules above
backend/tests/      unit, golden and end-to-end tests
backend/migrations/ Alembic migrations
config/settings/    rules, thresholds and weights, each with a source
config/instructions/ versioned model instructions
config/assets/fonts/ open-licence fonts used in renders (licences next to the files)
web/                Next.js panel
scripts/            .env setup and API key checks
```

## Running it

Requirements: Docker with Compose v2.24 or later, and Python 3 on the host for the setup script. The images take
about 4 GB of disk, and host ports 3000, 8000 and 5433 must be free. The ports are bound to 127.0.0.1, so the panel
and the API are reachable only from the same machine.

```bash
python scripts/setup_env.py     # creates .env with generated local secrets
docker compose up -d --build
```

- Panel: http://localhost:3000. Sign in with `ADMIN_EMAIL` and `ADMIN_PASSWORD` from `.env`. The panel's
  interface is in Turkish; ads are produced in English or Turkish, as the brief sets.
- API: http://localhost:8000/api/health. Postgres is exposed on host port 5433.
- The first build takes several minutes. The first transcription downloads the speech model (faster-whisper) into
  `storage/.cache`, so that job runs longer once.
- `storage/` and the database start empty; everything the system makes is written there and stays on this machine.

A first ad, in the panel:

1. *Projeler* → *Yeni proje*: create a project.
2. Add your own footage to the project and confirm that you hold the rights to it. Media is not analysed until
   its rights are confirmed. Browser uploads have a size limit; copy larger video files into `data/inbox` and
   import them from there.
3. Run the analysis. The model answers the fixed observation questions and the code scores every clip.
4. Write a brief: product, audience, objective, format and length.
5. Create a plan from a template. Review the storyboard and change slots if needed.
6. Click render. The missing voiceover and music are produced, the storyboard is approved and the video is
   rendered, in that order. Each render comes with an edit report.

To stop the stack, run `docker compose down`. `docker compose down -v` also deletes the database volume; the
files under `storage/` remain until you remove them.

The panel, the database and the tests run without any API key. Model features need keys in `.env`:

| Key | Enables |
|---|---|
| `GEMINI_API_KEY` | clip analysis, planning, frame and final-video review (every task in the default routing) |
| `ANTHROPIC_API_KEY`, `GLM_API_KEY` | optional providers; `config/settings/llm.json` sets the order per task |
| `FAL_KEY` | voiceover and generated music |
| `ELEVENLABS_API_KEY`, `FREESOUND_API_KEY`, `OPENVERSE_*` | direct voiceover, sound-effect and music libraries |
| `REDDIT_*`, `X_BEARER_TOKEN`, `META_ADLIB_ACCESS_TOKEN` | live reference collection through the official APIs |

Nothing fails at start-up without a key. A job that needs a missing key stops and says which key, and
the panel's *AI modelleri* page (`/settings/models`) shows which providers have a key and checks that it is
valid. Run `python scripts/setup_env.py` again at any time to see which features your `.env` enables.
Model calls are paid: analysis spend is capped per media file (`llm.json → media_cost_cap`) and voice and music
spend per plan (`audio.json`).

## Tests

```bash
docker compose exec api sh -c "cd /app/backend && python -m pytest && ruff check ."
cd web && npm run typecheck && npm test
```

The backend tests run against a separate test database created by the Postgres init script. Tests that call a
real model are opt-in (`RUN_LIVE_LLM=1`, marker `live_llm`). The scoring rules have golden tests that reproduce
the worked examples in the report.

## Evaluation

The report asks two questions:

- **RQ1:** how well do the model's observations agree with a consensus of two human coders? (Cohen's κ per
  indicator)
- **RQ2:** are the system's drafts non-inferior to manual edits made from the same brief, and how much time do
  they save? (blind ratings, ICC, non-inferiority test)

The panel includes the full tooling: sampling with a recorded seed, coder links with consent, a consensus
screen, blind rating sessions and result tables with bootstrap confidence intervals (`backend/app/evaluation`).
Results are reported in the final report, not in this repository.

## Limitations

- **No publishing.** Creating ads on Meta, measuring their performance and diagnosing winners (DFD 6.0 and
  9.0) are designed but not built. The system stops at an approved video. By design it would never activate an
  ad on its own.
- **Reference collection is manual.** Collectors for the official Reddit, X and Meta Ad Library APIs exist and
  are tested against sample API responses, but live access was not available. References and own-ad metrics are
  added by hand or by CSV.
- **Audio is generated, footage is not.** Voiceover and music can be generated; the picture is always the
  user's own footage.
- Quality-gate thresholds for the extensions (voiceover, music, on-screen text) were adjusted while building
  them on real footage. The core scoring thresholds from the report (T3.3–T3.5) were not.
- It runs on one machine with Docker Compose and was not built for multiple tenants or heavy load.

## Fonts and third-party material

Fonts in `config/assets/fonts` are under the SIL Open Font License 1.1 or Apache 2.0; each licence sits next
to its font. The repository holds no footage, generated media, project data or competitor content; it starts empty.

## License

The code is released under the [MIT License](LICENSE). The fonts keep their own licences.
