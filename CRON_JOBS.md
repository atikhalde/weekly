# Cron jobs — what they are and how to set them up

## What a cron job is

A **cron job** is just "run this thing at this time, automatically, forever."
The name is old Unix jargon; the idea is a kitchen timer that never forgets.

Your scanner is a set of Python scripts. Something has to *press the button* at
15:20 every weekday. That something is a scheduler. You have two available:

| | who runs it | reliability |
|---|---|---|
| **GitHub `schedule:`** | GitHub, inside the repo | **best-effort** — runs late or skips entirely under load |
| **cron-job.org** | a third-party website | fires on time, every time |

GitHub's own docs call `schedule:` best-effort. In practice it queues your job
behind everyone else's when the platform is busy. That is not a bug you can
fix — it is what the free tier is.

**cron-job.org** is a free website that does one thing: at a time you choose,
it sends an HTTP request to a URL you choose. GitHub exposes a URL that means
"start this workflow now." Wire the two together and your job starts on time.

---

## Why this matters (03-Aug-2026, measured)

| workflow | what GitHub's scheduler did |
|---|---|
| `btst.yml` | ran **15:48** — 28 min late, *after* the 15:30 close |
| `report.yml` | **never ran** |
| `ab.yml` | **never ran** |

The BTST scan has a **ten-minute entry window** (15:20 → 15:30). Late is not
"degraded", it is worthless — you cannot buy at a close that already happened.

`scan.yml` was already on cron-job.org and fired fine all day. That is the
proof this works.

---

## CORRECTION to the previous version of this file

The last revision told you to create a **new classic PAT with `repo` scope**
and use the `repository_dispatch` endpoint. **Ignore that.** It works, but it
is the harder path and it needs a second, broader token.

All three workflows also accept **`workflow_dispatch`** — the exact same
mechanism your working `scan.yml` job already uses. So:

> **Use the token you already have. Copy your existing scan job three times
> and change two fields.**

No new token, no new permissions, no new payload format.

*(Why the difference: the `workflow_dispatch` API needs a fine-grained token
with **Actions: read and write**, which is what you already made. The
`repository_dispatch` API needs **Contents: write** instead — a different
permission and, for a classic token, a much broader one. Same result, more
work. The workflows accept both, so use the easy one.)*

---

## Setup — three jobs, ~5 minutes total

Go to <https://console.cron-job.org/jobs>. For each row below: open your
existing **`NSE 5m breakout scan`** job → **Clone**, then change only the
**Title**, **URL** and **Schedule**.

| # | Title | URL (append to `https://api.github.com/repos/atikhalde/weekly/actions/workflows/`) | Time IST |
|---|---|---|---|
| 1 | BTST 15:20 scan | `btst.yml/dispatches` | **15:18** |
| 2 | Paper trading report | `report.yml/dispatches` | **16:00** |
| 3 | A/B paper ledger | `ab.yml/dispatches` | **16:15** |

Everything else stays **identical to the scan job**:

- **Method** `POST`
- **Headers**
  ```
  Accept: application/vnd.github+json
  Authorization: Bearer github_pat_YOUR_EXISTING_TOKEN
  X-GitHub-Api-Version: 2022-11-28
  Content-Type: application/json
  ```
- **Body** `{"ref":"main"}`
- **Schedule** → set timezone **Asia/Kolkata** first, then Days of week =
  **Mon–Fri**, Hours/Minutes per the table, Days of month = Every, Months = Every
- **Notifications** → enable *on failure* (a dead token then emails you instead
  of failing silently)

Save → **TEST RUN** → expect **HTTP 204** (success, empty body). Then check the
repo's **Actions** tab to confirm the run appeared.

### 4. (New) Precision OB tap — every 5 minutes, market hours

`ob_tap.yml` is **stage 2** behind the intraday scan: it keeps the waiting list
of names `scan.py` flagged as weekly breakouts, and watches each one for a tap of
the precision order block from `precision.txt`. When price touches the pre-order
entry it sends `🟠 TAP 1 — SYMBOL`; when a new order block forms it sends
`🎯 PRECISION OB — SYMBOL`. See README → *Stage 2 — precision order-block taps*.

It is a 5-minute intraday job, so its relationship with GitHub's scheduler is the
same as `scan.yml`'s: a skipped slot does not *lose* the tap (the session low is
still in the next quote), but it delays the alert — and a delayed intrabar alert
is worth less than a prompt one.

| # | Title | URL (append to `https://api.github.com/repos/atikhalde/weekly/actions/workflows/`) | Schedule |
|---|---|---|---|
| 4 | NSE 5m precision OB tap | `ob_tap.yml/dispatches` | **every 5 min, 09:15–15:30, Mon–Fri** |

Everything else identical to your existing scan job (POST, same headers,
`{"ref":"main"}`). A dispatch does **not** imply `--force`: `ob_tap_scan.py`
applies the same market-hours gate it applies to cron, so an outside trigger
behaves exactly like the slot it is replacing.

Three notes:

- Your working 5-minute scan job already proves the free tier can do this, so
  job 4 is one more clone of the same thing, not a new kind of job. If you would
  rather not add it, `ob_tap.yml` also carries a GitHub `schedule:` and will run
  — late or skipped on busy days, like everything else on that scheduler.
- The **first run of the session is the expensive one**: a daily-history call per
  waiting symbol (~370 names after the backfill), capped by
  `ob_precision.max_refresh_per_run` and rolled over the following runs. Every
  later run is one bulk quote for the whole list.
- The very first run ever seeds the waiting list from all six weeks `state.json`
  still holds. Historical order blocks are **not** dumped into the chat — only
  closed-bar events from the last `event_lookback_days` (5) are alertable.
- **No extra job for the daily list.** `ob_tap_scan.py` also sends the whole
  waiting list twice a session — a pre-open plan at 09:10 IST and a post-close
  recap from 15:35 — and both ride this same 5-minute cron (03:40 UTC *is*
  09:10 IST). The pre-open one makes no API calls at all. See README →
  *The daily waiting-list digest*.
- A **total data outage** — two or more history refreshes due and every one of
  them failing — exits `3`, so the workflow's failure notice reaches Telegram
  once (at most once a day; see README → *Failure behaviour*). A single broken
  symbol never trips it: that run stays green and logs a warning.

### 5. (New) Precision OB entry — 15:12 IST and 16:10 IST

`precision_ob_entry.yml` is the *entry* alert for the precision OB strategy.
`ob_tap.yml` (job 4) tells you the order block exists; this job tells you what
the rule does with it — buy the OB candle's close, sell limit at the highest
high printed between the breakout and that candle, stop at the 26W level,
90-session time stop. `PRECISION_OB_ENTRY.md` is the full write-up.

| # | Title | URL (append to `https://api.github.com/repos/atikhalde/weekly/actions/workflows/`) | Schedule |
|---|---|---|---|
| 5a | NSE precision OB entry — intraday | `precision_ob_entry.yml/dispatches` | **15:12 IST** (entry B is still fillable) |
| 5b | NSE precision OB entry — postclose | `precision_ob_entry.yml/dispatches` | **16:10 IST** |

Everything else identical to your existing scan job (POST, same headers,
`{"ref":"main"}`). A plain body is enough on both jobs. The workflow resolves the
pass in this order:

1. **An explicit `mode` input always wins** — the `workflow_dispatch` body may
   carry `{"inputs":{"mode":"intraday"}}` (or `"postclose"`, `"explain"`,
   `"digest"`).
2. **A scheduled run uses the slot that fired it.** GitHub supplies the cron
   expression in `github.event.schedule`, so `44 9 * * 1-5` means intraday and
   `40 10 * * 1-5` means postclose regardless of when the runner actually picks
   it up. This matters: GitHub's scheduler delayed all three of this workflow's
   scheduled runs by roughly seven hours (they fired at 16:56Z, 17:32Z and
   17:35Z), and when the pass was inferred from the *current* UTC hour the
   09:44Z intraday slot crossed the 10:00Z boundary and silently ran as
   postclose — every single time.
3. **Otherwise it goes by the IST clock, not UTC**: intraday between **09:15 and
   15:30 IST**, postclose outside it. So 15:12 IST takes the intraday branch,
   and an overnight ping no longer spends a bulk quote on a closed market.

Two notes:

- The **intraday slot is the one that matters for acting**: entry A is the OB
  candle's close, which is already history when the rule can be evaluated, so
  the fillable price is entry B — the displacement bar's close — and it stops
  being fillable at 15:30 IST. If a derived intraday slot lands after the close,
  the workflow now **falls back to postclose** rather than quoting a bar that can
  no longer be traded; it says so in the log.
- The job is cheap: the postclose pass makes **no market-data call** unless a
  rule event actually fires, then one daily-history fetch for that symbol. A
  cycle already settled is short-circuited on the cycle index, so a name whose
  state birth and bar birth disagree (ARFIN) does not re-fetch on every run. The
  5-minute scanner stays the only heavy consumer.

### 6. (New) Pullback 2–3 Candle Entry (V2 Alert) — 15:16 IST and 16:15 IST

`pullback_entry_alert.yml` is the Stage-2 execution & Chandelier runner alert for
the V2 Precision 2–3 Candle Pullback Turn model (`PULLBACK_2_3_STUDY.md`). It
watches fresh 26W momentum breakouts recorded in `state.json` for a green
buyer-rejection turn strictly on Candle `+2` or `+3`, and tracks open positions
through Tranche-1 (`35% @ +1.40R`), runner stop raise (`-0.50R`), Chandelier
lock (`High - 3.8×ATR14` after `+2.0R`), and final exit.

| # | Title | URL (append to `https://api.github.com/repos/atikhalde/weekly/actions/workflows/`) | Schedule |
|---|---|---|---|
| 6a | NSE V2 pullback entry — intraday | `pullback_entry_alert.yml/dispatches` | **15:16 IST** (pre-close forming heads-up) |
| 6b | NSE V2 pullback entry — postclose | `pullback_entry_alert.yml/dispatches` | **16:15 IST** (confirmed EOD entry + TP1/runner/exit alerts) |

Runs `intraday` during `09:15–15:30 IST` and `postclose` outside market hours
when `inputs.mode` is blank or `"auto"`; an explicit `intraday` trigger outside
`09:15–15:35 IST` (or on an NSE holiday) safely skips stale quotes unless
`force: true` is passed. With `stage1_discover: true` (default), it also
silently discovers each day's fresh Stage-1 `26W` breakouts directly from
`weekly_snapshot.csv` + 5m bars (`strategy.replay_week`) into
`pullback_entry_state.json` — so `Intraday Scan (5m)` (`scan.yml`) can stay
disabled with **zero raw breakout Telegram noise** and no second cron job.

### Why 15:18 and not 15:20

The request is instant, but the GitHub runner needs ~45–60 s to boot and
install dependencies before `btst.py` starts. Firing at 15:18 puts the actual
scan at roughly 15:19–15:20, inside the window.

---

## Troubleshooting

| Response | Meaning |
|---|---|
| **204** | success — this is what you want |
| 401 | token wrong or **expired** (they expire — diarise renewal) |
| 403 | token missing **Actions: read and write** |
| 404 | wrong repo or filename, or the token can't see the repo |
| 422 | branch is not `main` |

A 404 on `btst.yml/dispatches` most likely means **the file isn't in the repo
yet** — which is still true as of now. Upload `UPDATE.zip` first, or this job
cannot work.

---

## Do the GitHub crons need removing?

**Mostly no — leave them.** They stay as a fallback for when cron-job.org
itself has an outage. They cannot cause double-runs:

- `concurrency:` groups in each workflow prevent overlapping runs
- `state.json` de-duplicates alerts
- the BTST picks file de-duplicates on `(date, symbol)`
- `ob_precision_state.json` de-duplicates precision-OB alerts on
  `(symbol, zone, kind, tap number)` — and `ob_tap_scan.py` treats `state.json`
  as **read-only**, so the two 5-minute jobs can never fight over it

### The one exception — `btst.yml` (22-Dec-2026)

The BTST schedule was **removed**, and this is the one job where "leave the
GitHub cron as a fallback" is wrong. The ten-minute entry window makes a late
run worthless, and GitHub's scheduler is not a few minutes late — it is *hours*
late, every day:

| date | scheduled (UTC) | actually fired | IST |
|---|---|---|---|
| 16-Dec | 09:40 / 09:45 | 19:38 / 19:39 | 01:08 / 01:09 |
| 17-Dec | 09:40 / 09:45 | 16:02 / 16:05 | 21:32 / 21:35 |
| 18-Dec | 09:40 / 09:45 | 15:56 / 15:57 | 21:26 / 21:27 |
| 21-Dec | 09:40 / 09:45 | 19:25 / 19:29 | 00:55 / 00:59 |
| 22-Dec | 09:40 / 09:45 | 17:13 / 17:15 | **22:43 / 22:45** |

So on 22-Dec the fallback fired twice after the close and sent two
`⛔ TOO LATE` messages. A fallback that can only ever produce an unfillable
alert buys nothing, so `schedule:` is gone from `btst.yml`. The on-time trigger
is the cron-job.org `workflow_dispatch` (observed 15:15 / 15:20 / 15:24 IST),
and a first-step IST time gate now skips any run landing after 16:30 IST that
is not an explicit `--after-close` review — so no trigger can send a TOO LATE
alert again.

---

## What still runs on GitHub's scheduler only

| workflow | IST | why it's fine |
|---|---|---|
| `snapshot.yml` | Mon 08:15, Sun 18:00 | only has to finish before Monday's open |
| `healthcheck.yml` | 08:30 | it *is* the thing that reports failures |
| `watchlist.yml` | 08:45 | pre-market list; minutes don't matter |
| `tests.yml` | on push | not time-based |

---

## The safety net (BUG 55)

Even if a schedule slips again, `btst.py` will no longer lie about it:

- **after 15:30** → `⛔ TOO LATE`, picks marked `MISSED`, `tradeable=0` in the
  picks file, and Model E skips them so the paper ledger can't book a fill that
  was never possible
- **before 15:00** → `⏳ PROVISIONAL` (tier precision is ~70% that early vs 82%
  at 15:20)

The alert still sends and picks are still written — suppressing them would hide
the outage, which is the mistake BUG 49 was about. You will *see* the problem
at the top of the message instead of acting on an unfillable price.

Since 22-Dec-2026 that safety net only applies to a *same-session* slip. The
workflow's first step skips the scan entirely when the IST clock is past
16:30 and the run is not an explicit `--after-close` review, so a trigger that
fires hours late (the removed GitHub schedule, a queued dispatch) produces no
message at all rather than a TOO LATE one.
