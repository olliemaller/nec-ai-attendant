<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/olliemaller/nec-ai-attendant/main/images/banner-dark.png">
    <img src="https://raw.githubusercontent.com/olliemaller/nec-ai-attendant/main/images/banner.png" alt="NEC AI phone attendant" width="100%">
  </picture>
</p>

# NEC AI phone attendant

[![CI](https://github.com/olliemaller/nec-ai-attendant/actions/workflows/ci.yml/badge.svg)](https://github.com/olliemaller/nec-ai-attendant/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/olliemaller/nec-ai-attendant)](https://github.com/olliemaller/nec-ai-attendant/releases)
[![Licence: PolyForm Noncommercial](https://img.shields.io/badge/licence-PolyForm%20Noncommercial-blue.svg)](LICENSE.md)

A local AI receptionist for a home NEC SL2100 phone system. Outside calls are forwarded to
Asterisk/FreePBX, which hands the audio to this service. It greets the caller, works out who
they want, puts them through to the right house phone or takes a message, and fires Home
Assistant events so you can announce calls on speakers or get a notification.

Everything runs on your own hardware. Speech-to-text (faster-whisper), the language model
(any OpenAI-compatible server, such as llama.cpp) and the voice (Kokoro) are local, and
the service never contacts the internet while it runs. The only network calls are the
"Check for updates" button in the dashboard and, if you add a share watchlist (`lookup_stocks`),
delayed share prices (only the ticker is sent).

- **Answers on the first ring** and keeps the waits short: it starts transcribing at the caller's
  first pause, speaks the first words of a reply while the rest is still being written, and
  answers "Can I speak to Alex?" without waiting for the model. It waits a little longer when the
  caller clearly hasn't finished ("my number is...").
- **Puts people through** only to house extensions in your directory, and asks unknown callers
  their name first.
- **Takes messages** with a callback number, stored in SQLite and sent to Home Assistant.
- **Reads them back by phone** to the household member they're for, once the checks have passed. They can ask for
  "older messages", "messages from yesterday" (or "from Monday", "from Monday to Wednesday") or "messages from
  Jordan", and say "mark that as heard", "mark the one from Jordan as heard" or "mark them all as heard". That is the
  same as marking it done in the dashboard, and only works for a message that was read out to the end. "Delete that"
  marks it as heard too: nothing is deleted by phone. Anything less clear marks nothing, and the caller is told so.
- **Quiet hours:** messages only overnight, except for numbers you always put through.
- **Call recording** through Asterisk MixMonitor, with automatic deletion after 90 days.
- **Ignores tones, TV and its own echo**, and can be interrupted mid-sentence.
- **Voice ID:** household members enrol by phone (six sentences); calling from outside, they repeat
  six random words, two at a time, straight away and must sound like themselves, by their own pass mark, and more like
  themselves than anyone else in the house. Hearing their messages and controlling the house need both
  the voice match and their keypad PIN on the same call (`voice_two_factor`, default `["house",
  "messages", "who_is_home"]`; an empty list gives the old rules: messages from an allowlisted number on
  the voice alone). On AVA calls, the right words in a voice that just misses can be confirmed with the
  PIN instead: that's enough to be recognised, leave a message or be put through, but for house control,
  messages or who's home (it says whether the house is empty) the caller is asked to try the words again.
  From an allowlisted number on AVA, the PIN is asked for first and the voice check follows. Failed voice checks and PINs, lockouts, PIN-only
  passes and house control from outside phones are sent as security events (dashboard WebSocket and Home
  Assistant, caller number masked), so an automation can send a phone notification. A
  mobile sounds different from a house phone, so each person can also enrol from an outside phone
  (the voice set-up line below) and the closest of their voiceprints counts.
- **Defences against cloned voices (0.12):** a good AI clone of someone can score close to their real
  voice, and phone-quality audio defeats clone detectors. So:
  - **Phone approval, like a bank app.** With `approval_notify` set for a person, anything in
    `voice_two_factor` from an outside phone (house control, messages and who's home by default) also
    needs a tap on Approve on their phone. After the voice check and the PIN, the attendant sends a Home
    Assistant mobile app notification with Approve and Deny buttons (the action, the caller's last 3
    digits and the time; never the PIN, the words or the whole number), says "I've sent a request to your
    phone", and waits quietly up to `approval_timeout` (45 s). Approve lets it go ahead for the rest of the
    call (per action) and marks the call `+app`. Deny or no answer refuses politely and sends a security
    event; a Deny also counts as a failed voice check towards the lockout and stops further requests on
    that call. If Home Assistant can't be reached, the answer is no.
  - **Answer straight away, twice.** The caller must start repeating the words within
    `voice_answer_start_within` (2 s) of the prompt ending, and pass `voice_challenge_rounds` (2) rounds
    of fresh random words: the words and the voice must pass in every round. A clone has to be made after
    the words are heard, which took about 7 s in testing. A near-miss voice can still be confirmed by the
    PIN on AVA calls, but not a late answer, and approval still applies after it.
  - Timing alone doesn't stop an attacker with a fast enough clone, which is why house control and
    messages also need the PIN and, with `approval_notify`, the person's own phone.
  - All of these can be set from the dashboard (0.12.1), which also lists the phones Home Assistant
    knows, sends a harmless test approval, keeps a log of every security event and can clear a lockout.
    Changing any of them is itself a security event.
- **Information for the household:** house phones and voice-verified callers can ask for the
  weather, what's on the calendar, who's home, bin day and share prices (`look_up`, from Home
  Assistant). Outside callers who haven't been verified are told it isn't available.
- **More than one home:** house phones (and verified callers) can ask about or control another
  home's Home Assistant, and announce calls and messages there.
- **Test calls** from the dashboard: a scripted caller runs through the whole call path and every
  reply is timed, with nothing transferred, saved or announced.
- **HTTP API** for the [dashboard](https://github.com/olliemaller/nec-ai-attendant-dashboard)
  and the [ha-nec-pbx](https://github.com/olliemaller/ha-nec-pbx) Home Assistant integration.

The write-up of how it was built is at
[nec-ai-attendant-writeup](https://github.com/olliemaller/nec-ai-attendant-writeup).

## How a call flows

```
Outside line -> SL2100 (forward to 990 over its SIP trunk) -> Asterisk 990
  -> AGI start (is the attendant ready? should this call be recorded?)
  -> AudioSocket: caller audio in, attendant voice out
  -> AGI result: transfer to an extension, message taken, or fall back to ringing the house
```

If the attendant is down or answering is turned off, the dialplan rings every house phone, so
no call is lost.

## What it learns

Nothing in the model changes. What the attendant keeps between calls is data in its own database,
and none of it can change what a caller is allowed to do:

- **Caller notes.** After an outside call, a short note against the caller's number from what they
  said (who they are, what they called about). The next call from that number gets it as
  background only: caller ID can be faked, so the allowlist, voice ID and PINs still decide.
  Any sentence with digits in it, or that reads like an instruction, is dropped, and the attendant is told never to tell
  a caller what the note says. Edit or forget notes in the dashboard. AVA calls get a note too, but not a call with a
  voice check or a PIN, since the words could hold either, and not when other calls keep the line busy for 10 minutes
  afterwards: a note never starts during a call, though a call can come in while one is being written. For AVA to know the note on the next call, look up `/ava/briefing` before the call and put its `note` in the Agent's prompt (see below).
- **How each number sounds.** Its speaking level, the echo of the attendant's own voice and its
  delay, the line noise and how long the caller pauses mid-sentence, so barge-in and
  end-of-speech start already tuned.
- **Rules the household approves.** Every night (`review_time`) it reads the day's calls and
  suggests up to three rules for how it talks, each with the calls behind it. Only approved rules
  are used, and rules about transfers, permissions, security or the house are refused.

Turn either off with `learn_callers` and `learn_lessons`.

## Requirements

- A Linux host or container with Python 3.12, ideally with an NVIDIA GPU for Whisper.
- An OpenAI-compatible chat server with tool calling (tested with llama.cpp and
  Qwen3-30B-A3B-Instruct).
- Asterisk 20 or later (FreePBX 17 works) with `app_audiosocket` and `app_mixmonitor`.
- An NEC SL2100 forwarding outside calls to Asterisk. Add `#` to the end of the forward number,
  or the SL2100 waits its 10-second inter-digit time before it sends the call.

## Install

```bash
git clone https://github.com/olliemaller/nec-ai-attendant.git
cd nec-ai-attendant
sudo ./install.sh
sudo nano /etc/nec-ai-attendant.json
sudo systemctl restart nec-ai-attendant
```

`install.sh` creates the `nec-ai-attendant` user, two virtual environments in `/opt/nec-ai-attendant`
(the attendant's and the speech program's), downloads the Whisper and voice models once, installs their two services and runs a self-test with a
simulated call. Then add the dialplan from
[`asterisk/extensions_custom.conf.example`](asterisk/extensions_custom.conf.example), changing the
addresses to your own.

> **Required since 0.13.0: pass the route mode to `/ava/route`.** If you use AVA, every
> `/ava/route` lookup in your dialplan must end in `&mode=${URIENCODE(${ATT_MODE})}`, with `ATT_MODE=internal`
> set only in the house phones' context (900) and `ATT_MODE=outside` on 990, as in the example
> file. Without it, house phones are treated as outside callers: no house control, no briefing,
> no household Agent.
>
> Also check `allowed_peers` lists your PBX. An empty list now refuses every call.

## Configure

Start from [`config.example.json`](config.example.json). The main keys:

| Key | What it does |
|---|---|
| `household` | How the attendant names the house ("the Example household"). |
| `directory` | Extension to person or room, for example `"103": "Alex"`. Only these can be dialled. |
| `llm_url`, `llm_model` | Your OpenAI-compatible server and model name. |
| `kokoro_voice` | The Kokoro voice, such as `af_heart`. |
| `after_hours` | Quiet hours: `{"enabled": true, "start": "22:00", "end": "07:00"}`. Unknown outside callers can then only leave a message. Add `"weekend_start"` and `"weekend_end"` for other times on Saturdays and Sundays (each day has its own evening and its own morning: a Friday night starts at `start` and ends at `weekend_end`; with a `weekend_start` after midnight, such as `00:30`, 00:00 to 00:30 after a Friday night isn't quiet). The same start and end means no quiet hours that day. `"away": true` makes it quiet hours all day, every day, until you turn it off, even with `enabled` off. Callers aren't told you're away: they hear `after_hours_greeting`. |
| `record_calls`, `retention_days` | Recording on or off, and how long recordings, transcripts and the `.jsonl` copies are kept. While an old recording can't be deleted, its call stays in the log without its transcript. The system log never holds what was said, unless the service runs with `--debug`. |
| `ha_url`, `ha_token_file`, `ha_event_type` | Home Assistant events (`nec_ai_attendant_call`). |
| `lookup_weather_entity`, `lookup_calendars`, `lookup_entities`, `lookup_stocks` | What `look_up` reads: the weather entity (default: the first `weather.*`), calendars (default: all), other entities read out by name and state (such as a bin day sensor), and a share watchlist (empty by default; ASX unless a ticker has its own suffix, about 15 minutes delayed, cached 5 minutes). |
| `shopping_list_entity` | The `todo.*` list `shopping_list` uses (default: the first one named "shopping", else `todo.shopping_list`). `announce` fires the Home Assistant event with stage `announce` (`message`, `where`); an automation speaks it. |
| `learn_callers`, `learn_lessons`, `review_time` | What it learns between calls (see above). |
| `fast_transfer`, `first_clause` | Answer "Can I speak to Alex?" without the model; speak a reply's first words early. |
| `stt_early_ms`, `turn_extend_ms` | Start transcribing at the first pause (200 ms); wait up to 1.2 s more when the caller sounds unfinished. |
| `voice_two_factor` | What needs a real voice match and the PIN on the same call: `["house", "messages", "who_is_home"]` by default (`who_is_home`: a PIN alone can't ask who's home), `[]` for the 0.10 rules. Also what needs phone approval. |
| `approval_notify`, `approval_required`, `approval_timeout` | Phone approval: person to Home Assistant notify service, e.g. `{"Sam": "mobile_app_sams_phone"}` (default `{}`, off). With `approval_required` true, a person without an entry can't do those things from outside phones. Wait up to 45 s. |
| `message_alerts` | A phone notification for each message a caller leaves. The name of the person who gets the messages for nobody with a phone in `approval_notify`, e.g. `"Sam"`; they need a phone there themselves (default `""`, off, see below). |
| `nuisance_hours` | How many hours a number is refused after it was abusive `max_strikes` times in one call (24; `0` turns it off). Never a house phone, a withheld or allowlisted number, one a household member was verified from, or a call about an emergency. A restart clears it. |
| `do_not_disturb` | People from the `directory` who don't want calls now, e.g. `["Alex"]`: outside callers leave a message instead. House phones, allowlisted numbers and verified household members still get through. With AVA the dialplan has to ask `/ava/ring` first (docs/API.md). |
| `blocked_summary` | When to send the person in `message_alerts` a daily list of the calls that were refused (block list, abusive on an earlier call, too many calls, every line busy) or cut off for abuse, e.g. `"18:00"` (default `""`, off). Numbers show only their last 3 digits. No such calls, no notification. |
| `voice_answer_start_within`, `voice_challenge_rounds` | Start answering within 2 s of the prompt (0 = off); 2 rounds of words (1 = one round, as before 0.12). |
| `voice_max_fails`, `voice_daily_max_fails` | Failed voice or PIN checks before that check locks: 3 in an hour (unlocks after the hour), 6 in a day (unlocks when the dashboard clears it or the day passes). Allowlisted numbers and all other callers are counted apart. |
| `allowed_peers` | Hosts allowed to start a call or stream audio (AudioSocket and FastAGI), normally `127.0.0.1` and the PBX. Must be set: an empty list refuses everything. |
| `api_listen`, `api_port`, `api_token_file` | The HTTP API for the dashboard (127.0.0.1:8099). |
| `skills_port`, `skills_listen`, `skills_token_file`, `skills_peers` | Skills for an AVA voice agent (below). Off while `skills_port` is 0. |
| `ava_health_url`, `phone_line` | For the dashboard's Health page: where AVA answers `/engine`, `/llm` and `/speech` with 200 while each works, e.g. `"https://192.0.2.10:8443/ava"`, and the phone system's line on the PBX, e.g. `"PJSIP/pbx-trunk"` (needs voice ID on AVA calls set up: `ari_url`, `skills_rtp_host` and `ari_secret_file`). An `https` address needs a certificate this machine trusts (`SSL_CERT_FILE` for your own CA). Default `""`: not checked. |
| `ari_url`, `ari_user`, `ari_secret_file`, `skills_rtp_host`, `skills_rtp_sources` | Voice ID and keypad PIN on AVA calls, through FreePBX's ARI. |

The API and the Home Assistant events are described in [docs/API.md](docs/API.md).

### Skills for AVA

The attendant can back an [AVA](https://github.com/hkjarral/AVA-AI-Voice-Agent-for-Asterisk) voice agent
instead of answering itself. On one port (`skills_port`, token in `skills_token_file` sent as an
`Authorization: Bearer` header, never in the URL; only from the addresses in `skills_peers`) it offers:

- `GET /ava/route?caller=&uid=&mode=`: which AVA Agent takes the call, by caller class (house phone,
  allowlisted, unknown, withheld, after hours) or `block`. The dialplan asks this before AVA answers.
  `mode` is the route the call came in on: `internal` only from the house phones' context (900), anything
  else (or nothing) is an outside call. A house phone needs `mode=internal` and a `directory` number, so
  an outside caller ID that matches an extension never gets house control.
  `&agent=concierge|house_control&from_uid=<earlier leg>` asks for a handover mid-call: given to house
  phones, and to a caller verified (voice, PIN) on that earlier leg from the same number, whose
  verification carries over; anyone else gets their usual Agent. `agent=reception` goes back to the
  usual Agent, keeping the verification.
  Add `&switches=1` to make AVA calls follow the dashboard's switches. Your dialplan must then handle two more
  answers: `house` (answering outside calls is off: ring the house phones) and `:record` after the Agent's name
  (recording is on: start MixMonitor). Without it, AVA answers whatever the switches say.
- `GET /ava/briefing?uid=`: `{"briefing": "...", "note": "...", "recording_notice": "..."}`. `briefing` is today's weather, calendar and
  new-message count for a house phone or verified caller (empty for anyone else), for an AVA pre-call lookup in a
  greeting. `note` is what earlier calls from an outside number suggest about the caller (empty without one): only for
  the prompt, at its end, never for a greeting, because caller ID can be faked. `recording_notice` is that setting's
  sentence on a call that is recorded (`:record` above) and empty on any other. AVA speaks its own Agent's greeting, not
  this one's: put `{recording_notice}` there instead of a fixed sentence. If the lookup fails, no notice is said.
- `POST /mcp`: MCP tools (`take_message`, `read_messages`, `house_control`, `look_up`, `announce`,
  `shopping_list`, voice and PIN checks, `approval_result` when `approval_notify` is set), each
  keyed on AVA's call id from the `ava/call` request metadata. The attendant's own guards run: a made-up
  name or message is refused, a number the caller never said is stored as unverified.
  **Set `speak_field: speak`** on this server in AVA's `mcp.servers`: checks, PIN prompts and messages are written to
  be said word for word, and without it AVA's model gets them to reword, messages from strangers included. With it,
  the model still sees a message's text on later turns, as something AVA said.
- `POST /ava/call-ended`: AVA's post-call webhook. The call goes on the dashboard with its transcript.
  If the caller asked to leave a message that was never saved, the model fills one in from the transcript
  after the call (the same guards apply); failing that, the caller's own words are kept, marked
  unconfirmed. Add `"agent": "{context_name}"` to its payload so that what a caller told the message Agent
  is always kept too.

With `ari_url` and `skills_rtp_host` set, voice ID and the keypad PIN listen to the AVA call through an
ARI snoop channel and externalMedia RTP (`skills_rtp_ports`). Those ports only take audio from the host in
`ari_url` and any addresses or host names in `skills_rtp_sources` (default `[]`; add the PBX's other address
when it reaches `skills_rtp_host` over another interface, such as a VPN tunnel); packets from anywhere else are dropped (and logged at most every 10 s), so another machine on
the network can't feed audio into a voice check. `/api/status` reports the skills server
under `skills`.

**Phone approval, Home Assistant side.** Nothing to set up beyond the mobile app: the attendant sends the
notification through `notify.<approval_notify service>` and listens for the button tap
(`mobile_app_notification_action`) on Home Assistant's WebSocket API with its `ha_url` and token. Home
Assistant only lets administrator users subscribe to that event, so the token in `ha_token_file` must
belong to an administrator; otherwise every approval fails, and so is refused (the log says why). On AVA
calls, `approval_result` waits up to 15 s per call and says "still waiting" until the phone answers or
`approval_timeout` passes. `pin_result` also waits for the prompt to end and for the caller to finish typing, often
20 to 25 s in all. Keep AVA's MCP tool timeout (`timeout_ms`) at 45 s or more, or a correct PIN can go unanswered.

**Message alerts.** With a name in `message_alerts`, each message a caller leaves is also a notification, sent the
same way and with the same administrator token:

- **Who gets it:** the person the message is for, on their phone in `approval_notify`. A message for anyone, for a
  room, or for someone without a phone there goes only to the person named in `message_alerts`. If that person's phone
  is later taken out of `approval_notify`, or they leave the `directory`, those messages alert nobody until you choose
  someone else; people with their own phone there still get theirs. Someone who isn't in the `directory` never gets an
  alert. Set both settings in the same place, the config file or the dashboard. Adding someone to `approval_notify`
  also turns on phone approval for them.
- **What it shows:** the name the caller gave, the last 3 digits of their number and the first 100 characters of the
  message. The words are a stranger's and pass through Apple's or Google's notification service, so runs of four or
  more digits, said or written, become "[number]". That is a best effort: there are always more ways to say a code. On
  a call where a voice check was started, or when the message was only pieced together after the call, it just says
  that someone left a message. To hide the text on a locked phone, turn off notification previews for the Home
  Assistant app.
- **Urgent:** when the caller says it's urgent or an emergency (and not "it's not urgent"), the alert is
  time-sensitive, never critical. It has to be in their own words: a bare "yes" to "is it urgent?" isn't recognised,
  and anything unclear is an ordinary alert. One number can cause 3 of those in 24 hours, and all strangers together
  10; after that they count as ordinary alerts. If they only say so after the message is saved, a second, urgent alert
  follows.
- **Limit:** 30 ordinary alerts from strangers in 24 hours, so a flood of faked numbers can't fill your phone. One
  last alert then goes to the person in `message_alerts` and says that new messages are only on the dashboard. Urgent
  ones still come through until their own 10 are used up; then nothing from a stranger alerts until the 24 hours are up.
  House phones and allowlisted numbers don't count towards either total and aren't stopped by them. Every message is
  still saved.
- **Block number** (press and hold) puts the caller on the dashboard's block list, and a short notification confirms
  it. No confirmation means the number wasn't blocked. The button works for 12 hours. Caller ID can be faked, so it
  isn't offered for withheld numbers, numbers of six digits or fewer, house phones, the directory, the allowlist, a
  number a household member was verified from (as far back as the call log goes), or a number that is on a call with a
  voice check at that moment. All of this is checked again at the tap. It's also left out when Home Assistant can't
  tell the attendant about taps.
- **After a restart of the attendant** the buttons on older alerts do nothing: use the dashboard. While Home Assistant
  restarts, taps are lost too; the attendant connects again within about 30 seconds and the buttons work again.
- If Home Assistant doesn't answer, that alert is lost, but the message is saved as always.

**Voice set-up line.** To enrol from a mobile, give AVA a transfer destination with `dialplan_context`
`ava-voice-setup` and target `900` (the context is in
[asterisk/extensions_custom.conf.example](asterisk/extensions_custom.conf.example)). It runs the
attendant in `enrol` mode, which only ever enrols: with no set-up armed in the dashboard, or a wrong
code, it hangs up. When the person already has a voiceprint, it adds a second one for outside phones
instead of replacing it. It isn't plain `900`, because that is internal mode, which can control the
house.

While a set-up is waiting in the dashboard, `/ava/route` answers `voice_setup` for an allowlisted outside
number, so the person doesn't have to ask AVA for it: send that answer straight to the set-up line in
the dialplan, before AVA answers:
`same => n,GotoIf($["${ROUTE}" = "voice_setup"]?ava-voice-setup,900,1)`. The line still asks for the
code.

Most of these can also be changed from the
[dashboard](https://github.com/olliemaller/nec-ai-attendant-dashboard)'s Settings tabs. Those
changes are kept in the engine's database and take priority over the config file, so the file only
needs the addresses, ports and token paths.

## Update

From the dashboard: Health → Check for updates → Install. The engine hands the request to
`updater.py`, which runs as root from `nec-ai-attendant-updater.path`. It checks the release against
its `SHA256SUMS`, backs up to `/var/backups/nec-ai-attendant`, installs, restarts and waits for the
new version to answer, and puts the old version back if anything fails.

- **Live calls come first.** Updates, restarts from the dashboard, the nightly review and test calls wait
  while a call is in progress, whether answered here (AudioSocket) or by AVA. `/api/status`
  `active_calls` counts both. An AVA call whose end-of-call webhook never arrives stops counting after an
  hour.
- **No downgrades.** A version older than the installed one is refused and nothing is changed. To go
  back, install the older release by hand.
- **Exact packages.** Python packages come from the hash-locked `requirements.txt`, so pip installs
  exactly those files. A roll-back reinstalls exactly the packages that were there before the update
  (a `pip freeze` kept with the backup). To change a package, edit `requirements.in`, then re-lock with
  the command at the top of `requirements.txt`.
- The new code's settings check runs as the service user, not root.

By hand: `git pull && sudo ./install.sh`. Moving from 0.19.0 or earlier to 0.20.0 has to be done this way, because it adds
the speech program. So does any later release that changes that program: the dashboard's Install says so and changes nothing.

Each release tarball has a GitHub build provenance attestation. To check one you downloaded was
built by this repo's release workflow:

```bash
gh attestation verify nec-ai-attendant.tar.gz -R olliemaller/nec-ai-attendant
```

`updater.py` doesn't do this on the box; it checks the tarball against the release's `SHA256SUMS`.

## Develop

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-test.txt
python -m pytest -q tests speech
```

The tests use fake speech engines and a fake LLM, so they need no models or GPU.

## Licence

**Using this at home? It's free. Install it, change it and share it.** Charities, schools and government can use it free
too. If you pass on a copy or your own version, keep the `Required Notice` lines that credit Oliver Maller.

**Using it for a business?** That needs a paid [business licence](COMMERCIAL.md), which helps pay for the work. Not sure
which you are, or want to try it first? [Just ask](https://maller.com.au/#contact).

The full terms are the [PolyForm Noncommercial License 1.0.0](LICENSE.md).

- The speech program in [`speech/`](speech) is separate and free for everyone, businesses included, under the
  [GPL 3.0 or later](speech/LICENSE), because the pronunciation tools it loads are GPL.
- Version 0.19.0 and earlier stay under the MIT licence.

## Contributing

Bug reports, ideas and fixes are welcome. For code, please read the short summary in [CONTRIBUTING.md](CONTRIBUTING.md).
