# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.20.0] - 2026-12-30

### Changed

- **New licence.** Free for home and other non-commercial use under the PolyForm Noncommercial License 1.0.0; businesses
  need a business licence (COMMERCIAL.md). Version 0.19.0 and earlier stay under MIT.
- **Speech runs in its own program**, `nec-ai-attendant-speech`, under the GPL because the pronunciation tools it loads
  are. It answers only on a local socket and has no network access. The voice sounds the same.
- **Update from 0.19.0 or earlier with `install.sh`**, not from the dashboard: the older updater can't add the speech
  program, so it stops and keeps the version you have.

### Removed

- The Piper voice (`tts_engine`, `piper_model`). Kokoro is the only voice.

## [0.19.0] - 2026-12-25

### Added

- `GET /api/v1/health` checks the parts a call depends on: the phone system's line, AVA, speech, the language model
  and Home Assistant. Each has how long it took and, when it isn't answering, since when. They are also checked every
  minute. Set `ava_health_url` and `phone_line` to include AVA and the line.

## [0.18.0] - 2026-12-25

### Added

- **Names for known callers.** `PUT /api/contacts` takes the household's own names for phone numbers. Message alerts then
  say "Jordan (saved as Nan, ***000)", and the Home Assistant call event has the name as `contact`. The AI never sees or
  says these names, and they decide nothing, because caller ID can be faked.
- **Do not disturb, for each person** (`do_not_disturb`, a list of names from the directory): outside callers asking for
  them are offered a message. House phones, allowlisted numbers and verified household members still get through. With
  AVA, the dialplan has to ask `GET /ava/ring` before it rings a phone (see docs/API.md).
- **Search calls by what was said** (`GET /api/calls?said=`).
- **Abusive callers are refused for a day** (`nuisance_hours`, 24; 0 turns it off): a number that was abusive `max_strikes`
  times in one call can't ring straight back. Never a house phone, a withheld or allowlisted number, one a household
  member was verified from, or a call about an emergency. Putting the number on the allowlist lets it in again, and so does a restart.

## [0.17.0] - 2026-12-24

### Added

- Quiet hours can have other times at the weekend (`after_hours.weekend_start` and `weekend_end`; empty, as they are now,
  means the same as on weekdays). `after_hours.away` makes it quiet hours all day until you turn it off. Callers aren't
  told that you are away.
- **A daily summary of refused callers** (`blocked_summary`, a time such as `"18:00"`, off by default): who was on the
  block list, called too often, met a busy line or was cut off for abuse, with only the last 3 digits of each number. It
  goes to the phone of the person in `message_alerts`, and not on a day without any.

### Fixed

- A message the AI didn't save during the call is now kept, in the caller's own words, as soon as the call ends. It
  waited for the model, for up to 10 minutes, and a restart in that time lost it. What the model makes of it then takes
  the place of those words: one message and one alert, also after a restart. A stop in the seconds between saving it and alerting
  still loses the alert, not the message.
- AVA calls: the greeting can now say that calls may be recorded only while they are. `/ava/briefing` returns the
  sentence as `recording_notice`, for `{recording_notice}` in the Agent's greeting in place of a fixed sentence there.
- A blocked AVA call no longer stays "live" in the call log, and shows why it was refused.
- House control by phone no longer says "done" when only something else may have changed. If none of the devices that
  changed has the name that was asked for, it says what did change ("What changed: Bench is now off"). It names only
  lights, fans, blinds, heating or cooling, and plugs that Home Assistant knows are outlets, and only when the request was
  plainly about that one kind. Else it says that it can't confirm what changed. Other switches, shutters, garage doors,
  gates, locks, alarms, people and media players are left out. When the house system itself says that it didn't work, you hear that.

### Changed

- The systemd service has more sandboxing: no capabilities, its own `/tmp`, no access to home folders, and only the
  network families it uses. New files are no longer readable by every user. If your config names a file under `/home` or
  `/root`, move it, or set `ProtectHome=no` in a drop-in.

## [0.16.0] - 2026-12-23

### Added

- **Caller notes on AVA calls.** After an outside call that AVA answered, the caller gets the same short note as after
  a call answered here, unless the call had a voice check or a PIN. `/ava/briefing` now also returns it as `note`, for
  the Agent's prompt. `learn_callers` turns both off.
- Caller notes, on all calls: a sentence with digits in it (a code, a phone number) no longer reaches the note,
  more sentences that read like an instruction are dropped, and the attendant is told never to tell a caller what the
  note says, because caller ID can be faked.
- **More of your messages by phone**, after the same checks as before: "older messages", "messages from yesterday" (or
  a weekday, or "from Monday to Wednesday"), "messages from Jordan". They are still said word for word, and still only yours and the household's.
- "Mark that as heard" (or "the one from Jordan", or "them all") does what Done does in the dashboard, for messages
  that were read out to the end. "Delete that" marks it as heard and says so: nothing is deleted by phone. Only
  a plain request counts: if the caller says anything more than please, thanks or "read my messages" around it, such
  as "not Kim's" or "hang on", nothing is marked and they are told how to say it.

## [0.15.0] - 2026-12-23

### Added

- **An alert on your phone when a caller leaves a message** (`message_alerts`, off by default). It goes to the phone
  `approval_notify` has for the person the message is for. A message for anyone, a room or someone without a phone
  goes only to the person you name in `message_alerts`. It shows the name the caller gave, the last 3 digits of their
  number and the first 100 characters of the message, with longer numbers taken out. A call with a voice check, or a
  message put together after the call, is never quoted.
- A message is marked urgent when the caller says it is, in their own words. Urgent alerts are time-sensitive, so they
  can come through a Focus: at most 3 a day from one number and 10 from all strangers together, then ordinary ones.
  Ordinary alerts from strangers stop at 30 a day, with one last alert that says new messages are only on the
  dashboard.
- **Block number** on the alert puts the caller on the dashboard's block list. It works for 12 hours, and isn't
  offered for withheld or internal numbers, allowlisted ones, any number a household member was verified from, or a
  number on a call with a voice check.

### Fixed

- The attendant starts when someone whose phone is in `approval_notify` has been removed from the directory. It stopped
  with "isn't a person in the directory".
- AVA calls: an emergency ("someone's collapsed") now raises the `emergency` event for Home Assistant and flags the call,
  as on calls answered here. The attendant hears an AVA caller only when a tool is used, so the event comes with the next
  tool call, or else as the call ends.
- The `emergency` event leaves out what the caller said when a PIN could be in it: any digits, typed or spoken, apart
  from "triple zero".
- "It's not an emergency" no longer counts as one, on any call. "It's not an emergency, but she collapsed" still does.
- Deleting a person's voice also deletes the samples learnt from their calls. They were left in the database, and came
  back into use if the person enrolled again. To clear samples left by an earlier delete, delete the voice once more.
- An old recording that couldn't be deleted is tried again at each daily clean-up. Its call was removed from the log, so
  the file was never looked at again. The call now stays, without its transcript, until the recording is gone.
- What a caller adds to a message is no longer called saved when neither the messages file nor the database could keep
  it: the caller hears that it couldn't be added.
- Dates: the nightly review keeps its time when the clocks change (it ran an hour out, and twice when they went back);
  new messages stay in order when the clocks go back; a calendar event that began on an earlier day is read out without
  its start time; "the weekend" asked on a Sunday means that day, and "next weekend" asked on a Saturday
  means the one a week later.

## [0.14.2] - 2026-12-23

### Fixed

- AVA calls: when a message can't be saved yet, the model gets a question it can say as it is ("Can I grab your name
  first?"), and never the names of the people in the household, which it could read out to any caller.
- A message that neither the messages file nor the database could keep (a full disk) is no longer called saved: the
  caller is told, and can try again.

## [0.14.1] - 2026-12-23

### Fixed

- AVA calls: after saving a message, a small language model could say "Tell the caller their message has been saved"
  to the caller. It now gets the sentence itself.

## [0.14.0] - 2026-12-23

### Security

- Voice check: a colour or object that wasn't asked for, or more than a few other words, now fails the answer. A
  recording of the whole word list used to pass every pair. "Um" and saying the pair twice are still fine.
- A voice is learnt from a call only once everything that person can be asked for has passed: every round, their PIN if
  they have one, and their phone's approval if that is set up. One passed round used to be enough.
- A PIN counts only for the person it belongs to. Checking someone else on the same call, or a handover, no longer
  carries it over to them.
- AVA calls: a wrong first PIN from an allowlisted number now ends the check for that call, as a failed voice check
  does. The caller could simply start again. Typing nothing, twice, ends it too.
- AVA calls: two PIN results asked for at once now act once. They could count a wrong PIN twice, or run a house
  request or phone approval twice.
- A PIN entry is never cut at six digits, so a longer wrong entry stays wrong. Without the hash key, six digits or more
  are taken after a 2 second pause; four or five are taken when the 15 seconds are up. They used to be thrown away, and
  a wrong one now counts as a wrong PIN.
- Hanging up during PIN entry, or typing nothing, no longer counts towards the lockout. A near-miss voice that the
  person's PIN then confirmed counts towards the daily limit only, not the hourly one.
- Failed checks from allowlisted numbers and from all other callers are now counted apart, each with the same limits. A
  stranger claiming to be you can no longer lock you out of your own phone. Caller ID can be spoofed, so someone who
  knows an allowlisted number can still use up that count; at most twice as many guesses are possible as before (12 a
  day for each person, for PIN and voice each). Unlocking in the dashboard clears both.
- Messages are matched to a person by whole name: Sam no longer hears messages for Samantha. A message for the household
  by its own name (the `household` setting) is now read to everyone in it; it used to be read to no one.
- Messages are now said to the caller word for word instead of being given to the model to read out. Anyone can leave a
  message, and its text could be taken for an instruction while the model held the house tools. On AVA calls this needs
  `speak_field: speak` in AVA's MCP server settings, and it lowers the risk rather than removing it: AVA keeps what it
  said as its own reply, so the model still sees the text on the caller's next turn. Each one is read with
  who it is from, when, and their number; long or many messages come in parts ("Say next to hear more"). The
  `read_messages` result keeps its `messages` list, now with only the times.
- Another home's token file set through the API must now be in the engine's own `homes` folder (links are followed
  first). It could name any file the engine can read, which was then sent to that home's address, overwritten or
  deleted. A path in the config file still works, but its token can only be changed there.
- Changing `other_homes`, `llm_url` or `directory` in the dashboard is now a `settings_changed` security event.
- What callers say, what they ask for and the replies no longer go to the system log, only their length. They are in the
  call's transcript on the dashboard. `--debug` still logs them.
- AVA calls: a PIN said aloud after "Please type your PIN" is left out of the transcript.
- Lines older than `retention_days` are now cleared from `calls.jsonl` and `messages.jsonl`. A message that isn't marked
  done stays in the database, as before.
- The example dialplan logs only the last three digits of a caller's number. Update your own copy to match.

### Added

- AVA calls can follow the dashboard's **Answering outside** and **Record calls** switches, as the attendant's own calls
  do: add `&switches=1` to the dialplan's `/ava/route` lookup and handle its two new answers (see the README and
  `asterisk/extensions_custom.conf.example`). Dialplans that don't ask for it are unchanged.

### Fixed

- AVA calls: a message left after an unanswered transfer could be lost. The call comes back under the same call id, and
  its end-of-call report was taken for a repeat of the first one, so nothing the caller said was kept.
- AVA calls: more ways of leaving a message are recognised when the model saved none ("ask Sam to ring me", "give me a
  call", "tell them the parcel is here"). What a caller tells the message Agent is now kept too, unless they only
  wanted to hear messages, had a wrong number, or were turned down as a sales call. The report's `agent` field, if AVA
  is set to send one, says which Agent had the call.
- AVA calls: `/ava/route` failed for an allowlisted outside caller when voice ID was off, so the call wasn't routed.
- An update cut off by a power cut no longer blocks later ones: after 46 minutes it counts as failed.
- A roll-back also puts the systemd service files back, and says whether the previous version is answering again.

## [0.13.11] - 2026-12-22

### Changed

- AVA calls: a wrong answer now ends the voice check for that call. The caller used to get a second go with new
  words, and all the word pairs were asked even after one had already failed. A misheard pair is still swapped at most
  twice, and hearing nothing at all still gets one more go.

### Fixed

- AVA calls: a caller on the allowlist who asks for their messages or house control before saying who they are was
  refused. When only one person is enrolled, and has a PIN, their PIN and voice check now start straight away.
  Messages are read once they pass; a house request is never kept, so it can't run later by surprise. What a caller
  must pass is unchanged.
- AVA calls: after a check with nothing heard, or a wrong PIN, the next sentence is said word for word. Small models
  made up their own and repeated old check words.
- AVA calls: a tool call that came while the last answer was being judged could start a second voice check.

## [0.13.10] - 2026-12-22

### Fixed

- AVA calls: once a voice check has failed, asking again for the check or anything that needs it now gets one
  fixed sentence that offers to take a message or put the caller through. Small models kept retrying when the caller
  insisted who they were. What a caller can do after a failed check is unchanged.

## [0.13.9] - 2026-12-22

### Changed

- AVA calls: when one pair of voice check words is misheard, or the caller says something else such as "can you
  repeat that?", the check asks for two different words instead of failing the whole answer. At most twice a go, and
  never words from earlier in the check, so there is no extra time to prepare a cloned voice. A pair that is still
  wrong after that fails the go, even if a later answer contains its words. The voice match is unchanged.

## [0.13.8] - 2026-12-22

### Changed

- The voice check asks for its six words two at a time and waits for the caller to repeat each pair, on AVA calls
  and on calls answered here: callers couldn't remember six words at once and swapped them. The answers are
  joined and judged once, by the same words and voice match as before. Each of the three answers must now start
  within `voice_answer_start_within`, not just one.

### Fixed

- AVA calls: a pause between two words could make AVA ask for the result twice and drop the next line. The
  answer is now taken once, and a line the caller never heard is said again.
- AVA calls: fillers such as "one moment" that together outlast the prompt no longer hide the caller's answer.

## [0.13.7] - 2026-12-17

### Fixed

- When the shared GPU ran out of memory, Whisper failed every transcription (seen as `CUDA failed with error out
  of memory`), so the caller's answers, PIN included, were lost until a restart. A CPU copy of the model is now
  loaded at start-up next to the GPU one, and an utterance that hits a GPU out-of-memory or cuDNN/cuBLAS
  allocation failure is transcribed on the CPU instead, more slowly than on the GPU. The next
  utterance tries the GPU again. Other errors are handled as before.
- CTranslate2 now keeps Whisper's GPU working memory after the start-up warm-up
  (`CT2_CUDA_CACHING_ALLOCATOR_CONFIG`, only set when not already in the environment), so a neighbour that grows
  between calls can't take it.

## [0.13.6] - 2026-12-17

### Fixed

- After a failed voice check the AI could start a second one on the same call, with new words, by calling
  `verify_caller` again (or `voice_result` with no check running). The one retry inside the check already
  covers silence and misheard words, so a failed check is now final for the call: both are refused and the
  AI is told to take a message or put the caller through. Only the hourly lockout used to stop this.
- The failed check now also carries over when the AI hands the call to another agent, and a PIN-only caller
  whose voice check failed is no longer told to try the voice check again.

## [0.13.5] - 2026-12-14

### Fixed

- The voice check failed callers who said the challenge right: on an 8 kHz phone line speech recognition got
  spoken digits wrong, not just written differently ("three one two nine" came back "3923", a trailing "zero"
  went missing). Challenge phrases are now words only: three colour-and-object pairs such as "purple wombat,
  silver rocket, green teapot", said a pair at a time. About 950,000 phrases instead of 87,000; the
  speaker-score check is unchanged.

## [0.13.4] - 2026-12-14

### Fixed

- Voice ID and the keypad PIN on AVA calls heard nothing when the PBX reaches this box over another interface
  (a VPN tunnel, say) than the address in `ari_url`: Asterisk sends the externalMedia RTP from that other
  address, so every packet was dropped as "not the PBX". The new `skills_rtp_sources` list (default empty)
  names the PBX's other addresses or host names; audio from anywhere else is still dropped.

## [0.13.3] - 2026-12-14

### Fixed

- Requests to the AI send one system message, first. Qwen 3.5's chat template refuses more than one and any
  later in the conversation, so the attendant's own AI requests (warm-ups, voice set-up, its own message-taking,
  the unsaved-message summary) got a 500. Mid-call phone-system notes now go as user turns, and brackets are
  taken out of the caller's words so a caller can't forge one.

## [0.13.2] - 2026-12-14

### Fixed

- The prompt-cache warm-ups (at start-up and at the start of each call) add a user turn when there is none.
  Chat templates that require one (Qwen 3.5) answered them with a 500, so calls started with a cold cache.

## [0.13.1] - 2026-12-13

Changes that had been running on a live system, now released on top of 0.13.0. All of 0.13.0's security
fixes stay as they were.

### Changed

- **The PIN comes first from the caller's own phone.** On AVA calls from an allowlisted number, the voice
  check asks for the keypad PIN first; once it's right, the spoken words follow and `voice_result` decides
  as before. The PIN alone confirms nothing, and phone approval and the lockouts are unchanged.
- **Challenge words are said once, slowly.** The words are read one at a time, the numbers as separate
  sentences at a slower speed, and repeated only if the caller asks. Callers couldn't follow them at
  normal speed.
- **House control asks Home Assistant's built-in agent first.** It either acts or says it can't. Only then
  does the configured (LLM) agent get the request, and for an action the attendant checks that a light,
  switch, cover or similar device actually changed. If nothing changed, the caller is asked which room or
  device they mean, instead of being told it was done.
- **The approval notification says "Press and hold to approve"**, since the buttons only show on a long
  press. A hang-up while an approval is pending is still logged as a timeout or denial, and a late
  `approval_result` gets what already happened instead of an error.
- **The voice is learnt from confirmed calls.** After a voice pass, the caller's answer is added to a
  separate "calls" voiceprint, the last 8 calls. Never after a PIN fallback: that voice failed the check. Enrolment is left
  as it is, and the learnt voiceprint is never used to judge what is learnt next.
- `take_message` always names who the message is for ("anyone" if nobody), so the model can't leave it out;
  a later "anyone" doesn't replace a named person.

### Fixed

- **An answer the system missed isn't a failed attempt.** A voice check where no words were recognised is
  logged as "nothing heard" and doesn't count towards the hourly or daily lockout.
- **Lost key presses aren't a wrong PIN.** When fewer than four digits arrive, the caller is asked once to
  type the PIN again, with nothing logged or counted.
- AVA's short "one moment" fillers no longer end the challenge prompt early or get counted as part of the
  caller's answer, which made correct answers look missing.
- When the model calls `voice_result` without starting a check, the real check starts (with the attendant's
  own words) instead of the model making up words; with no check to start, the caller is asked their name.
- A `pin_result` refused by a lockout now stops listening to the call.

## [0.13.0] - 2026-12-13

Security fixes from a code audit. **Before deploying, add `&mode=${ATT_MODE}` to the dialplan's
`/ava/route` lookup** (see Upgrading below), or every house phone on AVA is treated as an outside caller.

### Security

- **A house phone needs the internal route as well as its number.** `/ava/route` takes `mode=` from the
  dialplan, and only `mode=internal` with a `directory` number gets the household Agent. Before, a caller ID
  alone decided it on AVA calls, so an outside call whose number matched an extension (spoofed, or copied
  from the caller's name by `sl2100-cid`) got house control, announcements and the briefing. Calls AVA
  never routed are always outside; a handover from a real house-phone leg stays internal.
- **`/ava/route` refuses smuggled parameters.** A repeated parameter, or a caller that isn't a plain number
  (a raw caller ID such as `103&mode=internal`), is treated as an outside call with no handover. The example
  dialplan filters the caller ID to digits (also from P-Asserted-Identity) and URI-encodes every value.
- **An empty `allowed_peers` refuses everyone.** It used to let any host start a FastAGI call; now every
  AudioSocket and FastAGI connection is refused and the log says so at start.
- **Voice and PIN check audio only from the PBX.** The RTP ports drop packets that don't come from the host
  in `ari_url`, so another machine on the LAN can't inject audio into a voice check.
- **A daily cap on failed checks.** `voice_daily_max_fails` (default 6) failed voice or PIN checks in a day
  lock that check until the dashboard unlocks it or the day passes, on top of the hourly
  `voice_max_fails`. Lockouts count by the clock, not local-time text (which sorted wrongly across a
  daylight-saving change), and `pin_result` refuses when the person was locked out (on another call)
  after the PIN was asked for.
- **Updater**: a version older than the installed one is refused (go back by hand). `requirements.txt`
  is now hash-locked to the running versions (source in `requirements.in`), so the root `pip install` takes
  exactly those files,
  and the new code's settings check runs as `nec-ai-attendant`.
- Caller numbers in the log are masked to the last three digits.
- GitHub Actions are pinned to commits; dependabot watches actions and pip.

### Fixed

- **Maintenance waits for AVA calls too.** Restart, engine updates, the nightly review, test calls and the
  after-call message counted only calls answered here, so an update could cut off an AVA call mid-PIN.
  `/api/status` `active_calls` (which the updater waits on) now counts both. An AVA call whose end-of-call
  webhook never came stops counting after an hour.
- **Retention** (`retention_days`) also deletes the recordings of purged calls and old voice checks; both
  were kept for ever.
- The database records its schema version (`PRAGMA user_version`); an older version put back by a
  roll-back logs that the database is newer and carries on (every change so far only adds columns).

### Upgrading

- Dialplan: wherever the dialplan asks `/ava/route`, add `&mode=${ATT_MODE}`, with `ATT_MODE=internal`
  set only in the house phones' context (900) and `ATT_MODE=outside` on 990 (see
  `asterisk/extensions_custom.conf.example`).
- Check `allowed_peers` lists the PBX: an empty list now refuses all calls.
- Adds the `voice_checks.epoch` column on start.
- `requirements.txt` pins the package versions the attendant already runs (Python 3.12, Linux x86_64), so
  this update changes no packages. A roll-back now reinstalls exactly the packages that were installed before
  the update (`pip freeze`, kept with the backup), not the previous loose requirements.

## [0.12.2] - 2026-12-07

### Fixed: voice check failing on words speech recognition mishears

- **A misheard colour or object word still counts** when it is clearly nearest the word asked for on its list
  ("teapot" heard as "T-pop", even split in two). A different word from the list (tractor for teapot) still fails,
  and the digits must still match exactly; they carry most of the phrase's randomness.
- **New challenge phrases never repeat a digit back to back**: speech recognition writes "three three three" as
  "33", which failed callers who said it right. About 87,000 phrases instead of 120,000.

## [0.12.1] - 2026-12-06

### Added: everything voice ID and phone approval do, for the dashboard

- **The 0.12 security settings are in `/api/settings`**: `voice_two_factor`, `voice_challenge_rounds` (1 to 3),
  `voice_answer_start_within` (0 to 5 s), `approval_notify`, `approval_required` and `approval_timeout` (15 to
  120 s), checked like the others (400 with a sentence; an approval phone must belong to someone in the
  directory). Saved ones live in the database and override the config file.
- **Changing a security setting is a security event**: kind `settings_changed`, with the setting names (never the
  values), on the WebSocket, in the log below and on the Home Assistant bus.
- **Security log**: every security event is kept with the call log (`security_events`, purged with
  `retention_days`). `GET /api/v1/security?limit=&before=&kind=&person=` pages through them, newest first.
- **Unlock**: `DELETE /api/v1/voice/people/{person}/lockout` lets a locked-out person try again now; security
  event `unlocked`. `/api/v1/voice` shows which check is locked (`locks`).
- **Approval phones**: `GET /api/v1/approval/services` lists Home Assistant's `notify.mobile_app_*` services
  (names only), and `POST /api/v1/approval/test {"person"}` sends a harmless test through the real approval path
  and returns approved, denied, timeout or error. Nothing is unlocked either way.
- **Calls record `verified_by`** (`voice`, `pin`, `voice+pin`, `+app`) in `/api/calls`.
- **Voice checks record their challenge round**, and `/api/v1/voice` gives each person their last 10 checks with
  the call's `verified_by`, their approval phone (`approve_on`), and the overall `rounds`,
  `answer_start_within`, `two_factor`, `max_fails` and `enrol_minutes`.

Upgrading adds the `security_events` table and the `calls.verified_by` and `voice_checks.round` columns on
start. Events from before 0.12.1 weren't kept, so the log starts empty.

## [0.12.0] - 2026-12-06

### Added: defences against cloned voices

Tests with AI clones of an enrolled voice scored 0.40 to 0.61 against the real person's 0.59 to 0.67,
and clone detectors fail at phone quality. Making a clone took about 7 s.

- **Phone approval, like a bank app.** New settings `approval_notify` (person to Home Assistant notify
  service, e.g. `{"Sam": "mobile_app_sams_phone"}`, default `{}` = off), `approval_required` (default
  false) and `approval_timeout` (45 s). For a person with a phone set, anything in `voice_two_factor`
  from an outside phone needs a tap on Approve after the voice check and the PIN. The request is a
  mobile app actionable notification (time-sensitive) with a fresh random nonce in its Approve and Deny
  actions; the attendant hears the tap on Home Assistant's WebSocket API with the URL and token it
  already has, so there is no automation to add. The token's HA user must be an administrator. The
  caller hears "I've sent a request to your phone" and then silence while it waits.
  - Approve: it goes ahead, for that action for the rest of the call; `verified_by` gains `+app`.
  - Deny: refused politely, security event `approval_denied`, counts as a failed voice check (lockout),
    and nothing else is asked for on that call.
  - No answer: refused, security event `approval_timeout`; they can ask again.
  - Home Assistant unreachable: refused and logged.
  - No phone set for the person: as before, unless `approval_required` is true (then refused).
  - House phones and dashboard test calls are never asked. Works on calls answered here and on AVA
    calls (new MCP tool `approval_result`, polled 15 s at a time).
- **`voice_answer_start_within`** (default 2.0 s, 0 = off): the caller must start repeating the
  words within this long of the prompt ending. Measured from the end of playback; the echo tail
  after the prompt is ignored.
- **`voice_challenge_rounds`** (default 2): a second round of fresh random words. Every round must pass
  the words, the timing and the voice on its own (the lowest score counts). One go may fail on silence
  or misheard words across all rounds.

### Changed

- On AVA calls, a late answer no longer falls back to the PIN: only a near-miss voice does.

## [0.11.2] - 2026-12-06

### Fixed: asking AVA for "voice setup" could go nowhere

- The voice set-up line from a mobile depended on AVA's model calling its transfer tool. A small local
  model can say "I'll connect you to voice setup" and never call it, leaving the caller waiting.
- Now, while a set-up is waiting in the dashboard (`voice_enrol_minutes`, 3 by default), `/ava/route`
  answers `voice_setup` for an allowlisted outside number, so the dialplan sends the call straight to the
  set-up line before AVA answers. The line still asks for the code from the dashboard and hangs up
  without it. Unknown numbers, blocked numbers and house phones are routed as before.
- Dialplan: after the `/ava/route` lookup, add
  `same => n,GotoIf($["${ROUTE}" = "voice_setup"]?ava-voice-setup,900,1)` before the Agent is set.

## [0.11.1] - 2026-12-06

### Fixed: silent calls hung up after 2 seconds

- Asterisk's `AudioSocket()` ends a call after 2 s with "no activity on AudioSocket connection" when
  neither side sends anything. A call that comes in through a Local channel (an AVA transfer to the voice
  set-up line, for example) can be silent on its side, and the attendant sent nothing while it
  synthesised its first words, which on a CPU takes over 2 s. Asterisk hung up, and on an outside call the
  dialplan's fallback rang the house. Now, from the moment the AudioSocket connects until the call ends,
  20 ms of silence goes out whenever nothing else has been sent for 200 ms. These frames don't count
  towards the echo measurement, so barge-in works as before. Dashboard test calls and `--selftest` skip
  these all-zero frames when they time a reply.

### Changed

- **Who's home needs voice AND PIN:** `who_is_home` is a new `voice_two_factor` action, in the default
  list (`["house", "messages", "who_is_home"]`). It tells a caller whether the house is empty, so a caller
  confirmed by the PIN alone gets the same "voice match as well as your PIN" answer and retry as for
  house control. Other look-up topics are unchanged.
- **`phones` in `/api/v1/voice` tells house and outside apart for the main voiceprint.** A first
  enrolment on the voice set-up line is recorded as `"outside"`, not `"house"`. The voiceprints table
  gains a `line` column, added on start; existing voiceprints count as `"house"`.

## [0.11.0] - 2026-12-06

### Changed: voice AND PIN for the serious things

- **New setting `voice_two_factor`** (default `["house", "messages"]`): what needs a real voice match
  and the keypad PIN on the same call. Since 0.10.0 a PIN standing in for a near-miss voice marked the
  caller verified, so a PIN alone could reach house control. Now such a caller is refused house control
  and messages ("for that I need a voice match as well as your PIN; please try the words again") and can
  retry the voice check for the same person; a pass then counts with the PIN already given. They still
  count as recognised for leaving a message and being put through. A retry that misses again offers no
  second PIN fallback.
- **Messages need the PIN even from an allowlisted number** while `"messages"` is in the list. An empty
  list gives the 0.10 behaviour.
- Each call records how the caller was verified (`voice`, `pin`, `voice+pin`), and a handover to
  another AVA Agent carries it.

### Added: security events

- A `security` event on the `/api/events` WebSocket and on the Home Assistant bus (stage `security`) for a
  failed voice check, a wrong PIN, a lockout starting, a pass by PIN fallback, and house control from an
  outside phone: kind, person, call id, the caller's last 3 digits, the action and the time. No PINs or
  full numbers. See docs/API.md. Home Assistant automations can turn them into phone notifications; there
  is no separate notifier.

## [0.10.1] - 2026-12-06

### Added

- `/api/v1/voice` lists each person's enrolled phones in `phones`: `"house"` for the main voiceprint
  and `"outside"` for one from the voice set-up line. `enrolled` is unchanged, so older dashboards
  keep working.

## [0.10.0] - 2026-12-06

### Added: voice ID from outside phones

- **A second voiceprint per person.** A mobile sounds different from a house phone, so someone
  enrolled on a house phone could score just under their pass mark from their mobile. Enrolling on the
  new voice set-up line adds an "outside" voiceprint when they already have one, instead of replacing
  it. A voice check uses the person's best voiceprint (against its own pass mark), and a rival in the
  house counts with their best one too. Forgetting a voice clears both.
- **Voice set-up line.** Dialplan mode `enrol` (`ATT_MODE=enrol`, the `[ava-voice-setup]` context in
  the example dialplan) for an AVA transfer destination. It only ever enrols: with no set-up armed it
  says so and hangs up, a wrong code hangs up, and it is never recorded, never falls back to ringing
  the house and never gets internal mode.
- **PIN when the voice just misses.** On AVA calls, when the words are right but the voice doesn't
  match, a person with a PIN who isn't locked out is asked for it. The right PIN passes the check
  ("confirmed by their PIN"); a wrong one fails it.

### Changed

- **The challenge words are said slowly, twice:** "To check it's you, please say these words after
  me. golden, tractor, one, one, two, nine. Once more: golden, tractor, ...". The prompt counts as
  finished after 1.2 s of quiet (was 0.5 s), so the pauses between words don't end it.
- `voice_start` and `pin_start` return a `speak` line for AVA's tool speak field.
- AVA keeps no tool history between turns: `verify_caller` while a voice check runs gives
  `voice_result`, and `read_messages`, `house_control` or `verify_caller` while a PIN check runs give
  `pin_result`.
- **After-call messages:** a call's words are only kept as a message when the caller asked to leave
  one. The AI offering to take a message, or the caller asking to hear theirs, no longer saves the
  transcript as a message.

### Fixed

- ARI could answer 422 when the listening bridge was set up before the new snoop channel entered
  Stasis. Adding the channels is retried (up to 20 times, 50 ms apart).

## [0.9.1] - 2026-12-05

### Added

- **`GET /ava/briefing?uid=`** for an AVA pre-call lookup: the concierge greets a house phone or a
  verified caller with today's weather, today's calendar (bin day) and how many new messages there are.
  Anyone else gets an empty briefing. Each part waits 3 s at most and is left out if it fails.
- **Back to reception keeps the verification.** `/ava/route` with `agent=reception` returns the
  caller's usual Agent, and a verified caller stays verified.

## [0.9.0] - 2026-12-05

### Added: handover to the concierge and house control

- **`/ava/route` hands a call over mid-call.** With `agent=concierge` or `agent=house_control` and
  `from_uid` (the earlier leg's call id), it returns that Agent for house phones, and for a caller who
  was verified by voice (and PIN) on the earlier leg from the same number within 30 minutes. Their
  verification carries over, so `look_up`, `house_control` and the new tools keep working without a
  second check. Anyone else gets their usual Agent: a handover never gives more than the caller had.
  The Agent names are `ava_agents` keys `concierge` and `house_control`.
- **`announce`**: a short announcement (200 characters at most) on the home's speakers. It fires the
  Home Assistant event with stage `announce` (`message`, `where`); an HA automation speaks it.
- **`shopping_list`**: add, read (up to 10 items, spoken as a sentence) or remove items on the Home
  Assistant shopping list (`todo.*`; `shopping_list_entity`, default the first list named "shopping").
- Both are MCP tools, for house phones and verified callers only (the `look_up` rule, in code). Test
  calls change nothing.

## [0.8.0] - 2026-12-05

### Added: information for the household

- **`look_up`** answers in a sentence or two from this home's Home Assistant: the weather (today,
  tomorrow, a weekday, a date or the week, from `weather.get_forecasts`), what's on the calendar
  (`calendar.get_events`), who's home (`person.*`), other entities you list (such as bin day) and
  share prices on a watchlist (empty by default; Yahoo's free chart API, about 15 minutes delayed,
  cached 5 minutes, only the ticker is sent).
- **Only for the household.** House phones and callers who passed voice ID can use it; anyone else is
  told politely it isn't available. The rule is in code as well as the prompt. A verified caller can
  now be told who's home.
- New config keys, all optional: `lookup_weather_entity`, `lookup_calendars`, `lookup_entities`,
  `lookup_stocks`. `look_up` is also an MCP tool for AVA.

### Fixed

- **One message per call, not two.** When the model called `take_message` again (often as the caller
  said goodbye), a second message was saved. The second call now updates the first: what the caller
  added is appended, a new callback number replaces the old one, and nothing is announced twice.
  A message for a different person is still its own message.

## [0.7.3] - 2026-12-05

### Fixed

- **Voice ID waits while the caller repeats the words.** A pause before the digits ("pink koala ... eight nine two
  seven") ended the answer early, so a right answer failed as "wrong words". A challenge answer now runs until
  1.5 s of silence, on calls answered here and on AVA calls.
- **A failed word check logs what was asked and what was heard**, so a wrong-words failure can be checked.

## [0.7.2] - 2026-12-04

### Fixed

- **AVA calls that skipped the route lookup are logged too.** AVA's message Agent after an unanswered transfer
  runs as a new call: it now goes on the dashboard and its message is kept like any other. A repeated end-of-call
  webhook is ignored.

## [0.7.1] - 2026-12-04

### Fixed

- **A missed AVA message waits for live calls.** Filling it in from the transcript runs on the same LLM, which
  slowed a live call's reply to six seconds; it now waits (up to ten minutes) until no call is in progress.
- **The call shows its message.** A call whose message was saved after it ended now shows as a message on the
  dashboard, with who it's for, keeping its real end time.

## [0.7.0] - 2026-12-04

### Added: skills for an AVA voice agent

Off unless `skills_port` is set and the token file exists. See "Skills for AVA" in the README.

- **Call routing.** `GET /ava/route` picks the AVA Agent for each caller class (house phone, allowlisted,
  unknown, withheld, after hours) or `block`. If the attendant can't be reached, the dialplan falls back to
  a message-only Agent.
- **MCP tools** over Streamable HTTP on the same port: `take_message`, `read_messages`, `house_control`,
  plus voice ID and keypad PIN. Each is keyed on AVA's call id from the request metadata, and the attendant's
  usual guards decide: made-up names and messages are refused, unheard callback numbers are unverified,
  outside callers get no house control. A saved message tells the model not to promise a callback.
- **Voice ID and PIN on AVA calls** through FreePBX's ARI: a snoop channel into externalMedia RTP for the
  spoken challenge, keypad digits from ARI events. Fails closed; two tries per person per call.
- **Call log.** AVA's post-call webhook puts the call on the dashboard with its transcript.
- **No lost messages.** When a call talked about a message but none was saved, the model fills one in from
  the transcript after the call (same guards, and who it's for when the call named one person); otherwise
  the caller's own words are kept as an unconfirmed message.
- `/api/status` reports the skills server under `skills`.

## [0.6.0] - 2026-12-03

### Changed: stronger voice ID

- **Longer challenge.** Six random words ("purple wombat seven four two nine", about four seconds) instead of
  four: a short stretch of speech gave an unsteady voiceprint.
- **Not like anyone else in the house.** The caller must sound closer to the person they say they are than to
  every other enrolled household member, by `voice_margin` (0.05).
- **A pass mark for each person.** Someone whose enrolment sentences matched each other closely must reach a
  higher score (their consistency less 0.1, at most 0.7); `voice_threshold` is now the floor. The API's voice
  summary gives each person's `pass_mark`.
- **Answer straight away.** The challenge must be started within `voice_answer_within` (3.5 s), which makes
  lining up a recording harder.
- **PINs on the keypad only** unless `pin_spoken` is turned on: a PIN said aloud can be overheard.
- **Messages from an unlisted number need the PIN too.** A voice alone reads messages only from a number on the
  allowlist; house control always needs voice and PIN.
- **Failed checks are announced:** a `voice_failed` Home Assistant event with the person's name and the number,
  so an automation can tell the household.



### Fixed

- **A message saved before the caller had said it** no longer gets an awkward extra model round ("I need
  to take down the message exactly as you say it…"). The attendant now asks straight away, in a fixed,
  pre-spoken line: "Sure. What would you like me to pass on?" (`ask_message_prompt`).

## [0.5.0] - 2026-12-03

### Added

- **Test calls from the dashboard** (`POST /api/v1/test-call`). A scripted caller is played into the
  attendant over its own AudioSocket port, so speech recognition, the model and the voice run as on a
  real call, and every reply is measured. Nothing is done for real: no transfer is dialled, no message
  saved, nothing announced, no house control sent, and the call log and learning are untouched.
  Refused while a real call is in progress.
- **One timing line per reply** in the log (and in the test-call report): how long the attendant waited
  for the end of speech, how much later the words were ready, when the first sound went out, and so
  how long the caller really waited. The old line always said 550 ms, even when the wait was longer.

### Changed

- **"Can I speak to Alex?" no longer goes to the model.** The attendant asks for the caller's name
  straight away (or puts them through at once when it already has it), with exactly the same checks as
  before. On real calls this took three model rounds and 3 to 4 seconds before the caller heard
  anything. Messages, questions, after-hours calls and anything else still go to the model.
  `fast_transfer` turns it off.
- **Speech recognition starts at the caller's first pause** (`stt_early_ms`, 200 ms), so the words are
  ready when the pause turns out to be the end of their turn.
- **The attendant waits longer when the caller clearly hasn't finished** ("my phone number is", "and",
  half a phone number), up to `turn_extend_ms` (1.2 s) more, instead of answering mid-sentence.
- **The first words of a reply are spoken sooner.** The opening clause ("Sure thing,") goes to the
  voice while the rest of the sentence is still being written (`first_clause`), and each sentence is
  synthesised as soon as it's written rather than when the one before it finishes playing.

## [0.4.1] - 2026-12-01

### Fixed

- **Installing a dashboard update from the updater failed every time** with "No module named dashboard"
  and rolled back. The dashboard's settings check runs as its own user, but the release was unpacked
  into a root-only temporary folder. The unpacked release is now readable by the service users.

## [0.4.0] - 2026-12-01

### Added

- **Caller notes.** After an outside call the model writes a short note against the caller's number
  from what they said; the next call from that number gets it as background. It never grants
  anything (caller ID can be faked), instruction-like sentences are dropped, and the household can
  edit (then it's never overwritten) or forget a note. Notes unused for a year are removed.
- **How each number sounds.** The caller's speaking level, the line's echo and its delay, the noise
  and how long they pause are saved per number and blended over calls, so barge-in and end of
  speech start already tuned; new numbers start from what the line itself has taught it. A
  remembered level only ever lowers the barge-in gate; it never marks speech as background.
- **Rules the household approves.** A nightly review (`review_time`, 03:30) reads the day's calls
  and suggests up to three rules, each with its reason and the calls behind it. Only approved rules
  reach the attendant (at most 20), and rules about transfers, permissions, security or the house
  are refused. The household can add its own rules.
- API `/api/v1/learning/...` for the dashboard's Learning page; settings `learn_callers`,
  `learn_lessons`, `review_time`. Notes and reviews use their own llama slot (`learn_slot`) so the
  attendant's prompt cache stays warm, and a review waits for any live call to finish.

## [0.3.1] - 2026-12-01

### Changed

- **Barge-in learns each call instead of using fixed levels.** Callers could rarely talk over the attendant:
  a fixed level of 900 meant a quiet line (a mobile in a car) never counted. Now every call learns its own:
  - the echo of the attendant's own voice: how late it comes back and how loud, compared with what was just
    said, so the gate follows the reply word by word and drops away in the gaps between words;
  - the line's noise while listening (a car, a windy street);
  - how loud this caller talks: once heard, the gate never asks for more than half of that, as long as it
    stays clear of the echo, so a soft-spoken caller can interrupt without shouting.
  Half a second of speech used to be needed to interrupt; now 300 ms.
- **End of speech adapts to the caller.** Someone who pauses mid-sentence (reading out a number, searching
  for a word) gets up to twice as long before the attendant decides they've finished.
- `barge_rms` now defaults to 0 (no extra minimum); `barge_echo_factor` is kept for older configs but the
  learnt echo replaces it. New `barge_echo_margin` (default 2.0): how far above the expected echo the caller
  must be. The log shows the learnt echo ratio and delay on each barge-in and after each reply.

## [0.3.0] - 2026-11-30

### Added

- **Install updates from the dashboard.** `updater.py` (standard library only) runs as root from
  `nec-ai-attendant-updater.path` when the engine drops a request in
  `/var/lib/nec-ai-attendant-updater`. It downloads the GitHub release, checks it against
  `SHA256SUMS`, backs up the files, database and config to `/var/backups/nec-ai-attendant` (keeps
  five), installs, checks the config, restarts and waits for the new version to answer. If any step
  fails it puts the backup back and restarts the old version. Works for the engine and the
  dashboard. The engine refuses to start an install during a call.
- API: `GET`/`POST /api/v1/updates/install`, `POST /api/v1/restart` (refused during a call),
  `GET /api/v1/homes` and `PUT /api/v1/homes/{key}/token` (see docs/API.md).
- **Most of the config can now be set from the dashboard** and is stored in the engine's database,
  overriding the config file: household and home names, the directory, the operator extension,
  greetings, recording notice, pronunciations, other homes, voice ID security, the language model's
  address, name and slot, the speech-to-text model, speaking speed and call log retention.
  Changing the speech-to-text model takes effect after a restart; the status says so.
- Other homes' tokens can be pasted in the dashboard. They're written to
  `/var/lib/nec-ai-attendant/homes/<key>.token` (mode 600) and never returned by the API.
- `install.sh` installs the updater and its units. Releases now include `SHA256SUMS`.
- `INSTALL_NO_START=1 ./install.sh` installs without the self-test and without starting the
  attendant, for moving over from another install while it keeps answering.

### Fixed

- A home listed in the config file without `ha_token_file` now uses the token saved from the
  dashboard (`homes/<key>.token` next to the database) instead of staying off.
- The release tarball now includes `voiceid.py` (0.2.0's was missing it; install from git was fine).

## [0.2.0] - 2026-11-30

### Added

- **Voice ID.** Household members enrol by phone: the dashboard arms a set-up with a one-time code,
  they dial the attendant from a house phone and repeat six sentences. Only a voiceprint is kept
  (512 numbers from a CAM++ speaker model run offline with sherpa-onnx), never audio.
- On outside calls a caller who says they are an enrolled member is checked with random challenge
  words and their voice; once verified they can hear their new messages (`read_messages`), and with
  their PIN (keypad or spoken, PBKDF2-hashed) control the house. Failed checks lock that person
  for an hour after `voice_max_fails`. Locks, alarms, garage and gates stay blocked for everyone.
- Voice ID API: `/api/v1/voice`, enrol, cancel, delete, PIN (see docs/API.md).
- **Other homes:** `other_homes` in the config lets house phones (and verified callers) reach another
  home's Home Assistant through `house_control`'s `home` argument, and runs an announce script there
  for chosen call stages. A home stays off until its token file exists.

## [0.1.0] - 2026-11-29

First public release of the engine that has answered a family's home phone since November 2026.

### Added

- AudioSocket and FastAGI service for Asterisk: answers, transfers to house extensions, takes
  messages and falls back to ringing the house.
- Local speech: faster-whisper speech-to-text, Kokoro or Piper voices, streaming replies from an
  OpenAI-compatible LLM with tool calls and a prompt cache.
- Tone, TV and echo guards, barge-in, and a hold-back so the attendant never says it's putting a
  caller through before it knows their name.
- Quiet hours, an allow list ("always put through") and a block list.
- Call recording through MixMonitor with retention, served over the API.
- SQLite call log, turns and messages, and the HTTP API with live events for the dashboard.
- Home Assistant events for announcements and notifications.
- Fully offline at run time; an update check runs only when asked.
- Polite, professional manner: pet names, laughter and dashes are removed before speaking.
