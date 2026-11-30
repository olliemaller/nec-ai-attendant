# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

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
