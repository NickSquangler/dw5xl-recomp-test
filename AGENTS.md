# AGENTS.md — Dynasty Warriors 5 Xtreme Legends native port

Static recompilation of **Dynasty Warriors 5 Xtreme Legends** (PAL SLES_538.60) to a native Linux executable with
**PS2Recomp** (MIPS R5900 → C++), Vulkan paraLLEl-GS renderer. Goal: XL fully playable natively, including XL's
**Load Original** (DW5 disc), movies included. GitHub: TheSlackbringer/dw5xl-recomp.

## This fork's goal (NickSquangler/dw5xl-recomp-test, owner decision 2026-12-14)
This fork runs the US disc (SLUS-212.99) on Windows and aims **better than a PS2, not a copy of one**: use a modern
PC (many cores, a big GPU) for speed and visuals. Where the rules below ask for exact PS2 behaviour, this goal wins:
- **No cycle-exact hardware timing where the game does not need it.** VU1/VU0 programs may run as plain native
  math (results at once, as PCSX2's fast paths do); the exact-timing path stays as a switch for comparisons. What the
  game visibly depends on (flags, Q, XGKICK order, data it reads back) must still come out right: check differences
  against the exact path and PCSX2, and fix what the game shows.
- **Use more cores:** independent work (VU1 batches, texture loading) may run in parallel; results keep the game's order.
- **Modern rendering is a goal,** not only a scaled-up PS2 GS: the planned renderer takes the game's models,
  textures and camera and draws them with modern techniques (per-pixel lighting, shadows, anti-aliasing, longer
  draw distance). Spec first, the owner approves.
- **Build on open source before writing from scratch** (owner, 2026-12-14): prefer licence-compatible projects
  (GPL-3.0-compatible: MIT, BSD, Apache-2.0, GPL), name them in THIRD_PARTY.md. Granite (MIT, already a dependency
  of paraLLEl-GS) has a scene renderer with clustered lights, shadows, SSAO, TAA/SMAA/FXAA and HDR; PCSX2 (GPL-3.0)
  is the reference for fast VU paths and the GS; RT64 (MIT) is the model for an N64-style modern renderer.
- "Performance changes must give identical output" applies to changes meant to keep the picture; changes made for
  speed under this goal list what may differ and are checked against the exact path and PCSX2 instead.

### Modern PC port (owner decision, approved 2026-12-16)
The fork is a **modern PC port of the game, not a PS2 emulation**. Where this section and an older rule disagree,
this section wins.
- **Correct means the game plays right:** its rules, stages, characters, saves, story and movies work as designed,
  and it looks and sounds good on a PC. Matching a PS2's output is not a goal. PCSX2 and the exact path are
  references for finding bugs and for telling a port bug from the game's own behaviour, not the target.
- **Model hardware only where the game can tell the difference.** Emulated hardware the game cannot observe is a
  cost to remove, each piece with its own spec: VRAM as the store for pictures and textures, the GS packet stream as
  the renderer's interface, VU1 programs whose output is rebuilt natively, field-based presentation.
- **GPU over PS2 architecture (owner 2026-12-16).** Whatever can leave the PS2's path (VU1 program, GIF packet, GS
  front end, CPU vertex work) and run on the GPU should, even when that needs more VU1 programs decoded.
- **One renderer.** The native renderer is the product. paraLLEl-GS is a fallback being retired: every draw it
  still takes is a bug to close, not a path to keep in step.
- **Presentation may change:** UI, textures, depth, sound, camera and controls may be replaced with modern ones.
  Gameplay logic and data stay the game's own; a change to how the game plays is the owner's decision per feature.
- **Performance comes first, and is measured.** Before an accuracy path is removed, a profile shows what it costs;
  the spec lists what may differ afterwards. No removal on a guess.
- **Switches converge.** A finished feature becomes the default and its old path is deleted once the owner agrees.
  Default-off switches are work in progress, not a resting state. The exact VU path stays, as a test oracle only.
- **Unchanged:** the hard rules (test criteria, no timing workarounds, logs, spec approval, long series, push
  permission), nothing game-derived in Git, the release rule, "decisions belong to the user", and portability
  across PCs.

Read first: this file → `notes/issues/README.md` (local: index, "Waiting for you", working agreement) → the current
issue's `spec.md` and `work.md`. Setup/build commands: `notes/PROJECT_SETUP.md`. Look-ups (repo map, debug switches,
Ghidra, PCSX2, record/replay, pitfalls): "Reference" at the end of this file. History only: `notes/BRINGUP.md`,
`notes/CLAUDE_HANDOFF.md`.

## Hard rules (2026-10-19 — after an agent weakened tests to make them pass)
- **Never change a test's pass criteria** (thresholds, tick windows, run mode) to make it pass. Changing criteria is
  a spec change: the user approves it first. A failing test is reported as failing.
- **No timing workarounds:** no delays, sleeps or knobs tuned to one game routine or one machine. Fix the root cause.
- **Every claimed result names its log** (`notes/issues/tests/out/...`). "Passes" means the run has finished.
- **Only the user approves a spec.** Write "approved" only after the user said so, with the date.
- **Long test series only on the user's yes (2026-11-13).** After a change a session runs only the unit tests,
  the go (`run.py go`) and the issue's short check: at most 3 game runs and 10 minutes together. Anything longer is a long
  series, whatever a spec calls it. If you think one is worth running (usually at a milestone that changes
  behaviour, not one that only removes or tidies code), ask in one line: what it would show that the short checks
  do not, how many runs and minutes, and whether you recommend it. Run it only when the user answers yes, that one
  time. Without a yes, skip it: write "full series not run" in the report and carry on; it blocks no commit. Never
  start, queue or wait for the PC for a long series before that yes, and add no repeats beyond what was agreed.
  This wins over every spec's test plan, approved ones included.
- **Pushing requires permission:** push only after the user agreed to that push.
- Changes to `notes/` are tracked in its own local git repo (`git -C notes log`); commit your notes changes there.
- Before relying on the game files, `notes/tools/check_game_files.sh` must pass (they must match the player's disc).

## Working agreement (2026-10-16)
1. **One folder per issue**, `notes/issues/NNN-short-name/` (local, never committed; templates in `notes/issues/`):
   - `spec.md` — what the user and you agreed. Copy `notes/issues/TEMPLATE-spec.md` and fill EVERY section:
     what the user sees; background (facts with numbers, what is ruled out); how to reproduce; **recommended fix**
     (step by step, why it works, expected result); **native vs emulation** (a header line plus a section: which
     parts are native code, which stay emulated, anything moving between them); **main risks** (what could go wrong
     or need a user decision, and what then); alternatives considered (and why not); measurable pass criteria;
     the automated test; the 1–3 manual checks that require human judgement; out of scope. Plain words, no
     unexplained jargon. Examples: issues 001 and 002.
   - `work.md` — stop/go milestones (not in the spec), all your findings, progress, measurements, conclusion, fix
     (commit) and history, kept current. Findings never live only in chat.
2. **Spec approval before any work.** Draft the spec (fact-finding needed to write it is fine); the user approves.
   Push back with reasons when you think a spec is wrong; the user decides and can overrule. No fixes or experimental
   code changes without an approved spec. While away, the user can allow work on an unapproved spec — explicitly.
3. **A test per issue, written first, and the cheapest one that shows the bug (2026-11-11, issue 065):** a unit test
   (CTest) where the bug can be shown without the game; otherwise a reading of the go's runs (`tests/go.py`); a new
   game run only with its reason in the spec. `notes/issues/tests/issue_NNN_*.py` prints PASS/FAIL and must FAIL on
   the bug before the fix (where measurable). Runner: `notes/issues/tests/run.py NNN|go|area <name>|list`; helpers and
   routes in `tests/dw5test.py`. Closed issues keep their tests: they run by name or by area, not day to day.
4. **Testing by change (2026-11-11, issue 065: the game is run only to check performance):** after every change run
   the unit tests (`ctest`), Python unit tests and static checks. For performance run **the go**, `run.py go`: the
   unit tests, then three timed runs of the compiled program (the Opening at 4x from a cold start; the Lu Bu fight at
   4x from its save state, a timed minute and a short untimed tail; the Opening at 1x). About 5.5 minutes after a
   compile, seconds for the same program again. Run an old game test only for the area you are changing
   (`run.py area <name>`; `run.py area` lists the groups) or when the user asks, and before a release.
   In the Linux cloud run `ctest -E 'setup_build|state_archive|vu1_lift'` (owner 2026-12-15: the first two fail on Linux only and pass in the Windows CI; vu1_lift needs the PAL disc's SLES_538.60, which the owner does not have).
   CI (owner 2026-12-15): Windows build and tests only (`.github/workflows/build.yml`, pushes to main and `ci/**`, no game data); push a work branch as `ci/<name>` (with the owner's yes) to have it built.
   **No full tier any more (owner 2026-11-03: too long, too many tests).** After fixing at least three specs,
   recommend a standard-tier run and ask the user directly before running it. Never start a tier without the user's
   explicit approval or request. There is no automatic broad-suite
   requirement before commits, pushes or manual test sessions. Test thresholds, tick windows, repeats and pass
   criteria stay unchanged; report failures and incomplete runs honestly, with logs. Manual checks cover the spec's
   short manual-validation list. Test window: `run.py window NNN ...` (full logging filed under the issues).
   Normal play: `run.py play`.
5. **Commits and pushes:** one local commit per fixed issue ("Fix #00N: …") when it is ready for manual validation.
   Push only after the user confirmed the issues in the batch and agreed to the push. Other commits only on command.
6. **Stop/go:** split big work into milestones in `work.md`. User present: a two-line status per milestone, and an
   immediate report (with the alternative) when an approach doesn't pay off. User away: keep going, log milestones.
7. **While the user is away** you may: work on approved specs in the agreed order; run automated tests off-screen;
   update `work.md` and the index; make local per-issue commits; capture PCSX2 references (headless); create NEW
   issues (draft spec + findings) — but not fix them. Wait for the user for: fixes without an approved spec, spec
   changes, pushing, any visible window or desktop action, deleting outside your scratch space, downloads/installs/
   system settings, turning the PC off (only when asked that time). Stuck: write it under "Waiting for you" and
   continue with the next approved issue.

## Rules
- **NEVER ASSUME — ask the user, with a recommendation.** Need something opened, switched, installed or done
  (a Ghidra tab, a PCSX2 screen, a file), or unsure what the user has or wants: ask what, why, and what you recommend.
- **Decisions belong to the user:** scope, requirements, priorities, library/function/graphics behaviour choices,
  native-vs-emulation direction. Present 2–4 options with a recommendation; research and diagnosis may continue while
  waiting, applying the choice may not. A request to fix something is not agreement with a particular approach.
- **Native over emulation;** model hardware only where the game can tell the difference (see "Modern PC port"). Prefer the game's own SDK code over runtime
  HLE stubs. Find root causes; no workarounds that paper over symptoms. Survey existing approaches before inventing.
- **Performance changes must give identical output** (same frames, same sound) when they are meant to keep the
  picture; changes that remove an accuracy path under "Modern PC port" list what may differ in their spec instead. The go (issue 065) times the game at
  4x and at 1x and checks the `[output] scale=` line of its runs itself. Every other test run is at **1x**: it passes
  `PS2X_GS_SCALE=1 PS2X_GS_SSAA=1` and you check the `[output] scale=1x` log line.
- **Exact saved-frame comparison (2026-10-22):** Use `tools/debug/compare_frames.py` for renderer/shader,
  VU graphics math, framebuffer/presentation changes, optimizations/refactors in those paths, and visual-regression
  investigations. This is a targeted visual debugging/correctness check, not a requirement after every change.
  Compare a small set of corresponding before/after frames covering the affected scene, with the same input/frame,
  machine/GPU/driver, output kind and settings (Vulkan, scale=1, SSAA=1). For renderer changes, replay the same saved
  GS recording in both builds. For game/VU changes, capture matching output from each build so the changed code
  actually runs; replaying an old GS recording bypasses those changes. If matching evidence is unavailable,
  record the comparison as pending and explain why; unrelated frames cannot establish output equality.
  Output-preserving optimizations/refactors must be IDENTICAL. For intended graphics fixes, inspect the heatmap
  and explain the expected differences against the approved spec. Record the report, heatmap and capture details
  in the issue's work log; use `--context` to check declared correspondence. See `tools/debug/compare_frames.md`.
  FPS/frame-time measurements assess performance; profilers locate costs and waits. This tool compares pixels,
  not FPS. Capture images separately from timing runs: saving frames can itself cause stutter. Do not require this
  comparison for documentation, packaging, CI, launcher-only, audio-only or other changes unrelated to rendered
  output. It does not automatically trigger a full gameplay suite or replace existing sound/gameplay checks.
- **Function-map and generated-code validation (2026-10-24):** Use `tools/debug/validate_function_map.py`
  when changing function maps, Ghidra exports, entry-point configuration, or recompiler logic affecting
  boundaries, branch exits or delay slots. Also use it during missing-target or omitted-instruction
  investigations. Check edited maps before regeneration; audit corresponding generated output afterwards.
  Record the selected passes, findings and coverage limits in the issue's work log. Unrelated changes,
  ordinary play and FPS profiling do not require it. See `tools/debug/validate_function_map.md`.
- **Selected SDK binding reviews:** Use `tools/debug/audit_bindings.py`
  when investigating a suspected SDK replacement error or reviewing changes
  to binding selection, arguments, returns, memory/state effects, callbacks
  or ownership. Audit only the relevant bindings and questions.
  Establish original expectations independently and cite the evidence.
  Record the report, checked cases and remaining uncertainty in the issue's
  work log. Missing evidence remains unresolved; a clean report does not
  prove complete behavioral or gameplay equivalence.
  Ordinary play, FPS profiling and unrelated changes do not require an audit.
  See `tools/debug/audit_bindings.md`.
- **GPU renderer only** (Vulkan/paraLLEl-GS) for development and tests; no CPU-renderer work unless asked.
- **The port is not specific to one machine.** Keep fixes portable across supported hardware and the
  planned Linux/Windows targets. The test machine's CPU/GPU are test equipment, not product requirements. Label
  performance measurements with their test hardware; do not generalize one machine's timings or introduce
  machine-specific fixes. Correctness is defined by "Modern PC port" above: the game plays right; PS2 behaviour is the reference for finding
  bugs, not the target. (Portability requirement, 2026-10-18.)
- **The user's desktop is off limits:** never send synthetic input to it, never screenshot it (use frame dumps),
  never unlock it, never edit `~/.config/PCSX2`. Visible windows only for a manual test session or when asked.
- **No verbose-log builds in the user's windows (2026-11-11):** never open a visible window for the user from a build
  with `PS2X_ENABLE_AGRESSIVE_LOGS=ON`: the whole game runs in slow motion while the FPS and VSync counters still
  read 50, and timed tests are off too. The default is OFF since 2026-11-11, but a build folder keeps the value it was
  configured with: check its `CMakeCache.txt` before a window or a test run (`dw5test.py` refuses such a build).
- **Game runs and builds go through the slots (2026-11-11, issue 064; replaces "one game at a time"):**
  `notes/issues/tests/slots.py` shares the PC between sessions and between the ports (DW5 and DBZIW use the same
  slots). `alone`: a run that measures time (FPS, late fields, frame times, hitches, sound gaps) has the PC to itself.
  `beside`: runs that only check results (pictures, crashes, save states), up to 4 at once. `build`: one build at a
  time, at low priority, never during an `alone` run. A run waits for its slot; it does not fail. Tests take their
  slot in `dw5test.py` (`alone` unless the test's file is in `dw5test.SIDE_BY_SIDE`; a test joins that list only
  after its pass criteria were read for anything timed). By hand: `slots.py alone|beside|build -- <command>`;
  `slots.py status` shows who holds what. Never start a game or a build around the slots, and never ask for `beside`
  for a run whose result depends on time. Each session works in its own worktree and build folder.
  No builds or test runs while the user has a window open (`run.py play|window` take the whole PC; a game started by
  hand makes every run wait). Tests use the silent sink `dw5xl_codex_tests`; live play uses the default output.
  Never change audio defaults or route other apps.
- **Downloads need explicit permission** (name, source, size).
- **Nothing derived from the game in Git:** no game files (`game/`, `discs/`), Ghidra DBs, generated or lifted C++
  (`recomp/*/output/`, `recomp/dw5xl/vu1/`), frame dumps, captures, microcode `.bin`, screenshots. Scan before every
  commit/push. Hooks in `.githooks/` (`git config core.hooksPath .githooks`); never bypass them (`--no-verify`).
- **Releases (2026-10-19, issue 011 v5):** a release contains only our code and freely licensed
  tools (the builder: wizard, recompiler, sources, compiler) — never the compiled game, disc files, an ISO,
  generated or lifted C++ or any other game-derived file. The player's PC builds the game (PS2Recomp is GPL-3.0; a
  shipped game binary would break it). Shipping the compiled game only with written permission from PS2Recomp's
  authors. Releases are published only by the user.
- **Commit identity:** author/committer `TheSlackbringer <15327900+TheSlackbringer@users.noreply.github.com>`;
  end messages with `Co-Authored-By: Claude <model> <noreply@anthropic.com>`. Call our renderer fixes "runtime
  patches" (`vendor/`). `external/PS2Recomp/` is vendored: runtime changes are ordinary commits here.
- **Use the Ghidra MCP whenever you can** (`mcp__ghidra__*` tools: decompile, xrefs, strings, renames/comments)
  for reverse engineering; call `get_program_info` first. Headless only when the MCP is unreachable (GUI closed),
  for batch jobs, or for parallel agents — always on a copy (see Reference → Ghidra). If the needed program is not
  the active tab, use `ghidra-bethington` with `program=`; for another project, switch with its `open_project`
  (Reference → Ghidra).
- **Parallel agents** get self-contained briefs and do analysis/patch-writing in their own worktree or scratch dir
  (Ghidra on their own copy); one integrator builds and runs the game. Each worktree gets its own `app/build-<task>`.
- **Never delete build dirs containing `_deps`;** no `rm` with bare shell variables (use `"${VAR:?}"`).
- Keep `AGENTS.md` current when rules or the way of working change. Check usage
  before expensive batches; at ≤10 % left, checkpoint (`work.md`, index) before continuing.

## Essentials
- Build: `notes/issues/tests/slots.py build -- cmake --build app/build` (all), `--target dw5xl` (game); the slot
  keeps a build out of other sessions' timing runs. Regenerate code: `tools/regen.sh main|ovl00|…`
  (needs the player's disc in `game/dw5xl/`). CTests: `cd app/build && ctest`.
- After a change: the unit tests, then `run.py go` for performance (testing rule above; `run.py go --replay` plays a
  program's runs again). A game test by name or area only for the code you are changing: `run.py NNN`,
  `run.py area <name>`. The old tiers `run.py quick|standard` remain (no full tier, owner 2026-11-03); recommend the
  standard tier after at least three fixed specs and ask the user before running it.
  The long fights: `slots.py alone -- tools/heavy_battle_test.py` (no frame dumps when measuring timing).
- Unsure how the original looks or behaves: compare with PCSX2 first (`tools/pcsx2_reference.py`), then ask the user
  for what screenshots can't show (feel, sound timing).
- Debug code: `DW5XL-DEBUG` (kept, env-gated) and `TEMP-DEBUG` (remove before committing).

## Reference

### Repository map
- `external/PS2Recomp/` — vendored upstream runtime/recompiler plus our runtime fixes (ordinary files; provenance in
  `external/PS2Recomp/DW5XL_VENDORED.md` and `THIRD_PARTY.md`).
  - `ps2xRuntime/` — EE runtime: memory, DMA, VIF, VU0/VU1 (interpreter `src/lib/vu/ps2_vu1_core.cpp`, lifted-code
    support `include/runtime/ps2_vu1_lift.h`), GS front end + Vulkan paraLLEl-GS backend, kernel/syscalls, SDK HLE
    stubs (`src/lib/Kernel/Stubs/`), EE scheduler (`src/lib/Kernel/EeScheduler.cpp`), async device queue
    (`src/lib/ps2_device_queue.cpp`), GIF arbiter + GS worker (`src/lib/gs/ps2_gif_arbiter.cpp`).
  - `ps2xIOP/` — IOP R3000 interpreter running the game's real IRX modules (KOEISND, LIBSD, CDVDSTM, MCMAN …),
    IOP kernel `src/emulator/core/iop_kernel.cpp`, SPU2 model `src/emulator/core/iop_spu2.cpp`.
  - `ps2xRecomp/` — the recompiler `ps2_recomp` (VU0 macro ops: `src/lib/vu_translator.cpp`).
- `recomp/dw5xl/dw5xl.toml` — recompiler config (stubs, entry points, `[mmio]` map, jump tables, `[patches]`).
  `recomp/dw5xl/output/` and `recomp/dw5xl/overlays/ovl0N/output/` — generated C++ (gitignored; `tools/regen.sh`).
  `recomp/dw5xl/vu1/` — lifted VU1 C++ and `recomp/dw5xl/vu0/` — lifted VU0 microprograms (issue 025; both
  gitignored, game-derived), written by the VU translator `app/setup/vu1lift/` (`dw5xl_vu1lift [--vu0]`, run by the
  launcher and `tools/regen.sh`; the only translator since issue 025 Step 6). Its disc inputs (offsets, sizes,
  hashes only) are `app/setup/vu1lift/vu1_inputs.h`.
- `app/` — our executable: `src/dw5xl_pad2.cpp` (pad bridge), `dw5xl_images.cpp` + `ipu_idec.*` (native IPU stills),
  `dw5xl_overlays.cpp` (overlay lifecycle/dispatch); tests in `app/tests/` (CTest).
- `tools/` — `regen.sh` (recompiler + VU translator), `heavy_battle_test.py`, `pcsx2_reference.py`, `gsreplay/`,
  `ghidra_scripts/`, `debug/`.
- Local, gitignored: `game/dw5xl/` (extracted XL disc; run from here; `mc0/`,`mc1/` memory cards), `game/dw5/`,
  `discs/`, `ghidra/` (project dw5xl), `ghidra_iop/` (project koeisnd), `notes/` (issues, evidence, history).

### How our code reaches the game
Generated C++ registers every game function under its PS2 address; calls go through that table. Overrides in `app/src`
register per disc serial (`PS2_REGISTER_GAME_OVERRIDE(..., "SLES_538.60", ...)`), verify the expected instruction,
then `runtime.replaceFunction(addr, fn)`; `runtime.lookupFunction(addr)` returns the original so a replacement can wrap
it. No mid-function hooks. Never patch disc files or generated output by hand.

### Running the game by hand (prefer the issue tests and helpers)
From `game/dw5xl`: `PS2X_GS_BACKEND=vulkan PS2X_HIDDEN=1 PS2X_GS_SCALE=1 PS2X_GS_SSAA=1 PULSE_SINK=dw5xl_codex_tests
PS2X_HOST_INPUT="<tick>:<KEY>:<hold>,..." PS2X_DUMP_DIR=<dir> PS2X_DUMP_EVERY=<n> PS2X_EXIT_TICK=<n>
../../notes/issues/tests/slots.py alone -- timeout <s> ../../app/build/dw5xl ./SLES_538.60 > run.log 2>&1` (the slot:
`alone`, or `beside` for a run that measures no time). Ticks are PAL vsyncs (50/s). Keys: ENTER (Start), X (Cross),
C (Circle), Z (Square), V (Triangle), UP DOWN LEFT RIGHT, Q/E (L1/R1); leave ~100 ticks between menu presses.
Known routes (main menu, Opening, battle resume, heavy fight, defeat): `notes/issues/tests/dw5test.py`.
Timeline: Koei logo 0–200, Start at 400 skips to the main menu (up by ~750).
A host-input script disables real keyboard polling for the whole run: never set `PS2X_HOST_INPUT`/`PS2X_INPUT` for
manual play. Silent sink missing after a reboot: `pactl load-module module-null-sink sink_name=dw5xl_codex_tests`.
Stop a game with `kill <pid>` (never `pkill -f dw5xl` from a shell whose own command line contains that string).
Presented-window timing without touching the desktop: instead of `PS2X_HIDDEN=1`, prefix the game with
`gamescope --backend headless -W 2560 -H 1440 -w 2560 -h 1440 -r 240 --` (example test display; used by
`tools/heavy_battle_test.py` and the 007 test). Frame dumps are the presented frames (`frame_<tick>.png`); contact
sheet: `magick montage frame_*.png -tile 4x4 -geometry 256x179+2+2 -label '%f' sheet.png`.

### Debug switches (env, all optional)
Pacing/perf: `PS2X_STATS` (vsync/s per second) · `PS2X_HUD_LOG` ([hud] fps/vsync/frameMs/maxFrameMs every 0.5 s) ·
`PS2X_LATE_VBLANK` (fields >3 ms late) · `PS2X_VU1_ASYNC_TRACE` (device worker busy/drains per second; "explicit=N"
render syncs = 2 x game FPS) · `PS2X_VU1_CENSUS=<file>` (per-VU1-program runs/cycles/host ns; columns
liftedRuns/liftedHostNs = translated share; resumes filed under the pc they continue from) · `PS2X_VU1_LIFT=0`
(interpret all VU1) · `PS2X_VU1_ASYNC=0` (synchronous device) · `PS2X_GS_ASYNC=0` (GS inline, no worker thread).
VU0 microprograms (`VCALLMS`, issue 025): `PS2X_VU0_LIFT=0` (interpret them) · `PS2X_VU0_LIFT_VERIFY=1` (every
native VU0 run repeated by the interpreter and compared; `[vu0verify]`) · `PS2X_VU0_CENSUS=<file>` (per-program
runs/cycles/host ns + the 4 KB image, game data) · `[vu0lift:hit|miss]` counters give the native share.
Test runs without a silent sink (Windows): `PS2X_MUTE=1` (master volume 0, audio timing unchanged).
Logging: `PS2X_STDIO_DIRECT=1` (stdout/stderr written directly instead of through the background log pump, which keeps
a slow log destination from stalling game threads; for crash hunting, where the pump could lose the last lines; issue 025).
Fork fast mode (issue 100): `PS2X_VU_EXACT=1` runs the exact VU1 programs instead of the fast ones (no PS2 timing: Q/clip/MAC reads take the write the PS2 would show, from a short history; plain FMAC math where flags are unobservable; `PS2X_VU1_LIFT_VERIFY=1` checks fast runs against the interpreter, ignoring the unread MAC/status flags and cycle counts); `dw5xl_vu1_lift_test benchfast <capture prefix> <count> [iterations]` replays captured runs in both and checks they are identical.
Skipped VU1 runs (issue 103 step 5, `PS2X_SKIP_NATIVE_VU1=1`, default off; needs NEW RENDERER): a decoded run whose program has a builder (`ProgramDecoder::build`; DW5: the character program only, `buildCharacterPacket` in `app/src/dw5xl_native_decoders.cpp`) is not executed: the packet the program would send is built from its inputs and goes to the GS with the batch, and the run leaves the CLIP register the program would (the next 0x0050 run reads it); `[native:skip]` (PS2X_STATS) counts skipped runs by kind; `dw5xl_vu1_lift_test skipcheck <capture .bundle or prefix> <count>` plays an F11 capture of every run with the decoded runs skipped and compares what the GS gets from the other runs, the decoded batches and the builder against the program (`PS2X_SKIPCHECK_DIRECT/TRACE/DUMP/SHOW`); unit test `vu1_skip_native`.
Direct meshes (issue 135 step 1, default on with NEW RENDERER, `PS2X_MESH_DIRECT=0` off): a decoded run whose decoder has `direct` (DW5: the character program, `directCharacter`) is not executed and no packet is made: the batch carries the packet's values (`Batch::sent`) and goes to the GS with its 4 header qwords; the VU1 thread makes the GS vertices and triangles from the values (`prepareSent`: strips and separate triangles), `GS::nativeMeshDirect` writes the header's registers, leaves the GS state as the packet would and hands the draw on compact (`GSNativeDraw::compact`: one state, the mesh's `gsVertices`/`gsTriangles`, no per-triangle batch; `expand()` gives whole triangles to a refusing backend, the frame queue and recordings), any other shape gets the packet made (`sentPacket`) and read as before; step 2 (`PS2X_MESH_JOIN=0` off, `NativeRenderer::setMeshJoin`): a decoded batch (not terrain) with the same GS state as the batch queued before it takes that batch's worked-out pipeline state, texture and shader state (`JoinMemo` in `addPrims`; its light and everything from its own vertices stay its own; identical picture; measured gain within run spread, out/135/step2c.log); `[native:direct]` (PS2X_STATS) counts runs by kind, `drawn direct=` and `packetMade=`, `joined=`/`notJoined=` with the reasons (nothing to follow, new group, kind, texture, other state) and `joinedOtherLight=`, and prints the first 3 headers of each reason a run kept the packet path; tests `mesh_direct`, `native_decode` (directChecks, `bench`), `vu1_skip_native`. Night of 2026-12-17: indexed meshes (`PS2X_MESH_INDEXED=0` off: a compact Gouraud draw queues each mesh vertex once and 32-bit indices, `draw_indexed`; not the world kinds); step 3 (`PS2X_MESH_SEGMENTS=0` off): the other decoded kinds' programs run, and at XGKICK the VU1 thread reads their packet (A+D tags and PACKED ST/RGBAQ/XYZF2 strips or triangles) into the batch (`native::prepareSegments`: gsVertices, gsTriangles, `segments`, the packet copy); `GS::nativeMeshSegments` processes the A+D tags, leaves the GS state as the packet would and hands each run of tags with one state on as a compact draw of a part of the mesh (`GSNativeDraw::triFirst/triCount/vtxFirst/vtxCount`); other shapes are read as packets; `[native:segments]` (PS2X_STATS) counts runs by kind, `otherShape`, `taken/draws/asPacket`; batches come from a pool (`native::acquireBatch`) and are queued by `PS2Memory::submitNativeMesh`; the probes read the CPU's time-stamp counter (`waittimes::fastNow`); DW5XL-DEBUG `PS2X_MESH_CENSUS=1`: `[native:meshes]` (strip/list vertices, triangles, distinct) and every 20 s `[native:shapes]` (the decoded kinds' packet tag shapes, counted); step 5a's first part (`PS2X_MESH_VERTS=1`, default off: measured no gain): the VU1 thread makes the renderer's draw vertices and bounds with the batch (`native::buildDrawVertices`, for the offset and Z format of `noteDrawTarget`), the intake copies them (`[native:segments] ... indexed draws' vertices copied/workedOut/otherTarget`); step 6 (`PS2X_UPLOAD_FLUSH=0`, default off: measured no gain): an upload that overlaps only picture records holding nothing does not have the queue drawn (`NativeRenderer::uploadInto`); `[native:uploads]` (PS2X_STATS, DW5XL-DEBUG) counts uploads by what they overlap and `queueDrawn`; step 7 (default on, owner 2026-12-17; `PS2X_RENDER_THREAD=0` off): the renderer on its own thread "gs-render" (`gs_render_stream.cpp`, a wrapper at `GSRasterBackend`: draws and VRAM changes are handed over in order in 256-call chunks, nothing held; pictures, reads, resets and save states wait until all is drawn; a refused native draw is drawn from its triangles there; the backend's lock is held once per chunk through `GSRasterBackend::BeginCalls/EndCalls`; also in gsrender), `[render:stream]` (PS2X_STATS: calls, hand-overs, waits by reason waited/asked), test `render_stream`; step 8 (VU1 thread): the interpreter keeps its decoded instruction tables and lift timing per microcode image (`VU1Interpreter::DecodedImage`, no re-decode at a program swap); a character run drawn direct is decoded and given its packet values in one walk (`characterOnePass`, `ProgramDecoder::decodeDirect`, SSE2 with the compiler's fused multiply-adds mirrored in `madd`; `PS2X_ONE_PASS=0` = the two functions; `mesh_direct` onePassChecks holds both to the same bytes, `DW5XL_BENCH=1 dw5xl_mesh_direct_test` times them); step 9 (default on, `PS2X_FLUSH_BUFFERS=0` off, `NativeRenderer::setFlushBuffers`): a flush copies the queue's vertices and indices once into the renderer's long-lived 8 MB chunks (`Impl::flushPlace`; a chunk is used again after 16 frame-context changes) and every run draws from its offset, instead of a copy per run into Granite's 4 KB pools (a new Vulkan buffer per run above 60 vertices); `[native:flush]` (PS2X_STATS, DW5XL-DEBUG, totals: flushes, runs fit/own, bytes, copyMs, buffersMs, chunks, uploads, reused); native_draw flushBufferChecks; `notes/issues/tests/out/135/phases.py <logs>` averages `[gsphases]` over the battle seconds; tests `native_decode` segmentChecks, `native_draw` partChecks and drawVertexChecks, uploadQueueChecks; helper scripts in `notes/issues/tests/out/135/` (`build.sh`, `battle.sh`, `busy.py`, `map.sh`).
Stage ground (issue 133 M1, `dw5xl_stage_ground.cpp`, US only): at start the 73 stage files' ground grids are read from LINKDATA on a thread (`[stage] index`); the first decoded ground patch (layouts 1/2) whose heights fit exactly one grid names the stage (`[stage] found entry N`; colours are not compared, the game changes some after loading), the game's image table (texture number -> TEX0, US 0x3596D0, checked against the ground section at 0x3596D4 and every patch's TEX0) is read from game memory and the ground is built as 8x8-cell chunks at 3 levels with skirts; M2: PC SETTINGS -> GRAPHICS -> STAGE GROUND GAME/FULL (dw5xl.ini `stage_ground=game|full`, default game; needs NEW RENDERER and WORLD): FULL leaves the near layer's ground patches (Kind::Terrain, layouts 1-4; the far view's layout-0 terrain stays the game's) out and draws the whole stage ground at the first grid patch (Batch::groundLayout 1/2) of each game frame with its camera, state, fitted fog and colour (`native_stage_ground.cpp`, gate in gs_vulkan_backend.cpp `stageGroundTakes`); levels by view distance (every point to 18000, then every 2nd to 30000), edges next to a coarser chunk stitched onto its line, 20-deep skirts only where levels differ; [native:path] `stageGround frames/chunks/triangles/leftOut/noTemplate` and DW5XL-DEBUG `area1/area2/skirt/game` (PS2 pixels) `buildMs`; gsrender `--set stage_ground=game|full` (a replay knows no stage); native_draw stageGroundChecks; DW5XL-DEBUG `PS2X_STAGE_GROUND_COMPARE=1` (every 10th frame the game's patches against ours at PS2 resolution: `[stage:compare]`, `compared/gamePx/covered/depthOk` on [native:path]; `PS2X_STAGE_GROUND_COMPARE_DUMP=<dir>` pictures: green same depth, red game only, blue ours farther, yellow ours nearer), `PS2X_STAGE_GROUND_TRACE=N` (every ground draw of game frames N, N+1: layout, camera, scissor, buffers); tools `tools/stage_ground.py`, test `stage_ground` (`dw5xl_stage_ground_test disc <game> [entry]` on the real files).
Stage objects (issue 136 M1, US): `tools/stage_objects.py list|export|catalogue|previews` reads each stage file's object list (section 6: 0x30 + n x 0x90 bytes, part +0x84 model, rotation by columns, +0x50 position) and model table (section 2: near/far levels, VIF packets in groups of (size, texture number, program starts, 0)) and writes glTF models and stage scenes, the catalogue `textures/<serial>/objects/catalogue.txt` (model shape by position hash, class guess to edit, placements, size, kinds, stages) and preview pictures and sheets (Pillow); game-derived, local only; test `tools/tests/test_stage_objects.py` (synthetic). M2 (issue 136, US): PC SETTINGS row to come; dw5xl.ini `stage_objects=game|full` (default game; DW5XL-DEBUG `PS2X_STAGE_OBJECTS=game|full`): FULL reads the found stage's objects (`dw5xl_stage_objects.cpp` `stageFound`, `[stage:objects]`; gates, breakable and scripted kinds 1/0x1C/0xE/0x22 stay the game's) and draws them at the frame's first near-layer ground patch with its camera, out to the layer's far plane, as GPU jobs (`native_stage_objects.cpp` `buildStageObjectJobs`, `native_objects.comp` in `native_objects_shaders.inc`, `NativeRenderer::addObjects`); the game's near-layer object runs whose model key is the stage's (`Level::runKeys`) are left out (`stageObjectsTakes` in gs_vulkan_backend.cpp); `[native:objects]` (PS2X_STATS); DW5XL-DEBUG `PS2X_STAGE_OBJECTS_COMPARE=1` (every 10th frame the game's object runs against our copies of the same placements: `[objects:compare]`, pictures with `PS2X_STAGE_OBJECTS_COMPARE_DUMP=<dir>`); `dw5xl_vu1_lift_test objectkeys|objectxform` and `dw5xl_stage_objects_test keys` check keys and transforms on a capture; native_draw stageObjectsChecks; test `notes/issues/tests/issue_136_objects.py run|check`.
Battle camera (issue 124, `dw5xl_camera_orbit.cpp`, `dw5xl_widescreen.cpp`): PC SETTINGS -> GAMEPLAY -> CAMERA FREE/FOLLOW (dw5xl.ini `camera_mode=free|follow`, default free); FREE keeps its own direction around the player (running does not swing it), right stick or mouse turn it (issue 115's speed, dead zone, invert Y), L1 eases it behind the character over 0.25 s, a camera the game drives (the player not on the line of sight) stays the game's and FREE goes on from it; the left stick follows it: the camera-angle getter FUN_00147340 (US; found as the view-angle function - 0x140, code checked) answers for camera 0 with the angles of the picture drawn (the movement FUN_001D12C0 turns the stick by them); FOLLOW is issue 115's offset; `[camera:orbit] free= az= elev=` with PS2X_WIDESCREEN_TRACE; test camera_orbit, `notes/issues/tests/issue_124_camera.py`. Issue 134: camera 0's block (US 0x471E20, +0x20 angles, +0x30 eye) keeps the picture's eye and angles for the picture's whole 3D part (the game picks the ground cells from it: FUN_00198F60 US, box of the view's far corners and the block's eye) and gets the game's own back at the 2D start FUN_0013ED70, the picture's end, the next rebuild, pause and battle end; `keptOverwritten=` on `[widescreen:picture]` counts writes to it meanwhile (then kept); test `notes/issues/tests/issue_134_spin.py run|replay|check`.
Draw distance (issue 101 M4, `dw5xl_draw_distance.cpp`): PC SETTINGS -> GRAPHICS -> DRAW DISTANCE NORMAL/FAR (dw5xl.ini `draw_distance=ps2|far`, default ps2 = the game's values untouched); FAR doubles the near layer's fog near/far for camera 0 in single player (stage table 0x319FF0 written around the game's fog step FUN_001CBE00 for that call only, the camera moved at once; far plane = fog far + 1000 = 17000) and the stage objects' detail distances (gp-0x79F8/-0x79FC 3000/7000 -> 6000/14000); the guard measures each frame's display list (two 0x70800-byte buffers, control words 0x44AD00/0x44AD20, measured when FUN_001133B8 switches lists): FAR starts only after a frame with the game's values used <= 50 % and stops for the battle (until FUN_001A2010 sets the cameras up again) when a FAR frame uses > 75 %; with PS2X_STATS one `[drawdist] setting= applied= list peak=% last=% frames= backoffs=` line a second (US addresses; test `draw_distance`).
Effect lights (issue 112, `native_lights.comp`): PC SETTINGS -> RENDERER -> EFFECT LIGHTS OFF/LIGHTS/NEW FIRE (dw5xl.ini `effect_lights=off|on|new_fire`, default off; needs NEW RENDERER); the textures that make light are listed in `textures/<serial>/effect_lights.txt` (game-derived, local: `<HD name> fire|spark|musou r g b strength [note]`, palette hash 0 = any palette; `[native:lights]` at start); additive draws with a listed texture become view-space lights (merged per effect, at most 64, nearest first) lighting the frame's scene before bounce light and occlusion (local falloff, backs dark, fire flickers, a screen-space depth march for their shadows); NEW FIRE leaves the game's flame draws out and ray-marches a noise flame in their place; gsrender `--set lights=on|off effect_shadows=on|off fire_look=game|new` and an "effect lights:" line; `PS2X_EFFECT_LIGHT_TRACE=1` (DW5XL-DEBUG) one `[effect:light]` per light; `PS2X_EFFECT_LIGHT_STRENGTH` (default 1). The ctrl file's `capture` command (DW5XL-DEBUG) starts an F11 capture from a script. Issue 122 (local only, never in Git): with NEW FIRE and `textures/<serial>/flames/flames.txt` (written with its textures by `tools/inferno_flames.py <Inferno - Fire Effects Redux folder> game/dw5xl/textures/<serial>`: torch = MPSTorchFire01, brazier = MPSFireSmall01's flames, 2x resolution/size, Freesia colour) the fires draw the pack's flames as stateless particles (`gs_pack_flames.cpp`, `pack_flame` in native_lights.comp; a drawn flame >= 60 view units half-high is a brazier) instead of the noise volume, which stays where the files are missing (`[native:lights] pack flames ...` at start); gsrender "pack flames: torch N, brazier N"; DW5XL-DEBUG `PS2X_PACK_FLAME_SIZE`, `PS2X_PACK_FLAME_STRENGTH`, `PS2X_PACK_FLAME_VIEW=1` (plain squares); tests `pack_flames`, `tools/tests/test_inferno_flames.py`, `notes/issues/tests/issue_122_packfire.py`.
Sky (issue 114, `native_sky.comp`, `native_sunfx.comp`): PC SETTINGS -> GRAPHICS -> SKY GAME/NEW (dw5xl.ini `sky=game|new`, default game; needs NEW RENDERER); NEW leaves the game's sky quad out (the first draw into the scene buffer after its clear sprite: STQ triangles of a 256x256 PSMT8 texture covering the scissor; later full-screen draws such as Xi Liang's overlay stay the game's) and the sky pass paints its rectangle at the start of the buffer's next group with last frame's camera: a gradient, two drifting cloud layers, the sun or moon at the game's light direction, stars at night, a haze at the horizon; the stage's mood (overcast/clear, night) comes from its light colour and the clear's colour (the fog colour: the horizon haze; very dark = night); the world's rotation from the game's frame record, else a piece of ground; at the HUD start the sun pass adds light shafts (steps towards the sun over pixels with GS Z 0 or 1: DW5's depth reset leaves Z 1 under the sky) and a lens flare scaled by the open share of the sun; gsrender `--set sky=game|new` and a "sky:" line; issue 117: the sky is settled per battle (mood kept, a change must hold 1 s then fades over 2 s; sun pinned in the world; one rotation source, else the last), timed by PS2 fields (59.94/s), clouds a quarter of 114's speed (`PS2X_SKY_WIND` multiplier, DW5XL-DEBUG); test `notes/issues/tests/issue_117_sky.py`; `[sky]`/`[sky:sun]` with `PS2X_SKY_TRACE=1`, `PS2X_SKY_SUN=x,y,z` (view-space sun), `PS2X_SKY_KEY=1` (sky in magenta, test mask), `PS2X_SKY_ALPHA` (DW5XL-DEBUG); test `notes/issues/tests/issue_114_sky.py`; issue 121 (SKY NEW rebuilt): a procedural atmosphere and 3D clouds (`native_sky_model.h`, also compiled as C++ by CTest `sky_v2`) baked once per battle into a 4096x1024 RGBA16F panorama in 16 bands of 64 rows (`native_sky_bake.comp`), read by `native_sky.comp` with a 3D sun disc; the look (day/overcast/dusk/dawn/night) from the settled mood or `textures/<serial>/sky_stages.txt` (`<stage> <look>`, stage = the game's stage byte, set by the fog hook in dw5xl_draw_distance.cpp, `[sky] stage N`); `[native:gpu]` sky= skyBake= skyBakes=, `[sky:bake]` per bake; DW5XL-DEBUG `PS2X_SKY_KEY=2` (the disc alone), `PS2X_SKY_CLOUD_STEPS` (default 48), `PS2X_SKY_DUMP=<file.ppm>` (the baked panorama at a quarter size); test `notes/issues/tests/issue_121_sky.py` (`disc <name>` + `disccheck`: the disc against the projected light); the light shafts and lens flare use the disc the sky drew (`m_skySun`) and are dimmed by the clouds over it (the panorama at the disc), traced reflections that leave the scene add the sky they look at (native_rt.comp); `[sky:sun] ... disc= share= game=`; DW5XL-DEBUG `PS2X_SKY_SUN_WORLD=x,y,z` (a light fixed in the world, y down: a low sun for the disc check).
Ray tracing (issue 116, `native_rt.comp`, `native_rt.h`, lights with -DRT; needs NEW RENDERER and a GPU with ray query): PC SETTINGS -> RENDERER -> RAY TRACING (dw5xl.ini `ray_tracing=on|off`, default off; per effect `rt_shadows|rt_occlusion|rt_lights|rt_bounce|rt_reflections=on|off`, default on): the frame's decoded triangles (objects mask 1; the ground, mask 2, seen by bounce rays only) become one scene a frame, built at the HUD start; sun shadows (rays instead of the shadow maps, 1-4 by SHADOW QUALITY, cone `PS2X_RT_SUN_SIZE` default 0.02), occlusion, effect-light shadows and bounce light trace it; reflections (with SPECULAR): shine-mapped draws record their pixels (native_draw.frag binding 7: normal, depth, tint, shine, frame) and one mirror ray each adds what it hits (`PS2X_REFLECT_STRENGTH`, default 0.6), DW5XL-DEBUG `PS2X_RT_VIEW=reflections` (blue nothing hit, green-white added); `PS2X_RT=0` no ray tracing; DW5XL-DEBUG `PS2X_RT_VIEW=shadows` (red blocked, green lit, blue facing away), `PS2X_RT_TRACE=1`, `PS2X_RT_SKIP=<kind mask>`; `[native:rt]` (PS2X_STATS), gsrender `--set rt=on|off`, `--set rt_<effect>=on|off` and an "rt:" line; test `notes/issues/tests/issue_116_rt.py`, native_draw rtChecks. Issue 125: the traced sun shadows and occlusion trace one yes/no ray per pixel and are denoised over frames between their trace and apply steps (`gs_native_denoise.cpp`, `native_denoise_shadows.comp` in `native_denoise_shaders.inc`: AMD FidelityFX shadow denoiser v1.1.4, MIT, vendored unchanged in `external/FidelityFX/`, our callbacks: depth = GS Z, motion per pixel from the depth and TAA's camera motion `viewMotionBack`, normals from depth; bindings in descriptor set 1, because set 0 keeps the traced passes' scene); needs shaderFloat16 + subgroup vote/quad, else the old 4x4 average; DW5XL-DEBUG `PS2X_RT_DENOISE=0` (A/B), `PS2X_RT_DENOISE_DEPTH` (filter depth sigma, 16); `[native:denoise]` (PS2X_STATS: passes shadows/occlusion/reflections, fresh, noMotion, GPU ms/frame); M4: the traced reflections too (`native_denoise_reflections.comp`, FidelityFX's reflection denoiser: reprojection at the surface and the reflected hit, prefilter, temporal resolve, 8-frame history; the trace leaves ray length and roughness in plane 1; normals from depth, view space in metres for its weights); bounce light and effect-light shadows not denoised; native_draw denoiseChecks and reflectDenoiseChecks, `notes/issues/tests/issue_125_denoise.py`.
VU1 exactness/speed: `PS2X_VU1_LIFT_VERIFY=1` (every native VU1 run repeated by the interpreter and compared; slow) ·
`PS2X_DEVICE_PROFILE=1` with the async trace (device time: transfer/VU1/GIF submit/VIF unpack) ·
`PS2X_VU1_RUN_CAPTURE=<prefix>` + `_PC/_FROM/_COUNT` (real run starts for `dw5xl_vu1_lift_test benchcap`; game data,
local only; `_FROM=key` starts at F11 for `PS2X_CAPTURE_TICKS` fields and writes each run's field to `.tick`). Issue 101
(modern renderer, phase 0): `tools/debug/vu1_scene_export.py <prefix> <out.gltf>` turns one field's character runs into
a glTF scene in view space; `tools/debug/vu1_da28_check.py` checks the decoded inputs against the program's output. Issue 101 phase 1: `PS2X_NATIVE_SCENE=1` records the character meshes, `=2` draws them with the native renderer
(`gs_native_renderer.cpp`, shaders in `src/lib/native/shaders/`, rebuilt into `native_shaders.inc` by
`tools/native_shaders.sh <parallel-gs checkout>`); `PS2X_NATIVE_POSITIONS=ps2` takes positions from the PS2 output
instead of the 3D mesh (A/B); `[native]` counts with `PS2X_STATS=1`. PC SETTINGS -> GRAPHICS -> NEW RENDERER
switches it live (dw5xl.ini `new_renderer`); the RENDERER page also has SHADING (per-pixel lighting, `smooth_lighting`),
SPECULAR (`specular`: highlights on characters whose texture has a shine map, `replacements/<name>.spec.png`: red =
how shiny, alpha = how sharp, a palette texture's map named without the CLUT hash serves every palette; strength
`PS2X_SPECULAR_MAX`, default 0.35; `shineDraws` in [native:path]) (issue 118: a third value PBR, dw5xl.ini `specular=pbr`: draws whose texture has `replacements/<name>.pbr.png` (R roughness, G metalness, B/A normal x/y, 128 flat; made by `tools/shine_maps.py pbr <replacements> [--preview dir]` from the shine maps and HD textures, Pillow; hashes listed in `replacements/pbr_skip.txt` get none) get a bent normal and a GGX highlight, metal tinted by its colour; textures without one stay as ON; the effect lights add GGX glints on them (native_lights.comp flag 8, reading the reflection records, bit 23 = .pbr map); `pbrDraws` in [native:path], gsrender `--set specular=pbr` and a "specular:" line; DW5XL-DEBUG `PS2X_TEXTURE_WAIT=1` (replacements loaded before their draw: deterministic replays), `PS2X_SHINE_ID_VIEW=1` (shine-mapped draws painted with their map's number, `[shine:id]`); test `notes/issues/tests/issue_118_pbr.py`) (issue 108: `PS2X_SHINE_CENSUS=<folder>` counts the textures of character draws into `<folder>/census.tsv`, most drawn first, rewritten every 10 s and at exit, and saves each such texture once as `<folder>/<name>.png`; `tools/shine_maps.py census|propose|make|materials` cuts a sheet into islands, proposes a material per island (review file `<image>.review.txt`, editable, preview `<image>.preview.png`; tool version 2 (issue 118) adds a `rect ... skin` line for the face block: DW5 atlases start with the face in the top-left cell, found from the atlas seams, because colour rules cannot tell painted skin from bronze or dark cloth from steel) and writes `<image>.spec.png` from the reviewed file; synthetic test `tools/tests/test_shine_maps.py`, run in CI) and SHADOWS (`shadows`: last frame's characters (phase 3: also buildings, trees and fences near them) seen from the game's light make a shadow map; at a frame's first
character group the ground gets the shadows through its Z, then the characters receive them; issue 106: the row is SHADOW QUALITY OFF/LOW/MEDIUM/HIGH/ULTRA, dw5xl.ini `shadow_quality` (old `shadows=on|off` read as MEDIUM|OFF; `shadows` is still written), `dw5xl_gsrender --set shadow_quality=off|low|medium|high|ultra`; LOW is that single map unchanged; MEDIUM (default) 3 cascades of 2048 up to view depth 7000, HIGH 4 up to 9000, ULTRA 4 of 4096 (`gs_native_shadows.cpp`, Granite's method: slices fitted to bounding spheres, centres snapped to whole texels in a world-fixed light space (the collected frame's record; with the frame queue off the last space carried by the camera's motion, else the frame's own view), one depth atlas of 2 maps per row, 6x6 PCF from 9 compare gathers and a 20 % blend between cascades in `native_shadow_cascades.h`); with the queue off the casters stay last frame's moved ones as before; `[native:shadow]` (PS2X_STATS: quality, per map texel in view units / casters, leftOut, beyond, snap record/motion/view, GPU ms per frame of the maps and of the ground's shadow pass) and gsrender's "shadow quality" line and "shadows on the ground" in "gpu:"), OCCLUSION
(`occlusion`, screen-space ambient occlusion) and BOUNCE LIGHT (`bounce_light`, screen-space one-bounce global
illumination), both over the frame's whole 3D scene, characters included, before its HUD (issue 105 A2, owner's option 1: armed at the frame's first character with its camera, run once at the HUD's first draw (`gs_scene_phase.h` `startsHud`: 2D/FST, changes the colour, not additive; shared with SMAA), else before a draw reading the scene picture (the present copy), at the next frame's start or at a write-back of the picture; on the picture's own depth) (shaders `native_ao.comp`, `native_gi.comp`); strengths `PS2X_AO_STRENGTH` / `PS2X_GI_STRENGTH` (defaults 1.2 and 4, the owner's pick 2026-12-15, were 0.6 each; gsrender `--ao-strength x --gi-strength x`); `[native:gpu]` occlusion= bounce= (ms/s, ms/frame; no longer in effects=, which keeps the ground's shadows and copies) and effectsAt hud/read/frameEnd/writeBack; gsrender "effects:" line. Effect debug view (issue 105 A1, DW5XL-DEBUG): `PS2X_EFFECT_VIEW=ao|gi|depth|normal` (gsrender `--effect-view`) runs both passes whatever their settings, where they run (above), and writes one result into the picture instead of applying them (ao: occlusion factor, white = none; gi: gathered bounce x16; depth: view depth over the frame's range, near black, far white; normal: 0.5 + 0.5 * n; blue = no depth, dark red = no normal); `[effect:view]` per frame (first 8, then every 50th): view-depth and GS Z range, neighbours with equal Z, normal directions, pixels the occlusion darkens, bounce past the 1/255 cut-off, 8-bit changes, log2 histograms; later draws (the HUD) still go over the view. Issue 101 phase 3: WORLD (`native_terrain`, `native_buildings`, `native_props` in dw5xl.ini) also draws the terrain program (0x0800), two building programs (0x2400) and the trees/fences program (0x0800, unlit), recognised by their code (`isWorldProgram`), natively; `dw5xl_vu1_lift_test worldcheck <capture prefix> <count>` checks their decode against what the programs send. Scene pass (issue 101, owner 2026-12-14: one renderer): with NEW RENDERER on, every GS triangle and sprite goes to the native renderer (`GSVulkanBackend::Submit` -> `submitPlainNative`), textures are read from VRAM in its fragment shader, and paraLLEl-GS draws only what it refuses; `[native:path]` (PS2X_STATS) counts plain/fallback draws, groups (hand-overs) and draw calls, `dw5xl_gsrender <rec> vulkan <out> <ticks> --native` prints the same for a recording and why groups ended. Texture filtering (issue 101 M2): PC SETTINGS -> GRAPHICS -> FILTERING (dw5xl.ini `texture_filter` off|2x|4x|8x|16x, default 8x) gives the native renderer's 3D draws (STQ, not 2D sprites) bilinear, the game's mip levels (MIPTBP1/2) blended, and anisotropic taps; HD textures keep their files' mip levels, and the missing ones are made at load (`gs_texture_mips.cpp`: BC1/2/3 decoded, averaged, encoded again; BC7 stays level 0 only); OFF is the PS2 picture; `dw5xl_gsrender ... --native --filter 0|2|4|8|16`. Aligned sprites (issue 101, sharper 2D): FST sprites whose texels map exactly 1:1 onto PS2 pixels (bilinear ones only with coordinates on texel centres) are drawn texel-aligned above PS2 resolution (flag 27): texel floor(u(i)) lies exactly over PS2 pixel i and each high-resolution pixel reads the point under its centre, clamps stop at the edge texels' outer edges; a 1:1 picture copy (DW5's 64-pixel present strips) is then exact (no seams every 64 PS2 pixels, no half-pixel shift), HUD and font texels stay crisp blocks, PS2 resolution is unchanged; `PS2X_SPRITE_ALIGN=0` off (A/B); native_draw spriteAlignChecks. TAA (issue 101 M3 step 2): dw5xl.ini `anti_aliasing` off|smaa|taa (`Scene::antiAliasing` 0/1/2; the PC SETTINGS row is the SMAA work's; `dw5xl_gsrender ... --set aa=off|smaa|taa`): the 3D draws (STQ or decoded meshes, not FST 2D) into a buffer resolved before are shifted by a Halton(2,3) sub-pixel jitter (8 phases, a push-constant offset per run, `Draw::jitter`); at the first colour-changing FST draw after 3D (the HUD; the same point as SMAA) the picture is blended with its history (`gs_native_taa.cpp`, `native_taa.comp` in its own `native_taa_shaders.inc`: Granite's variance clip in YCgCo, Catmull-Rom history, 1/16 to 3/16 of the new frame; RGBA16F history per buffer), reprojected through the depth and the game camera (the frame's first decoded batch) with the camera's motion from the game's records (frame queue) or pieces of ground (A2 step 2), else taken in place; the depth before DW5's mid-frame Z reset (the group that reads its own picture) is kept and the nearer of both used; `[native:taa]` (PS2X_STATS) and gsrender's "taa:" line count resolves, missing history, motion record/ground/none, depth saves and GPU ms (part of effects); off: no jitter, no pass (native_draw taaChecks). Anti-aliasing (issue 101 M3 step 1): PC SETTINGS -> GRAPHICS -> SMOOTHING OFF/SMAA/TAA (one row, dw5xl.ini `anti_aliasing=off|smaa|taa`, default off; the ANTI-ALIASING row above it is still paraLLEl-GS's super-sampling) runs SMAA (Granite's SMAA.hlsl, preset high, luma edges; shaders `native_smaa_*`, tables from Granite/tools/smaa) over a buffer's picture once, where the HUD starts: the first FST draw that changes the colour (not additively, Cs*As+Cd) after 3D (a decoded mesh or STQ triangles) in that buffer; alpha and pixels without blending weights stay exact, menus (2D only) get none; added-light FST sprites (Cs*As+Cd, `startsHud` in gs_scene_phase.h) do not start the HUD: one HUD-start test serves SMAA, TAA and the effects (occlusion, bounce light run just before them in the same group), so each runs once per frame; `aaPasses` (gsrender "anti-aliasing: smaa passes", [native:gpu] smaaPasses=); the hook (`m_sceneDoneFbp`, `NativeRenderer::sceneDonePasses()`) serves other passes over the finished scene too, GPU time `smaa=` on [native:gpu] and gsrender's "gpu:" line; `dw5xl_gsrender ... --set aa=smaa|off`; native_draw smaaChecks. Texture cache (issue 103 step 3, `PS2X_TEXTURE_CACHE=1`, default off): the native renderer decodes each VRAM texture once (`native_texdecode.comp`, decode shared with the draw shader in `native_texel.h`) into an RGBA8 image kept until a VRAM writer stamps its pages (uploads, copies, paraLLEl-GS draws, write-backs, resets); flag 28 fetches it, flag 29 (FILTERING on, repeat/clamp) samples it with mips made from level 0 by the GPU's anisotropic filter; `[native:texcache]` (PS2X_STATS) and gsrender's "texture cache:" line count hits. Game frames (issue 101 A2): the battle frame routine sends its frame number and camera matrices through the GS stream to the native renderer (`Scene::pushGameFrame`); `[native:path]` counts gameFrames, framesRecords0/1/2+ and beforeCharacters. Window layer (issue 101 A3.1): window, keyboard, gamepad and mouse calls go through `runtime/host_window.h` (raylib's key and button numbers), never raylib directly; `src/lib/host/host_window.cpp` picks the SDL3 window that Vulkan presents to (the default since 2026-12-15) or raylib's window (`PS2X_WINDOW=raylib`; window shots with overlays need it) (`host_window_sdl.cpp`, `sdl_presenter.cpp`, Granite's WSI; tests `host_window_keys`, `host_window_present`). SDL3 3.4.18 is fetched by CMake (`PS2X_SDL_WINDOW`, `app/deps/sdl3-src` for the Windows build). One Vulkan device (issue 103 step 2): the renderer's context has the surface extensions and swapchain where the driver has them (`GS::vulkanShare()`, `gs_vulkan_share.h`); the SDL window builds its own Granite device on it (not the renderer's Granite device: separate frame contexts, so neither waits for the other's open command buffers) and every queue call of both, ImGui's included, takes one queue lock; pictures shown whole go to the window as plain images of that device, copied by `SdlPresenter::receive` (`gs_gpu_picture.h`); a window that cannot present on the renderer's GPU, or `PS2X_SHARED_DEVICE=0`, gets a device of its own and pictures from memory; `PS2X_GPU_PRESENT=0` reads them from memory; the log says "one Vulkan device" or why not; tests `host_window_gpu` (one device, another thread submitting meanwhile) and `host_window_overlay_shared`. A3.4: overlays in either window go through the window layer: `host::drawText/drawRect/measureText`, the ImGui frame `host::imguiSetup/Begin/End/Shutdown` and pictures `host::createOverlayTexture` (rlImGui and raylib in raylib's window, ImGui's SDL3 + Vulkan backends in the SDL window; test `host_window_overlay`); never rlImGui or raylib textures directly. Pipeline cache (issue 101 perf): `vulkan-pipelines-renderer.bin` and `vulkan-pipelines-window.bin` in the game's folder (`PS2X_PIPELINE_CACHE_DIR` elsewhere), not on CPU drivers; saved within seconds of new pipelines (file written on a background thread) and at exit. Pipeline building (issue 103 A4): `[native:pipelines]` (PS2X_STATS, only in seconds with builds; gsrender "pipelines:") counts every pipeline the renderer's and the window's devices and ImGui create (wrapped create calls, `vulkan_pipeline_hooks.cpp`, `runtime/gs/vulkan_pipeline_stats.h`): built (compute), host ms, longest single call, cache hit/miss/unknown (VK_EXT_pipeline_creation_feedback), per source renderer/window/overlay/other (other = paraLLEl-GS's start-up compile threads, no frame waits); `PS2X_PIPELINE_CACHE_DIR` set also makes CPU drivers (tests, gsrender) use the cache file (lavapipe has no real cache: all misses). Shadow motion (issue 101 A2 step 2): the last frame's shadow casters are moved into this frame's view by the camera's motion, found from pieces of ground (terrain runs' model-to-view transforms, keyed by their first vertices) seen in both frames (`native::frameMotion`); `shadowMotion found/none/disagree/singular` on the [native:path] line; recordings do not carry the keys. Frame queue (issue 103 step 1, `gs_frame_queue.cpp`, OFF by default since 2026-12-15 (it halved the pictures shown), `PS2X_FRAME_QUEUE=1` on): holds a battle frame's draws and the calls ordered with them until the game's frame record (`EndGameFrame`, GS recording format v4 `GameFrame`), then gives the renderer the record and the frame's batches (its shadow casters) before replaying the calls unchanged; A1 option 1 (RT64-style): pictures (Present, PresentInto, SubmitFieldScanout, Sync(Presentation)) pass straight through and show the last finished picture (one game frame of delay; the field stamp as of the last record, `fieldTargetAtRecord`), the held frame is drawn on the queue's render thread while the next is collected (one at a time), reads (VRAM reads, local->host, other Syncs, save states) release everything held in order and wait; `PS2X_FRAME_QUEUE_THREAD=0` draws held frames on the GS worker instead; `[native:path]` picturesAhead/pictureWaits/recordWaits (pictures shown while the held frame writes their buffer, pictures that waited for the render thread, records that waited for the previous frame); `dw5xl_gsrender ... --frames-before-copy` makes records for older recordings; compare replay pictures with `PS2X_GS_SYNCREADBACK=1`. DW5's VU1 decoders: `app/src/dw5xl_native_decoders.cpp` (registered with `native::registerProgramDecoder`). `PS2X_PICTURE_READ_TRACE=1|2` (issue 103 step 4 census): `[picread]` per draw that samples a buffer drawn before (colour/Z, blend, test, position in the frame), `[picread:frame|buffer|copy|fallback]`; 2 adds every draw; game or gsrender. `PS2X_PRESENT_TRACE=1`: one `[present:trace]` line per field (picture or scanout, size, both circuits' DISPFB/DISPLAY) and `[draw:rect]` on window rectangle changes, cheap enough for play. A3.5 (display): PC SETTINGS VSYNC ON/OFF/FAST (dw5xl.ini `vsync=on|off|fast`; FAST = Granite low-latency present + VK_NV_low_latency2) and DISPLAY WINDOW/BORDERLESS/FULLSCREEN (`display=window|fullscreen|exclusive`: "fullscreen" in the ini is the borderless window, FULLSCREEN on screen is exclusive at the desktop size, refresh = the most refreshes per picture at a multiple of 59.94 Hz, 59.94 before 60, or `refresh=<Hz>`/`PS2X_REFRESH`; host::setPresentMode/setDisplayMode, test host_window_keys checks the choice). On Windows the SDL window presents through Granite's DXGI flip-model interop (GRANITE_VULKAN_DXGI_INTEROP ON; `PS2X_DXGI=0` keeps the Vulkan swapchain; the log says which). `[present:stats]` adds refresh, vsync and display. Menus at full resolution (issue 103, owner 2026-12-15): a displayed buffer filled only by copies of one other picture that shrink it (the menus' 448-line picture copied into the 224-line buffer with a flicker filter) is shown as that source picture, taken when the copy is drawn (`Surface::shown`); 1:1 copies (the battle's present copy) keep the PS2 picture; `PS2X_SHOW_COPY_SOURCE=0` turns it off; census line "copy source taken/shown". 2D layer (issue 103 step 4, `PS2X_UI_LAYER=1`, default off): a frame's 2D part over its 3D (the HUD: the FST draws after the buffer's last 3D draw; it starts at the first colour-changing one, 3D after it or a clear ends it) is drawn into the picture as before and again into a layer (`gs_ui_layer.cpp`: colour added + how much 3D shows through, RGBA16F, against a copy of the picture's Z), the 3D picture kept at the layer's start; a displayed buffer filled by an identity copy of a layered one (the present copy) is shown as 3D + layer (`native_ui_composite.comp`, in `native_ui_shaders.inc`); exact apart from 8-bit rounding and clamp order; `=2` shows the 3D without the layer (debug); `[native:ui]` (PS2X_STATS) and gsrender's "ui layer:" count starts, draws, composites and shown pictures; native_draw uiLayerLogicChecks/uiLayerChecks. Blob shadows (issue 103): with SHADOWS on the game's own round shadows (black untextured fans, alpha 0 at the rim, blend 0x44) are left out (`blobShadowsSkipped` on [native:path]; `PS2X_KEEP_BLOB_SHADOWS=1` keeps them; native_draw blobShadowChecks). `dw5xl_gsrender ... --set shading|specular|shadows|occlusion|bounce|terrain|buildings|props|world=on|off` sets a renderer switch for a replay (WORLD acts when batches are decoded, so not on a replay). Performance A/B (issue 103 perf): with PS2X_STATS (or PS2X_GPU_TIMES=1) the native renderer writes GPU timestamps around its passes; `[native:gpu]` gives ms per second (load, shadowMap, effects, draws, writeBack, smaa) and ms per game frame, gsrender prints a "gpu:" line; `tools/perf_compare.py before.log after.log [--battle] [--from-tick/--to-tick]` compares two perf-trace.cmd logs (fps, frame times p50/p95/worst, slow frames, pictures shown twice, VU1 worker busy, GPU ms, groups/draw calls/picture loads and write-backs per second); same PC, settings and scene only. Write-backs by reason (issue 103 A2): `[native:writeback]` (PS2X_STATS) gives the pictures written back to VRAM per second and in total by who asked (texture: a draw's texture under a newer picture it does not read as the picture; gs-draw: a draw left to paraLLEl-GS; transfer-read, local-copy, upload; display: a scanout reading a buffer without a picture; cpu-read; resize: a picture made anew at another size/scale/Z; target: a draw into another buffer over a picture's pages; other: settings, save states); they add up to pictureStores; gsrender prints "written back by:"; `PS2X_WRITEBACK_TRACE=1` logs each one (`[writeback]`, with gsrender's record number) and each texture that asks (`[writeback:texture]`: draw, TEX0, pages); the window collecting field scanouts, transfer status and the bytes of a finished read write nothing back (before A2 the window's collect wrote every newer picture back each window frame). SDL window overlay pictures get their own VkImageView/VkSampler (with VK_EXT_descriptor_heap Granite has none to give ImGui). With NEW RENDERER on, paraLLEl-GS runs without anti-aliasing samples (its output scale's minimum only). The native renderer draws lines and points too (one-pixel quads; native_draw lineChecks). Issue 102 step 0: `[native:census]` (PS2X_STATS) and gsrender's "census:" line count what still needs paraLLEl-GS: refusals by reason, transfers by direction/format, palette loads, CPU VRAM reads, and whether the window got the native picture, paraLLEl's scanout or the CPU conversion. Frame dumps, state pictures and `PS2X_WINDOW_SHOT` read GPU frames back from the window's picture when needed (the SDL window's shot has no overlays). Resolution (issue 101 M1): with NEW RENDERER on, every frame buffer it draws into keeps a high-resolution picture on the GPU (`NativeRenderer` surfaces: loaded from VRAM only when VRAM changed under it, written back only when something reads VRAM; textures at a picture's address are read from it; the window shows the displayed buffer's picture); its size comes from PC SETTINGS -> GRAPHICS -> RESOLUTION (dw5xl.ini `resolution` native|1080p|1440p|4k|ps2; NATIVE = the window's picture area); `PS2X_NATIVE_SCALE=<k>` forces k per PS2 pixel; counters pictureLoads/pictureStores ([native:path]) and `dw5xl_gsrender --native` "pictures:". Texture pack file (issue 101): `textures/<serial>/replacements.dw5xltp` holds every replacement ready for the GPU (all mip levels, one read per texture); built in the background from the loose files when missing or when they changed (signature of paths, sizes, times), used from the next start; `PS2X_TEXTURE_PACK=0` reads the loose files only (`gs_texture_pack.cpp`, test `texture_pack`). A GS recording made with it on keeps each native batch whole
(`SubmitNative` record): `dw5xl_gsrender <rec> vulkan <out> <ticks>` replays them as the PS2 triangles, `--native`
through the native renderer, so one frame compares both ways (`tools/debug/compare_frames.py`). `PS2X_ALLOW_SOFTWARE_VULKAN=1` lets tools and
tests use a CPU Vulkan driver (lavapipe; descriptor buffers off there), e.g. `ctest -R native_draw` in the cloud. Translator: `DW5XL_VU1_STATIC=all|none|<segments>` (static timing, default all);
`dw5xl_vu1lift --find-range <census image> <entry pc> <name> [disc files]` prints the `vu1_inputs.h` entries that add
a VU1 program to the lift from a local census image.
Graphics: `PS2X_GS_SCALE` / `PS2X_GS_SSAA` · `PS2X_NO_WEAVE` · `PS2X_GS_SYNCREADBACK` · `PS2X_GS_TRACE=<file>` +
`_FROM/_TO` · `PS2X_GS_RECORD=<file>` + `_FROM/_TO` · `PS2X_VRAM_DUMP=<file>` (decode: `tools/debug/gs_vram_ct32.py`) ·
`PS2X_XGKICK_CAPTURE=<prefix>` + `_FROM/_TO` · `PS2X_DEBUG_ZALWAYS`, `PS2X_ZWATCH` (experiments only).
Window/presentation (issue 023): `PS2X_HOST_FPS=field` (one window frame per PS2 field) · `PS2X_PRESENT_STATS` (window
frames, new pictures, skipped fields per second; cheap) · `PS2X_FIELD_SCANOUT=0` (old window-time field read, A/B) ·
`PS2X_WEAVE_TRACE` (per picture: weave, fingerprint, row profile `[upload:rows]` used by the 023 test; costs ~30 ms
per 4x frame, never for timing) · `PS2X_VBL_DRAW_TRACE` (display-buffer draws per VBlank edge) · `PS2X_LATCH_TRACE` ·
`PS2X_VSYNC=1` (swap-interval experiment).
Sound/IOP: `PS2X_SPU2_TRACE` · `PS2X_LIBSD_TRACE` · `PS2X_KSNG_TRACE` / `PS2X_KSNH_TRACE` (sound RPCs) ·
`PS2X_AUDIO_DUMP=<wav>` (s16 stereo 48 kHz) · `PS2X_AUDIO_TRACE` · `PS2X_SIFAUDIO_TRACE` · `PS2X_MPEGAUDIO_TRACE` ·
`PS2X_IOP_HEAP_TRACE` · `PS2X_IO_TRACE`. Heavy IOP tracing starves audio streams: judge audio untraced.
Other: `PS2X_IPU_DUMP=<dir>` / `PS2X_IPU_TRACE` · `PS2X_MPG_TRACE` · `PS2X_VIF1_CHAIN_TRACE` · `PS2X_PAD2_TRACE` ·
`PS2X_RAM_DUMP_TICKS=t1,t2` · `PS2X_RAM_WATCH=addr:len` · `PS2X_CTRL=<file>` (dev command file: press/shot/threads/quit).
Debug code in the runtime is tagged `DW5XL-DEBUG`; temporary probes `TEMP-DEBUG` (remove before committing).
Profiling (a debugging tool, not CI): `tools/profile/` (`CONTRACT.md`); markers only in `-DDW5XL_DEVELOPER_DIAGNOSTICS=ON` builds with `PS2X_PROFILE_MARKERS=<file>`.
Windows without the recorder set up or debug symbols (issue 135, DW5XL-DEBUG): `PS2X_STACK_SAMPLES=<file>` (with PS2X_STATS; `PS2X_STACK_SAMPLE_THREADS`, default `gs-worker,ps2-device`) samples those threads' call stacks in the game about 500 times a second (`thread_times.cpp` `sampleMark`); `tools/debug/stack_samples.py <samples> <map> [--thread --ticks --under --callers]` names them from a linker map (`ninja -d keeprsp dw5xl`, then the link command again with `/out:` another name and `/MAP:`; public names only, so static functions count under the public one before them); shares, never times.
No `perf` on this machine: profile with `gprofng collect app` (see notes) or `tools/debug/gdb_sample_profile.sh`.

### Comparing with the original (PCSX2)
`tools/pcsx2_reference.py --out <scratch> --seconds <n> [--interval 0.5] [--keys "<sec>:<keysym>,..."]` runs the
local PCSX2 instance headless on a private Xvfb display with a throwaway copy of its config and the software renderer,
taking F8 screenshots into `<out>/snaps` (keys: Cross=x, Start=Return, Circle=c, Square=z, Triangle=v, D-pad=arrows).
Capture the same moment from the port and compare side by side. Screenshots are game-derived (scratch or
`notes/evidence/` only). Never touch the user's `~/.config/PCSX2` or send input to the real desktop.

### Rendering bugs: record and replay one frame
`PS2X_GS_RECORD=<file> PS2X_GS_RECORD_FROM=<tick> PS2X_GS_RECORD_TO=<tick>` records every renderer call (starts with
a VRAM snapshot; ~2 MB/tick in battle). `app/build/dw5xl_gsrender <rec> <cpu|vulkan> <outdir> <ticks> [--fb ...]
[--stop-at <record>] [--probe "x,y;..." --z zbp,zpsm]` replays it; bisect with `--stop-at`.
`dw5xl_gsrec dump <rec> --from N --count M --fields` lists the draws.
Set `PS2X_GS_RECORD_FROM=key` and/or `PS2X_VIF1_CAPTURE_FROM=key` (with `PS2X_VU1_ASYNC=0` for VIF1) to start the
capture with F11 instead of a tick number; it then covers `PS2X_CAPTURE_TICKS` fields (default 10) unless `*_TO` is set. Vulkan renderer fixes are runtime patches in
`vendor/parallel-gs-patches/` (shader SPIR-V via `tools/parallel_gs_splice_shader.py`).

### Ghidra
- Ghidra 12.1.4, official build (install path, extensions and MCP registration: `notes/PROJECT_SETUP.md`). EE language
  `r5900:LE:32:default` (ghidra-emotionengine-reloaded); IRX modules `MIPS:LE:32:default`. GhidraMCP plugin serves the
  active CodeBrowser tab at `http://127.0.0.1:8080/`. Call `get_program_info` first: the GUI may show another program.
- **MCP (interactive, fastest for many small lookups):** Ghidra GUI → File → Open Project `ghidra/dw5xl.gpr` →
  double-click the program (SLES_538.60, OVL_00.BIN, LIBSD.IRX …) → CodeBrowser with GhidraMCP serves
  `http://127.0.0.1:8080/`. Tools: get_program_info (FIRST), decompile_function_by_address, disassemble_function,
  get_function_by_address, get_xrefs_to/from, get_function_calls, list_functions/strings/segments,
  rename_function_by_address, set_*_comment. Limits: hardware registers (0x10000000+, 0x12000000+) and scratchpad
  (0x70000000+) have no xrefs → use the `[mmio]` map in `dw5xl.toml`. Unreachable (GUI closed) → headless.
- **Second MCP, `ghidra-bethington`** (`mcp__ghidra-bethington__*`; bethington GhidraMCP 7.0.0 in the project window,
  `http://127.0.0.1:8089/`): reaches every program open in the project, so pass `program=<name>` instead of asking for
  a tab switch (`list_open_programs` shows the names). Call it through its MCP tools, not `curl`; tools missing → ask
  the user to restart the session.
- **Switching projects (works unattended):** `open_project` with `path=<absolute .gpr>`, `headless=false`,
  `program=/<program>`, then `get_program_info` to confirm. It goes through Ghidra's own File → Open Project: saves
  changed programs and tool layouts, closes the old project's CodeBrowser and opens one on the new program (8080
  follows). It refuses with an error, not a dialog, while analysis runs or a change can't be saved. This needs the
  locally patched bethington plugin (`notes/PROJECT_SETUP.md`); the stock 7.0.0 switch breaks the GUI. If the project
  window doesn't follow or the CodeBrowser just closes, stop and tell the user.
  Never call `exit_ghidra`, `delete_file`, `archive_project`/`restore_project`, `import_*`, `prompt_policy` or the
  checkout/server tools; `close_program` only with the default `save=true`. One CodeBrowser at a time: a second can't
  bind 8080.
- ONE source project `ghidra/dw5xl.gpr` (renames/comments go here, via GUI/MCP). Headless never runs on it: copy
  `ghidra/dw5xl.gpr` + `ghidra/dw5xl.rep` (KOEISND: `ghidra_iop/koeisnd.*`) to your scratch dir, run
  `analyzeHeadless <dir> dw5xl -process SLES_538.60 -noanalysis -readOnly -scriptPath tools/ghidra_scripts
  -postScript DecompileAt.java 0xADDR ...` (also `CallersOf.java`, `DecompileAll.java <out>`), then delete the copy.
  Output lines are prefixed `INFO  <Script>.java>`; batch addresses (30–60 s JVM start per run).
- IOP module bases at runtime: SIO2MAN 0x10000, MCMAN 0x11000, MCSERV 0x38400, SIO2D 0x3bc00, DBCMAN 0x3ea00,
  DS2O_D 0x43c00, LIBSD 0x46400, SDHD 0x4c100, CDVDSTM 0x4ef00, KOEISND 0x53b00 (Ghidra addresses are module-relative).
- Overlay import (e.g. OVL_00.BIN): Raw Binary, `r5900:LE:32:default`, base 0x61A800, file offset 0 (MWo3 header
  0x61A800–0x61A87F); no auto-analysis; then `ImportFunctionList.java` with
  `recomp/dw5xl/overlays/ovl00/ghidra_functions.code.csv`.
- Re-create the EE project: `analyzeHeadless ghidra dw5xl -import game/dw5xl/SLES_538.60 -overwrite -processor
  r5900:LE:32:default -scriptPath tools/ghidra_scripts -postScript ExportPS2Functions.java <abs>/recomp/dw5xl/ghidra.toml
  <abs>/recomp/dw5xl/ghidra_functions.csv`, then `tools/fix_ghidra_csv.py ghidra_functions.csv
  ghidra_functions.code.csv 310CE8`.
- Quick look at one function: the generated `recomp/dw5xl/output/*_0x<addr>.cpp` comments every instruction.

### Pitfalls (details in notes/BRINGUP.md and the issue work logs)
- Keep `[patches]` in `dw5xl.toml` empty: `ps2_analyzer` falsely flags ordinary stores as self-modifying code.
- Runtime SDK HLE stubs often differ from the real library (libgraph clears, libvu0 matrix order, libvif tags): prefer
  unbinding them so the game's own code runs; HLE only what touches hardware.
- VIF1 DIRECT carries only its own payload; GIF PATH2 state continues IMAGE transfers across DIRECTs.
- VU0 macro ops are generated by `vu_translator.cpp`, separately from the (better tested) VU1 interpreter: when
  culling/visibility looks wrong on the EE side, compare the op with the VU1 version (VCLIP bug, issue 005).
- IOP RPC server functions run outside any IOP thread; blocking waits there need the host-wait pump (issue 004).
- Never measure stutter with frame dumps on (PNG dumps cause 40 ms hitches); the F2 overlay/[hud] VSync figure reads 48–51
  by aliasing even when pacing is perfect — use late fields and game FPS.
- Lifted VU1 code in the exact path stays cycle-exact with the interpreter (Q/flag/XGKICK timing is observable by
  the game). The fork's fast path drops the timing (see "This fork's goal"); compare it against the exact path.
