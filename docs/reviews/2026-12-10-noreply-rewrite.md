# Noreply author rewrite of `main..v3` (2026-12-10)

Before the first push of `v3` to `cameronhilton/simfire` (a public fork of `mitrefireline/simfire`), the author and committer email of every commit in `main..v3` was changed from the personal address to `cameronhilton@users.noreply.github.com`. Decision: Cameron, 2026-12-10, recorded in `career/plan/decisions.md`. Done by lane simfire-c1 with `git filter-branch --env-filter` on the integrated branch (v3 plus `review-dd`, `c1-n4` and `ca-fire-set`).

**Only the emails changed.** For all 56 commits, the tree, message, author name, author date and committer date are identical to the original, and every parent maps through this table. Checked per commit with `git show -s --format=%T/%B/%an/%ad/%cd`. The final trees are identical (`git diff --quiet old-tip new-tip`). `main` (`04905b1`) is untouched.

Docs and messages written before this date cite the old SHAs. Use this table to translate them. Branches cut from the old `v3` (agent worktrees, `review-dd`, `c1-n4`, `ca-fire-set`) still point at old SHAs. Rebase anything still live with `git rebase --onto <new> <old> <branch>`.

| Old | New | Subject |
|---|---|---|
| `6c6588e` | `50c390b` | Remove v2 Python/pygame code from the v3 branch |
| `bf98ed9` | `1936d86` | Add simfire-core: Rust Rothermel engine with behave parity |
| `369f748` | `1c24cd6` | Add Python package: bindings, LANDFIRE v2 client, scenarios, viz, CLI |
| `b23a13a` | `e1452e2` | Docs and CI for v3: README, plan progress, GitHub Actions |
| `12c2392` | `7daaa48` | Add ember spotting from surface fires |
| `fa74f50` | `96c4508` | Docs: spotting in README, plan progress, new Julian render |
| `3143cea` | `965a7eb` | Add crown fire: Scott & Reinhardt torching and crowning |
| `a1db33f` | `5b24db2` | Docs: crown fire in README and plan; new Julian render |
| `c3042e4` | `08abff7` | Add browser viewer: engine as a C-ABI WebAssembly module |
| `8e82c9c` | `1606968` | Docs: viewer in README and plan; comparator scan and ideas (docs/IDEAS.md) |
| `35cf8df` | `53820c6` | Add agent setup: AGENTS.md contract, CLAUDE.md pointer, gate script, permissions |
| `fbf2853` | `ec0c874` | Serve the viewer on port 8765 (8000 is commonly taken) |
| `2e6fc1e` | `38ed039` | Add fire acceleration (Alexander 1985, FARSITE point-source default) |
| `0ee242e` | `8ccefa6` | Add dead fuel moisture model (NFDRS 1978 timelags, sun over terrain) |
| `eb970f8` | `c725274` | Viewer: what-if comparison against the no-action baseline |
| `d356c60` | `04bfb4c` | Docs: backlog additions (historical replay and drift suite, any-map and home what-ifs, 3D terrain and layers, animated resources) |
| `6de5a4c` | `3479ccd` | Add RL environments (Gymnasium, PettingZoo) with classical baselines |
| `53ea5ba` | `d835558` | Test that results converge across cell sizes (30 m down to 5 m) |
| `7a0204a` | `87cd324` | RL: forecast reward, settle at the horizon, min-cut MPC planner, PPO trainer |
| `fea6cfd` | `e194d6e` | Ignore logs/ (AGENTS.md already says it is ignored) |
| `0756522` | `f3fd2d2` | Viewer: selectable base layers and arrival-time contours |
| `3f1b99b` | `a865608` | Agent setup: fmt/lint Stop hook; note --fast gate during long venv jobs |
| `ac5ba86` | `a9141db` | Viewer: fast zoom/pan (recompose cached raster; faster wheel and pinch rates) |
| `9837467` | `4e02887` | Docs: first PPO result and training profile |
| `fe4231a` | `d23364b` | Ignore .claude/worktrees; note agent worktrees in AGENTS.md |
| `93b3bf8` | `6d325e8` | simfire-wasm: export the landscape elevation layer |
| `af288fe` | `0b9c01b` | Viewer: 3D terrain view (WebGL2, orbit camera, ray-picked ignition) |
| `c4f56de` | `a181ff4` | RL: behavior cloning, DAgger, safety shield, fine-tune options |
| `9530aef` | `79e86fe` | Data: WFIGS fire perimeters, Open-Meteo weather, pre-fire LANDFIRE layers |
| `a224f3e` | `1dafe65` | Replay: simfire replay with Dice/Jaccard skill, and a whole-fire drift suite |
| `5fa0447` | `4c43fcd` | Docs: historical replay results, drift suite, data credits |
| `82df03c` | `5d7beda` | AGENTS.md: replay, data clients, drift suite; gate runtime note |
| `ede9a7e` | `def0a07` | RL: fixed benchmark with IQM, bootstrap CIs and normalized scores |
| `456bb49` | `9aaa890` | RL: residual multi-scale policy, KL early stop, validation checkpoints, TensorBoard |
| `91c75b2` | `e12d1d3` | IDEAS: differentiable spread, surrogate, cheap smoke, point-cloud forest |
| `53ab93f` | `95545d0` | PLAN §10: bottlenecks and prioritized backlog; AGENTS: train in own worktree |
| `77e62ff` | `5715cc1` | Engine: opt-in wet line/retardant expiry; is_extinguished honors pending changes |
| `b90b129` | `c440f82` | simfire-wasm: schedule weather changes and read arrival times |
| `2ed6534` | `3391460` | Viewer: historical replay mode with observed perimeters and live Dice |
| `c3d3e49` | `5f991dd` | PLAN §10: N3 wind options (WindNinja CLI, heuristic, Rust port); parked |
| `e6bd0f7` | `ed679fd` | Docs: ResNet DAgger + PPO benchmark (40 held-out seeds) |
| `02fd906` | `5cc3d28` | Attribution: NOTICE, ACKNOWLEDGMENTS, v3 CITATION citing MITRE SimFire |
| `cae9614` | `15ab11d` | Review fixes (Python): weather units/UTC, meter grids, loud test deps |
| `640c0f0` | `ce392f4` | Review fixes (viewer): load races, dead render loop, stuck banner |
| `e72eb00` | `bfccb5a` | Review of v3 at c3d3e49: record, backlog N7-N14, README/min-cut caveats |
| `e0c9a12` | `1c0599a` | spotting: port behave's mountain correction and torching-tree model |
| `1ccd596` | `b1fabbb` | engine: opt-in terrain-corrected and torching-tree spotting (N4b, N4d) |
| `5a0a916` | `04ad6c6` | docs: terrain-corrected and torching-tree spotting (N4b, N4d) |
| `e0532e3` | `ae98d75` | Merge N4b/N4d: terrain-corrected and torching-tree spotting |
| `e1f21de` | `d879db7` | Engine: rain in the dead fuel moisture model (N4c) |
| `116fdde` | `135b18e` | Python: precipitation keyword on Simulation, set_weather, schedule_weather |
| `dd2dde3` | `e1d0874` | PLAN: N4c rain done on the engine side; replay wiring open |
| `3993655` | `e63109c` | Merge N4c: rain in the dead fuel moisture model |
| `36e6d22` | `3a8d171` | Merge c1-n4: spotting terrain and torching trees (N4b, N4d), rain (N4c) |
| `d4b16ea` | `e5f0824` | Data: path-safe fire IDs and names, fire record refresh, LANDFIRE poll backoff |
| `75f031e` | `5095b67` | Replay: held-out fire set (10 scored fires, CA and WA), simfire replay --set |
