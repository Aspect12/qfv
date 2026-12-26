# Changelog

All notable changes to QFV are documented in this file.

## v0.4.1 — unreleased

- **No crash in AMD's own driver while shaders are compiled:** the driver's shader compiler crashed on pixel shaders that ask it to keep helper lanes in loops, which v0.4.0 began to do. It is no longer asked on AMD (`VICTORY_SHADER_RECONVERGE`), and on no card where the rules of SPIR-V do not allow it.
- **Decoding textures on the card no longer uses pipeline robustness where the driver does not have it,** such as AMD's.
- **`victory run` without a configured game folder prepares shaders again:** The shader preparation before the game starts now uses the `shaders.rpf` beside the executable you run. Before, it stopped with *"--all-compute needs the game's shaders.rpf"* and the shaders compiled while you played.
- **GPU fault dumps are on by default (`VICTORY_VK_FAULT_DUMP`):** After a GPU crash, the launcher and `victory run --execute` save the driver's report as `logs\vk-fault.bin` in the data folder. It costs nothing until a crash. To turn it off, use *"Save GPU fault dump on crash"* in the launcher, or set `VICTORY_VK_FAULT_DUMP=0`. If you saved launcher settings with v0.4.0, the switch stays as it was saved there (off unless you had turned it on).
- **Scrolled launcher pages no longer show ghost cards:** The lighting stayed at each card's unscrolled place, so the outlines of the cards were left behind when you scrolled. It now moves with the cards and stops at the edge of the page.
- **Streaming VRAM budget no longer starves the title (`VICTORY_HOOK_VRAM_BUDGET`):** Unread memory that Windows leaves off the card counted as a shortage even with free VRAM beside it, which cut the streaming pool and kept it cut (pop-in, bare interiors, a mission scene that did not load). Only memory that really does not fit counts now, the cap always lets go once it fits, and it stays under half of the pool for five minutes at most.

### Frame pacing
- **Sparse binds no longer hold the card behind copy-backs (`VICTORY_VK_BIND_LANE`):** they have a queue and a timeline of their own, so graphics waits for the bind that it needs and not for the copies queued before it.
- **Pages that the game gave up are unbound later, and nothing waits for that (`VICTORY_VK_SPARSE_HOLD`):** these binds go out alone, once they free enough memory to be worth it.
- **Unbinding given-up pages no longer lengthens the binds that graphics waits for (`VICTORY_VK_SPARSE_HOLD_SPLIT`):** it goes in a flush of its own behind them, at most one a frame and 256 runs long.
- **Sparse binds start before the release hashes and copies its bytes (`VICTORY_VK_BIND_EARLY`),** so the driver works on them meanwhile.
- **Far fewer flushes for given-up pages (`VICTORY_VK_SPARSE_HOLD_BATCH_MB`, 32):** they wait until they free 32 MB, or 8 MB when the pool is nearly out of free pages, and those that free the most go first. The binds share a queue, so each flush could hold up one that graphics needs.
- **A page that the game replaced no longer waits for views that only happen to cover it (`VICTORY_VK_SPARSE_REMAP_EXACT_WAIT`):** its new page waits for work that names it, not for a root view of gigabytes or a descriptor nobody has to use. The old page's memory is still kept until all of that work is done. `h30_sparse=` counts both kinds (`exact[...]`).
- **Nor for root views of megabytes in a buffer we know (`VICTORY_VK_SPARSE_STRONG_MAX_MB`, 16):** a root view has no size, so it is taken to the end of its buffer, and each batch then counted as an exact reader of every page there. Most binds that still waited did so for a replaced page. `h30_sparse=` says what the rest wait for (`strong_by=[...]`) and how many waits this saved (`broad[...]`).
- **Nor for our guess at a root view's length (`VICTORY_VK_SPARSE_SRV_UNKNOWN_BROAD`):** a root SRV in no buffer that we know is named up to 4 MB far, and most waits left were for names of that size. Only its first 64 KB (`VICTORY_VK_SPARSE_SRV_UNKNOWN_EXACT_KB`) hold a replaced page's bind up now. All of it is still backed and uploaded, and the old memory is kept until the work that could read it is done.
- **The descriptor sync no longer sleeps behind a low-priority thread (`VICTORY_VK_DESC_CEILING`):** the game's streaming thread and two of our helpers took locks that the sync needs, and could lose their processor while they held them. The game's submitting thread then waits in `sync_heaps`, which takes 0.2 ms as a rule and took up to 7.9 ms in a drive. They now hold those locks at a raised priority, and the submitting thread runs the sync at one too (`VICTORY_VK_SYNC_CALLER_CEILING`). A sync of 2 ms or more says in the log where its time went (`vk sync_heaps slow:`).
- **The descriptor sync shares its work in small pieces (`VICTORY_VK_SYNC_PIECE_KB`, 8; `VICTORY_VK_SYNC_PULL`):** its unit was a page of 64 KB, 2,048 descriptors, of which a thread took four at once, and fewer than twelve were not shared at all. While the game streams, the submitting thread then did milliseconds of it alone, or slept until a helper was through its four pages. A burst of 512 KB takes about 40 % of the time in a bench, and the submitting thread waits for one small piece of a helper that is held up, not for the rest of its four pages (2 ms, not 13, in a bench that holds it up for 2 ms in each). After a big burst the background also looks for more sooner (`VICTORY_VK_SYNC_BG_EAGER`). `vk sync_heaps slow:` says how many descriptors there were and the longest that a piece took.
- **Less work for each recorded draw and dispatch:** a shader stage whose arguments did not change is no longer bound again just because one of its views lies in no buffer that we know (`VICTORY_VK_BIND_UNKNOWN`), and root views, vertex and index buffers are found without a search of all the game's memory (`VICTORY_VK_ROOT_HOMES`). A list also remembers more of its pipelines. `vk h23 rec split` has the parts of a dispatch (`dispatch_split_ms=`).
- **Threads that record at the same time no longer share the recorder's counters (`VICTORY_VK_REC_TALLY`):** with four of them, a barrier and the copy behind it take about 14 % less time to record.
- **The ring's write watch is asked while the descriptor sync runs (`VICTORY_VK_RING_KICK_ECL`):** it takes about 0.3 ms, and was asked only once the sync was done and the flush went to the submit thread, which then waited for it. Flushes that go out together share one question.
- **The submit thread no longer waits for the next flush's write watch (`VICTORY_VK_RING_WW_UNLOCKED`):** the ring's dirty pages were locked for as long as Windows took to answer. They are locked for the moment in which the answer is noted now.
- **One question to the ring's write watch for two flushes that go out together (`VICTORY_VK_RING_WW_COALESCE`):** with the card far ahead, a flush is held for the next one, and each had asked. The first now leaves it to the second.
- **Command pools keep the memory of large recordings too, and give it back on every 64th reuse, not every 8th (`VICTORY_VK_ARENA_RELEASE_EVERY`):** a reset that gives it back takes 10 to 30 times as long. All pools together keep memory for at most 262,144 calls (some 128 MB) in this way.
- The card timeline says what the game's submitting thread sleeps on while the card is dry (`title:wait_obj`, `title:wait_multi`, `title:wait_addr`, `title:sleep`; `asleep on: semaphore:<handle>@<caller>=<ms>/<gaps>`), for waits of 0.2 ms and more.
- `vk sync_heaps slow:` says how many of the pieces the submitting thread did itself (`mine=9/41`).
- **A draw or dispatch looks only at what changed (`VICTORY_VK_REC_LEAN`):** the recorder's own part of a call takes about 25 to 45 % less time in a bench, and an unchanged vertex buffer is bound again only behind a new pipeline. A list also adds up its counters once, when it ends.
- Two more parts are there but off by default, since they cost more than they saved in a drive. `VICTORY_VK_SPARSE_DEFER=1` sends a sparse bind only with the first release that can reach its page. `VICTORY_VK_SPARSE_SPLIT_WAIT=1` sends a long bind flush in two.
- `h30_sparse=` tells the names of 1 to 16 MB that remaps wait for apart by size (`strong_by=[buf1-4m= buf4-8m= buf8-16m=]`) and by the kind of view (`strong_kinds=[srv:1-4m= uav:4-8m= ...]`). `srv_unk:` are the root SRVs whose length is our guess; they show with `VICTORY_VK_SPARSE_SRV_UNKNOWN_BROAD=0` only.
- The card timeline says how much of the time between a list's `Reset` and `Close` its thread had a processor (`title:record:`), for the whole window and for each long gap.
- **Taking idle pages back from the sparse pool is spread over frames (`VICTORY_VK_RECLAIM_FRAME_PAGES`, 128 a frame) only while the pool has free pages and the card is under 88 % of its budget.** When it is short, the pages go as fast as the releases ask, and no longer wait for a release that rebinds something anyway.
- **A growing sparse pool has its next blocks ready (`VICTORY_VK_SPARSE_SPARES`, 4 blocks, none from 85 % of the VRAM budget):** a release that backed many pages used to allocate each block itself. Choosing the blocks is also one look at them for each release, not one for each page.
- **Fixed page sets whose entries all fell into one hash slot:** a release that unbound many pages in use by descriptors took time with the square of their number.
- **An unmapped page's readers end at the unmap (`VICTORY_VK_SPARSE_UNMAP_STAMP`):** mapping another page there no longer waits for the newest work on the card.
- The slow-frame line also counts what the card's work waited for by name (`card_waits:`) and gives the longest sparse bind (`bind_land_max=`). The card timeline shows each bind's landing (`[bind]`) and names the wait behind a gap.
- **The frame-rate limit holds the game's own thread (`VICTORY_PACE_TITLE`):** it used to sleep on the submit thread, and the next frame's lists and fence signals waited behind it.
- **Memory reclaim no longer scans inside a frame:** the cold-page scan and the WDDM budget query run on a thread of their own (`VICTORY_VK_RECLAIM_ASYNC`), and empty blocks are freed without the pool's lock (`VICTORY_VK_SPARSE_FREE_UNLOCKED`).
- **No reclaim loop from 95 % of the VRAM budget (`VICTORY_VK_SPARSE_CUSHION_HIGH`):** the sparse pool keeps its 128 MB reserve up to the budget itself, where it used to give it back to the driver and allocate it again.
- **Thread priorities:** the present thread (`VICTORY_VK_PRESENT_PRIO`) and the release's parallel workers while they run a share (`VICTORY_VK_PAR_CEILING`) are no longer level with the game's job threads.
- **Ray-tracing upkeep stays out of busy frames (`VICTORY_VK_RT_UPKEEP`):** compaction copies and slab defragmentation used to be recorded in front of the game's own structure builds, up to 128 compactions per call and 16 MB of defragmentation in the same frame. They now come after them, one kind a frame, and wait while the game streams in many new structures. No build is put off.
- **Waiting for a swapchain image no longer blocks the present that frees one (`VICTORY_VK_ACQUIRE_SLICE`):** both need the swapchain's lock, and the wait held it.
- **The next flip's image is acquired a flip early (`VICTORY_VK_SPARE_IMAGE`):** a present that the driver holds up no longer stops the next frame's submissions.
- **Pipelines evicted together are destroyed a few at a time (`VICTORY_VK_PIPE_DESTROY_FRAME`, 8; 0: no limit):** the first sweep of a drive retires about 1,460, and destroying them all in one frame took 80 to 90 ms.
- **The rest of the release's helpers run above the game's job threads while a caller waits for them:** the hash, fill and copy pool (`VICTORY_VK_REL_CEILING`) and the descriptor sync's (`VICTORY_VK_SYNC_CEILING`). Hashes under 512 KiB stay on the submit thread (`VICTORY_VK_REL_PAR_MIN_KB`, `0` for no floor).
- **No burst of page look-ups one frame in 16 (`VICTORY_MEM_DONE_STAGGER`):** each frame now re-checks a sixteenth of the named pages.
- **Shorter guard re-arms:** re-armed hot runs are matched in one pass (`VICTORY_VK_UNKEPT_LINEAR`), and a release that backs new pages holds the protect locks for those pages only (`VICTORY_VK_ARM_SPLIT_BACKED`).
- **The descriptor ring's copy goes to the card before a release's memory work (`VICTORY_VK_RING_EARLY`):** it used to wait behind it, up to 44 ms in a slow frame, although neither needs the other.
- **New pages are write-guarded on a helper thread, 32 at a time (`VICTORY_VK_ARM_FRESH_ASYNC`):** a burst of 3,600 held the submit thread, and every game thread that mapped memory, for over 30 ms. Each page is copied once its own guard is set.
- **Whoever needs a page's write guard sets it, if the helper has not begun it (`VICTORY_VK_ARM_HELP`):** the submit thread slept until the helper got a processor, for a few microseconds of work, and the threads that copy new pages went at the pace of the one thread that guarded them (300 pages: 3.1 ms, now 1.6 where the system changes protections side by side).
- **New pages that follow one another are write-guarded with one system call (`VICTORY_VK_ARM_COALESCE`):** they went 8 at a time, and each call stops every processor for a moment (512 pages in one view: 64 calls, now 8). Pages that the game mapped one by one still take a call each, and are then guarded a few at a time as before.
- **Uploads of one release share pieces of the staging ring (`VICTORY_VK_STAGE_CARVE`):** each run of bytes used to take the ring's lock and a piece of its own first (1,000 runs: 0.96 ms on the submit thread, now 0.02), and copies in a row are one region for the card.
- **The staging ring's next 64 MB slab is made ahead of need (`VICTORY_VK_STAGING_SPARE`),** not by the release that finds the others full. It has a thread of its own (`VICTORY_VK_STAGING_SPARE_ASIDE`), since the watcher that made it at first also wakes the game's fence waits. It is made once less than a whole slab is free, or half a slab while the PC is short of memory. An upload that finds the ring full waits for the slab under way and no longer begins a second one, and the ring's lock is free meanwhile (48 MB of uploads a frame, longest frame: 42 ms, now 8; the watcher's longest turn: 70 ms, now 0.1; RTX 3070 Ti on Linux).
- **A release's wait for its write guards works from the other end than the helper:** both went from the front and met at every part, so the second thread saved nothing (200 re-arms: 1.4 ms, now 0.8).
- **The check of often-written pages starts beside the descriptor ring's copy (`VICTORY_VK_HOT_EARLY`):** it was the longest part of the memory work in half of the slow frames, and the submit thread did it after that copy.
- `VICTORY_VK_RING_OVERLAP=1` begins a release's memory work before the descriptor ring's write watch has answered, and sends the ring's copy from between two steps of it. It is off: in a drive the copy went out later and the card waited for it more often.
- **New pages are guarded and copied beside the rest of a release's bytes (`VICTORY_VK_FILL_BESIDE`):** the submit thread waited for them first. Most of that wait is for the write guards, not for the copying.
- **Streamed pages are write-guarded by the DirectStorage worker that filled them (`VICTORY_VK_PREARM_DSTORAGE`):** the release that first gives a page to the card set its guard, and nearly all of the wait for new pages was that. The release now finds it set and makes no system call. A page that the game writes before then opens whole after one fault, and its next streams leave it open for a while. A new view of such a page starts guarded too (`VICTORY_VK_PREARM_NEW_VIEW`). The `dstorage: last` line counts all of it (`ds_prearm=[...]`).
- **Fixed a rare crash when two game threads wrote the same unguarded page at once:** the second thread's fault was passed on as the game's own.
- **Threads that hold the memory engine's locks are raised, whoever they are (`VICTORY_MEM_PROTECT_CEILING`):** the game's streaming thread in `ReadFile`, a DirectStorage worker that commits a page and the reclaim's thread were not. The descriptor sync and the release wait for the same locks.
- **Naming a release's memory no longer goes over the same gigabytes for each list (`VICTORY_MEM_NAME_COVER`),** and the pool's pages are found by address when their last use is noted, not one by one in a hash map (`VICTORY_MEM_TAKE_DENSE`).
- **What a batch reads is noted once the whole group of batches is handed out (`VICTORY_VK_STAMP_AFTER_SUBMIT`),** and in one pass over the pool (`VICTORY_VK_STAMP_MANY`). The first form of that pass went over every page that the game had given up, twice for each batch; those are found by a bit for each page now.
- **The submitter's command pools are reset ahead, on a thread of their own (`VICTORY_VK_SCRATCH_AHEAD`).**
- **Mapping game memory again no longer commits it again (`VICTORY_MAP_CUTS`, now on):** Windows keeps such a page committed for as long as its section lives, and the repeated calls held game threads for tens of milliseconds in a streaming burst. The same now goes for QFV's own view of that memory (`VICTORY_ALIAS_CUTS`), which the submit thread and the storage workers read and write it through.
- **A storage worker holds the request lock at a raised priority (`VICTORY_DSTORAGE_CEILING`):** the workers run below the game's threads, so one could lose its processor with the lock held while the game's streaming waited to enqueue its next read.
- The card timeline also shows what the game's threads did in QFV's calls (`title:fence_wait`, `title:pipe_wait`, `title:sync_heaps`, `title:xmem_remap`, `title:fault_burst`, `title:dstorage_wait`, `title:record`, ...). For the time in which the card is dry and no job is pushed, it names the thread that pushes next, what it did, and how much of the time it had a processor. The submit thread's time is also split by part (`sub:release(stamp)`, `sub:hook(ring_take)`, `sub:mem_before(fill.stage)`, ...).
- Writing the card timeline no longer holds the submit thread. It looked at every span for each gap (68,767 of them: 6.5 s, which the hang watchdog reported); it goes over both once now, on a thread of its own.
- In the card timeline a release's first step is `sub:release(open)` now. It was `begin`, the same name as the memory work's `sub:mem_before(begin)`. `rel[...]` has `fill_guards=`: what the threads that copy new pages were at their write guards (all added up, only while the timeline is recorded).
- The card timeline shows what the submit thread did at each moment (`sub:idle_wait_title`, `sub:mem_before(...)`, `sub:hook`, `sub:present`, `sub:qsub`, ...), and sums it up for the time before each late submission.
- **A release of an earlier frame no longer makes every named page be looked up again:** the graphics and compute queues are often a frame apart, and the staggered re-check took that for a restart.
- The slow-frame log line names the longest part of a release's memory work (`mem_top=`), with the part of `begin` that it was (`begin.take`, ...), the copies of new pages apart from the hash (`fill`), and the early ring copy (`ring_early`).
- It also tells an acquire's and a present's wait for the swapchain's lock from the driver call (`acquire_ms=(lock=)`, `pres_lock_ms=`, `spare=`), and the ray-tracing line has the busiest frame's builds (`upkeep=`).
- **Streamed texture levels no longer hold the graphics queue behind a copy-back (`VICTORY_VK_IMAGE_ITEM_GFX`):** their copies already ran on that queue, but waited for the last copy-back or sparse bind first, and everything after them waited too.

All are on by default except where noted; `=0` turns each off. `VICTORY_VK_RECLAIM_SLICE_US` can limit the time a frame gives to taking cold pages (off).

## v0.4.0 — 2026-12-25

Major stability, VRAM management, visual quality, CPU/GPU performance, and launcher release.

### Highlights

#### Stability & Hang Fixes
- **Closed the shared descriptor-table race (`VICTORY_FIX_SHARED_TABLE_RACE`):** Replaced the flag-only check with a deadlock-safe per-table lock covering view copies, constant-block writes, and flag updates (0 torn tables in 18,000 racing builds vs 418 without the lock). Eliminates the dominant trigger of the intermittent shader-loop device loss while keeping `DEFAULT_LOOP_LIMIT=0`.
- **Six title crash/race fixes enabled by default** (`=0` to disable individually): mixer lock early-return unlock, null component read guard, frame-pool initialization race wait, reflection double-free guard, range resize lock, and full element-pool fallback.
- **Host correctness bundle:**
  - Flush pending saves cleanly on exit.
  - Propagate CPU texture `Unmap` notifications and allow shrunk write-once textures to regrow once VRAM pressure clears.
  - Fixed descriptor freelist reuse and ReBAR card-decoded descriptor race.
  - Fixed ray-tracing instance flag masking (`0xC1`) and BLAS compaction synchronization/overflow guards.
  - Fixed `pin_tree` concurrency race and increased shader compiler thread stacks.

#### VRAM & Long-Session Resilience
- **Dynamic streaming VRAM budget (`VICTORY_HOOK_VRAM_BUDGET`, on by default):** Monitors WDDM memory pressure and temporarily trims the streaming pool during spikes, then recovers smoothly once headroom returns.
- **Ray-tracing BLAS slab defragmentation (`VICTORY_VK_RT_DEFRAG`, on by default):** Fixed synchronization and slab-selection stalls and enabled automatic compaction/defragmentation, reclaiming hundreds of MB of fragmented RT slabs after heavy scenes and cutscenes.
- **Sparse pool cold-block shrinking (`VICTORY_VK_SPARSE_SHRINK`, on by default):** Removed the 13 GB card cap so 16 GB+ GPUs actively return unused 4 MB sparse blocks to the driver under pressure.

#### Visual Quality & Shader Translator (`direct-spv-v15`)
- **Fixed white foliage / tree flicker on camera motion (`VICTORY_RAY_TILE_ROWS`, on by default):** Clamps out-of-bounds tile rows in the atmosphere ray-tile pass so 1080p internal rendering no longer overflows the tile list by 70–90 tiles/frame and bleeds previous-frame sky onto foliage.
- **Per-quad LOD fade (`VICTORY_VK_LOD_FADE`, on by default):** Implements hardware per-quad fade masks so LOD cross-fades no longer pop abruptly.
- **Wave & ray correctness:** Added `MaximallyReconvergesKHR` + idle-wave loop skips (`VICTORY_WAVE_IDLE_LOOPS`), NaN/infinity/inverted ray-range guards (`VICTORY_SHADER_RAY_GUARD`), 1/256 texel point-sample rounding (`VICTORY_SHADER_POINT_ROUND`), and opt-in ray-query loop capping (default loop limit remains `0`).
- **Opt-in road/texture pop-in fix (`VICTORY_HOOK_STREAM_LATE=1`, off by default):** Boosts the starved streaming thread after a 60 ms pass so roads and world geometry stay sharp during fast drives (trades FPS on 6-core CPUs; available as a toggle in the launcher).

#### Performance
- **2 MiB large pages for title memory pools (`VICTORY_TITLE_LARGE_PAGES`, on by default):** Honors 2 MiB large-page allocation requests instead of masking them down to 4 KiB, cutting TLB misses by 4.4× (requires Windows *"Lock pages in memory"* right; cleanly falls back to 4 KiB without it).
- **Lock-free non-Class-B descriptor `create_pin`:** Cuts descriptor creation CPU cost on the command-recorder threads by ~1/3 (`−1.3 thread-ms/frame`).
- **Direct Class C texture uploads (`VICTORY_VK_CLASS_C_DIRECT`, on by default):** Uploads per-frame arena textures directly via `bufferRowLength` instead of row-by-row staging (`366 → 33 µs` at House, `407 → 167 µs` in City Walk).
- **Fixed PGO profile matching (`cargo xtask pgo-check`):** Pinned internal library crate versions to `0.0.0`, matched release `--target x86_64-pc-windows-msvc`, verified all 13 library crates against a fresh `qfv.profdata`, and gated future releases on `pgo-check`.

#### Launcher & CI
- **2 MiB Large Pages status & one-click setup:** Displayed on the Play readiness checklist, Advanced Paths badges, and startup warning banner (matching Resizable BAR), with an elevated one-click *"Enable Large Pages (Admin)"* button in *Advanced → Performance*.
- **New Advanced toggles:** Opt-in *"Boost texture and road streaming"* (`VICTORY_HOOK_STREAM_LATE`) and *"Save GPU fault dump on crash"* (`VICTORY_VK_FAULT_DUMP`, with crash dialog pointing to the dump path).
- **Faster release CI:** Parallelized runtime and launcher builds alongside CI verification and dropped the unused `diag` archive.

### Benchmarks vs `v0.3.0`

Measured on Ryzen 5 5600X (6c/12t), 32 GB RAM, RTX 5070 Ti 16 GB (ReBAR on), 4K output (`3840×2160`), Hardware RT, 16× AF, `release-thin` PGO (`x86-64-v3`, `mimalloc`), `DEFAULT_LOOP_LIMIT=0`:

| Route / Scenario | Mode | `v0.3.0` | `v0.4.0` | Delta |
|---|---|---:|---:|---:|
| Static house scene (4 laps) | 4K DLSS Perf | 23.82 / 23.45 ms (42.0 fps) | **23.7 / 23.3 ms (42.2 fps)** | −0.15 ms p50 (+0.2 fps) |
| Static house scene (4 laps) | 4K DLSS Quality | — | **28.1 / 28.1 ms (35.5 fps)** | new baseline (p99 32.6 ms, max 38 ms) |
| City street walk (2 laps) | 4K DLSS Perf | 27.6 / 26.9 ms (36.3 fps) | **26.8 / 26.5 ms (37.4 fps)** | **−0.8 ms mean / −0.45 ms p50 (+1.1 fps)** *(−1.2 ms draw-adjusted)* |
| Daytime city drive (2 laps) | 4K DLSS Perf | — | **26.6 / 24.8 ms (37.7 fps)** | new baseline (0 frames >125 ms) |
| Indoor club walk (2 laps) | 4K DLSS Perf | — | **26.9 / 26.7 ms (37.2 fps)** | new baseline (p99 38.0 ms) |
| Cutscene under 2.5 GB VRAM pressure (heaviest 30 s) | 4K DLSS Perf | 98 ms (1,998 MB demoted) | **28 ms (573 MB demoted)** | **−70 ms (−71%, 3.5× faster)** |
| City under 3.5 GB VRAM spike (from 40 s in) | 4K DLSS Perf | 311 ms (2,424 MB demoted) | **177 ms (1,315 MB demoted)** | **−134 ms (−43%)** |

> **Upgrade note:** This release updates the shader translator (`direct-spv-v15` + ray-tile fix), so your first launch will perform a one-time shader pipeline re-warm.
