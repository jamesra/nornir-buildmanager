# nornir-buildmanager

Constructs 2D and 3D datasets from 2D image mosaics using the Nornir tools.

## Quick start

- CLI entrypoint: `nornir-build`
- Typical import: `nornir-build ImportIDoc /data/volume /data/idoc`
- Typical preparation (legacy 8-bit TEM): `nornir-build Prune /data/volume -InputFilter Raw8 -Downsample 4 -Channels TEM -DefaultThreshold 10.0`
- Typical registration: `nornir-build Mosaic /data/volume -InputFilter Raw8 -InputTransform Prune`

### VolumeData.xml locations (ImportIDoc)

`VolumeData.xml` is hierarchical, not a single file at the volume root:

| Path | What it records |
|------|-----------------|
| `<volume>/VolumeData.xml` | Volume + `Block_Link` (written when the TEM block is created / Volume is dirty) |
| `<volume>/TEM/VolumeData.xml` | Block + `Section_Link` list (written when Block membership/attribs are dirty, e.g. new section) |
| `<volume>/TEM/<section>/VolumeData.xml` | Section container (when Section is dirty) |
| `<volume>/TEM/<section>/TEM/VolumeData.xml` | Channel / transform / filter metadata (when those containers are dirty) |

ImportIDoc uses `yield from` ToMosaic so `_SaveNodes` can write after each meta-data unit (Volume/Block/Section/Channel/Filter), matching MRC/DM4 — not only after the entire idoc finishes. Each **dirty** linked container rewrites its own `VolumeData.xml`. Crash mid-import leaves prior structure recoverable when those nodes were already yielded.

### VolumeData dirty / save ownership

Contract for pipeline stages and volumemanager getters:

| Rule | Behavior |
|------|----------|
| Who creates children | Setters / `GetOrCreate*` / `UpdateOrAddChild*` — **not** ordinary getters |
| Getters | Prefer find-or-empty (e.g. `BlockNode.NonStosSectionNumbers` returns `frozenset()` if missing; does not create) |
| Dirty flags | `_AttributesChanged` / `_ChildrenChanged` on the mutated node; linked children do **not** bubble dirtiness to parents |
| Stage return value | Yield / return the node that should be saved (often Block or Volume after membership changes) |
| `_SaveNodes` | If the object is an `ElementTree.Element` (including `XElementWrapper`), save **that node**, do not iterate its children. Generators/iterables of nodes are saved one-by-one; `None` entries skipped |

Regression coverage: `tests/test_import_volumedata_save.py`.

### Environment variables (XML-to-SQLite metadata port)

`VolumeData.xml` stays the source of truth. Read only in `nornir_buildmanager/metadata/feature_flags.py`.

| Variable | Default | Effect |
|----------|---------|--------|
| `NORNIR_VOLUME_METADATA_SHADOW_SQLITE` | **on** (since 2026-10-29); `0` / `false` / `no` / `off` turns it off | After each successful container `VolumeData.xml` save, upsert that container into `VolumeData.db` at the volume root (and compare it with the saved file when `NORNIR_VOLUME_METADATA_SHADOW_VERIFY` is on). Errors and mismatches are logged as warnings naming the container; the XML save never fails because of them. XML bytes are unchanged. Cost, measured on a local SSD with a 331-container volume: a save that rewrites every container takes about 15% longer (0.63–0.71 s vs 0.52–0.64 s), and a save with nothing to write about 0.04 s longer. One connection per database is reused for all containers of one `Save` call. A network share adds its own latency to each write. Each sync also records the file's size and modification time in `container_signatures`. When a container loads, a file that no longer matches (a hand edit, or a save by a build without the shadow) is re-synced from the bytes just read and logged at INFO ("changed outside the pipeline"); a file that matches costs a dictionary lookup, and each process reads the signature table once per volume. Measured on a local SSD, 403-container volume: no measurable difference with the table cached (0.47-0.61 s vs 0.53-0.63 s per full load), about 0.1 s once per process to read the table. A database from before signatures existed is signed container by container as each loads (one upsert each, once). |
| `NORNIR_VOLUME_METADATA_READ_SQLITE` | off; `1` / `true` / `yes` / `on` turns it on | When a container's `VolumeData.xml` is loaded, also load that container's rows from `VolumeData.db` and, if they match the file exactly, build the loaded tree from them; pipeline XPath runs on that tree unchanged. The file is still parsed for the check, so this is not faster yet. A missing database, an older schema (migrated, then used from the next load), a newer schema, a container with no rows, or any difference falls back to the parsed file with a warning, once per volume or container. Keep `NORNIR_VOLUME_METADATA_SHADOW_SQLITE` on as well, or every save leaves the database behind and loads fall back. |
| `NORNIR_VOLUME_METADATA_SHADOW_VERIFY` | off; `1` / `true` / `yes` / `on` turns it on | After each shadow upsert, reload the container's rows from `VolumeData.db` and compare them with the saved XML, logging any difference as a warning. Off in builds since 2026-11-02: on srv the reload and comparison were about a quarter of a Grid32 refine pair. The metadata tests and port checks turn it on. The shadow itself parses the bytes it just wrote rather than reading the file back, unless the file changed since the write. |
| `NORNIR_METADATA_SAVE_INTERVAL_S` | `30` | Containers a stage puts on a save checkpoint (`volumemanager/save_throttle.py`; the output StosGroup of grid refine, ScaleVolumeTransforms, LinearizeVolume and SliceToVolume) are saved at most this often, plus when each pipeline `Iterate` ends and when the pipeline exits. A killed run loses at most this many seconds of that metadata; refine redoes pairs whose `InputTransformChecksum` was not saved. `0` saves after every step, as before. Read in `save_throttle.py`, not `feature_flags.py`. |

`VolumeData.db` connections (shadow write and `nornir-migrate-volume`) use the WAL journal only on a local disk. On a network share (`cifs`, `smb3`, `nfs`, `9p`, `drvfs`, `virtiofs`, any `fuse` mount, a UNC `\\server\share` path, or a Windows mapped network drive), or when the filesystem cannot be identified, they use the rollback journal (`DELETE`), because WAL's shared-memory file is unsafe across machines. In the dev container `/workspace` and other host folders are `9p`/`virtiofs` mounts, so a volume there gets `DELETE`. The choice is logged at INFO once per database (`nornir_buildmanager.metadata.sqlite_journal`). Connections wait up to 30 s for another process's lock before failing with `database is locked`.

Every write to `VolumeData.db` (a shadow container upsert, a `nornir-migrate-volume` save) also holds an exclusive lock on `VolumeData.db.lock` beside it (`flock` on Linux/macOS, `msvcrt.locking` on Windows), so writers in different processes or threads take turns; a whole-tree save is one transaction, so a failed save leaves the previous tree. A save writes only the rows that differ from what is stored (unchanged nodes keep their row ids), and a container upsert leaves the rows of the containers it links to alone. A writer waits up to 30 s for the lock; a shadow write that times out logs a warning and the XML save still succeeds. The `.lock` file is left in place and is safe to delete when nothing is writing. Readers do not take it.

**Build a volume from one machine at a time.** The lock only works between processes on the same machine: a test on 2026-10-29 had the Windows host and a dev container (CIFS mounted with `nobrl`) each take `VolumeData.db.lock` while the other held it. When both saved the same volume at once, the container's `VolumeData.xml` save failed after 5 of 15 saves (`OSError: Invalid argument` on `VolumeData.xml.tmp`), and that container's SQLite rows lagged the XML by one save. XML saves themselves have no cross-machine lock, so this holds with or without the SQLite shadow.

Test-only: `tests/test_metadata_sqlite_concurrency.py` runs several writer processes through the shadow write at once. Its network-share test runs only when `NORNIR_VOLUME_METADATA_NET_TEST_PATH` names a writable folder on a network share (in the dev container, a share mounted with `NORNIR_NET_MOUNTS=1`, for example `/storage4`); it creates a `nornir-metadata-net-test-*` subfolder there and deletes it afterwards. Run it on the Windows host against the same share to cover the `msvcrt.locking` path.

`tests/test_metadata_sqlite_read_timings.py` copies `PlatformRaw/PMG/6259_Registered` from `TESTINPUTPATH` into `TESTOUTPUTPATH`, builds `VolumeData.db`, and prints a single `TIMINGS` JSON line with median load, no-op save and full-rewrite save seconds (flags off, the shadow default, and shadow+read on) plus PMG sqlite-fallback exempt counts. Set `NORNIR_VOLUME_METADATA_TIMINGS_VOLUME_PATH` to an existing writable copy of that volume to skip the copy step (`feature_flags.timings_volume_path()`).

## Documentation

- **Full manual and API (umbrella):** [https://nornir.github.io/](https://nornir.github.io/)
- **This package:** [Packages — nornir-buildmanager](https://nornir.github.io/packages/nornir_buildmanager.html)
- **API reference:** [`nornir_buildmanager` module](https://nornir.github.io/api/nornir_buildmanager.html)
- **VikingXML Version 2:** nested `Sections` / `StosGroup` layout — see the package page above

## Dashboard progress tracks (TEMBuild / TEMAlign)

TEM scripts publish MQTT `iterate_progress` events consumed by `nornir-dashboard`.
In addition to automatic PipelineManager `<Iterate>` tracks (`iterate:{VariableName}`),
these stage-specific `track_id`s are emitted:

| Track id | Stage |
|----------|-------|
| `import_idoc:sections` | ImportIDoc (per `.idoc` / section unit) |
| `import_idoc:tiles` | ImportIDoc tile convert (nested, depth 1) |
| `stos_overlays:jobs` | AssembleStosOverlays |
| `stos_chain:mappings` | SelectBestRegistrationChain |
| `stos_refine:files` | RefineSectionAlignment |
| `stos_brute:pairs` | AlignSections / StosBrute (nested filter pairs, depth 1) |
| `slice_to_volume:sections` | SliceToVolume (per registration-tree mapping step) |
| `scale:{group}` / `blend:{group}` | ScaleVolumeTransforms / LinearizeVolume |
| `mosaic_to_volume:sections` | MosaicToVolume (per matching channel) |
| `assemble:rows` | Assemble pyramid row build (depth 1) |
| `vikingxml:sections` / `vikingxml:channels` / `vikingxml:stos:*` | CreateVikingXML (section + nested channel + stos) |
| `chain` / `pipeline:{Name}` | `--then` chain: the depth-0 `Pipelines` bar and one sticky track per finished step |
| `pipeline:skipped:{k}` | `--then` step `k` skipped by `-start-at` / `-stop-after` (label `Name (k/N) skipped`, payload `state: skipped`) |

### TEMAlign expected bars (`TEMAlign.sh`)

| Pipeline stage | Expected tracks |
|----------------|-----------------|
| CreateBlobFilter | `iterate:SectionNode`, `iterate:ChannelNode` |
| AlignSections | `iterate:mapping_node` + `stos_brute:pairs` |
| AssembleStosOverlays | `stos_overlays:jobs` |
| SelectBestRegistrationChain | `stos_chain:mappings` |
| RefineSectionAlignment | `iterate:MappingNodeObj` + `stos_refine:files` (+ refine pass tracks) |
| CreateVikingXML | `vikingxml:sections`, `vikingxml:channels`, `vikingxml:stos:*` |
| SliceToVolume | `slice_to_volume:sections` (+ block/map/group Iterate) |
| ScaleVolumeTransforms / LinearizeVolume | `scale:*` / `blend:*` |
| MosaicToVolume | `mosaic_to_volume:sections` |
| Assemble | section Iterate + `assemble:rows` |
| MosaicReport | `CurseProgress` op track |
| ExportImages | `iterate:ChannelNode`, `iterate:FilterNodeObj` |

Full stage-by-stage audit: [`docs/temalign_progress.md`](docs/temalign_progress.md).

Use `nornir_buildmanager.progress.report_iterate` for new stage tracks.

## Where user-facing documentation goes

User-facing documentation lives in the umbrella repository ([jamesra/nornir](https://github.com/jamesra/nornir)), not in this package:

- Package page: `docs/packages/nornir_buildmanager.rst`
- How-to guides and manuals: `docs/guides/`
- API reference: `docs/api/nornir_buildmanager.rst`

Keep this README a short landing page that links to the published manual; do not add long guides or hand-maintained API listings here. Never edit the built site in `nornir.github.io`; it is CI deploy output (see `docs/development/publishing_documentation.rst` in the umbrella).
