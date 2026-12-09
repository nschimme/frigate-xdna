# Release process (Task 8.5)

One automated path from approved source to GHCR — no manual image
handling, no self-hosted runners. The owner merges to `main`, then
pushes a version tag; the `Release` workflow runs on pinned
`ubuntu-24.04` stock runners and does everything else, including
creating the GitHub Release with SBOM + manifest. There is exactly
one publication trigger (a pushed `v*` tag), so a version builds
exactly once. Manual dispatch is dry-run only by construction and
can never publish.

CI coverage of the two images: `build.yml` builds the XDNA1 appliance
(`packaging/xdna1/Dockerfile`) on every PR and push to
`main`, without pushing it. The XDNA2 appliance needs the private vendor
payload and is therefore built only by this workflow (a `workflow_dispatch`
dry-run is the pre-tag check); there is no PR-time XDNA2 image build.
Publishing an XDNA1 image is not part of this process and would need a
separate distribution-scope review.

The audited vendor payload is not in the repo and never enters CI
artifacts: it ships as a content-pinned tarball in a PRIVATE Backblaze
B2 bucket (`packaging/vendor-bundle.json` records bucket, bundle name
and sha256 — no secrets). The job downloads it by the exact filename
derived from the in-tree manifest, verifies its sha256 against the
committed receipt, extracts it, and verifies every file with
`verify_payload` plus a `vendor.lock.json` consistency check before
building. Staged input is deleted in an `always()` cleanup step.

## One-time owner setup (all required before first use)

1. **Backblaze B2.** Keep `B2_APP_KEY` (a secret of the `release`
   environment, so it is only exposed after the approval gate) and
   `B2_KEY_ID` (repository variable) set. The key is restricted to
   the private vendor bucket; it can only read the pinned bundle.
2. **Environment.** Create the `release` environment with required
   owner approval. The build/publish/attest job runs under it; the
   GitHub-Release job deliberately does not (it consumes no B2
   credential, and the publication gate is already crossed), so there
   is exactly one approval pause per release.
3. Nothing else: stock runners provide `docker`, `python3`, `git`
   and `gh`. No `/dev/accel` needed (release building is
   hardware-free), no self-hosted runner to maintain.

## Cutting a release

- **Release candidate:** `git push` tag `v0.1.0-rc.2` — only a
  pushed `v*` tag publishes. Publishes `:0.1.0-rc.2` and
  `:sha-<short>` only — never `:latest`.
- **Stable:** `git push` tag `v0.1.0` — only a pushed `v*` tag
  publishes. Publishes `:0.1.0`, `:0.1`, `:0`, `:latest` and
  `:sha-<short>` — all tags resolve to one digest (asserted in the
  job; divergence fails).
- **Dry run** (recommended first): Actions → Release → Run workflow
  (optionally with a `version_tag`). Builds, generates SBOM/manifest
  and runs the image sanity gate against the local image, then
  uploads the SBOM, release manifest and package inventory as the
  `release-records` workflow artifact. Pushes, attests and creates
  nothing: no image push, no attestations, no GitHub Release (each
  job runs on a fresh runner with no shared image store, so
  cross-job validation only applies to pushed digests). Dispatch can
  never publish, so the requested version cannot diverge from the
  built SHA.
- **First publish visibility.** GHCR packages publish private by
  default. The package already exists from the failed `v0.1.0-rc.1`
  attempt (pushed image, no usable release). After `v0.1.0-rc.2`
  completes, handle/remove the failed rc.1 package version first,
  then switch the `frigate-xdna` package to Public in its settings
  before the anonymous-pull smoke — otherwise the pull check fails
  on authorisation rather than proving public availability.
- **Pinned inputs.** The base image is digest-pinned
  (digest-only `ubuntu@sha256:008173c2…`, i.e. docker.io 24.04;
  bump deliberately with a fresh `base-packages.txt` inventory,
  which the workflow records per release). Build-tool versions are pinned in `packaging/Dockerfile`
  (`pip`/`setuptools`/`wheel`); runtime/test pins live in
  `requirements.lock` and `packaging/constraints-*.txt`. No floating
  `--upgrade` remains on the release path.

## What the workflow proves per release

- Exact tag SHA checked out (dirty tree refuses).
- Vendor payload byte-identical to the audited manifest; lock
  consistent; versions never regenerated in the job.
- `linux/amd64` build from `packaging/Dockerfile` + exact source tree
  with OCI labels (source/revision/version/created; licences name the
  split between MIT project code and AMD-EULA/third-party terms).
  The same tag version + source SHA are baked into
  `/opt/fxdna/build-identity.json` (`FXDNA_VERSION`/`FXDNA_REVISION`
  build args); startup output, status, and `fxdna --version` report
  that baked identity, never a mutable image tag. The sanity gate
  compares the reported identity with the expected version/revision
  pre-push and post-push, and refuses an image that reports a
  development build.
- CycloneDX SBOM + release manifest (source SHA, image digest, vendor
  manifest digest, recipe ID, base image) regenerated from release
  inputs — never the checked-in 8.4 report. Published manifests
carry the GHCR `image_digest`; dry-run manifests carry `null` plus
the `local_image_id` instead.
- OIDC build-provenance + SBOM attestations on the pushed digest.
- Post-push pull-by-digest into a clean environment: image starts,
  `fxdna --help`/`health`, legal notices present, native worker
  present with no forbidden linkage, no `.onnx`/`.rai`/credentials,
  in-image vendor manifest matches the release record.
- SBOM + manifest attached to the GitHub Release (release events);
  workflow artifacts otherwise. Vendor payload, models and keys never
  leave the builder.

## Compatibility (conservative)

Certified: Ryzen AI Max 300 / Strix Halo — the tested platform as
recorded in `docs/RELEASE-8.4.md`. Other XDNA2 platforms: not yet
certified. `latest` is only ever published for stable releases.
