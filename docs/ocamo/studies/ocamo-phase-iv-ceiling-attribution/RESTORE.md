# Recover Phase IV from the accepted version

1. Read [R2_ARCHIVE.json](R2_ARCHIVE.json) for the exact registry key and SHA-256. The same version lists all 324 independent trajectory receipts and 10,908 raw objects in [R2_ASSET_INDEX.json](R2_ASSET_INDEX.json). The objects retain their original R2 keys.
2. With authorized read access, copy each required object to a disposable compute workspace and check its exact size and SHA-256. Set the account endpoint and profile through the approved credential mechanism. Keep credentials and temporary signed URLs outside source and reports.
3. Obtain the byte-identical frozen source and transport tool archives from [SOURCE_IDENTITIES.json](execution/SOURCE_IDENTITIES.json), then verify the archive and member hashes before extracting. Public review copies omit restricted population and input-control manifests. The public code map records any endpoint or personal-path substitutions, with exact hashes for the original executed code.
4. For analysis, open the three public statistics files and the indexed authoritative reports. Scene pseudonyms preserve scene pairing, absolute estimates, confidences, coverage and negative results. R2 retains each full statistical archive and the restricted per-trajectory payloads. To reproduce execution on approved CPU, restore the frozen source, exact `PRETEST_FREEZE`, intended trajectory input manifests, dependencies, and linked module receipts. Use the recorded provider and package information in the worker receipts; preserve one-thread online benchmarking and the physical timing definitions. Full formal replay requires separately authorized source data and compute.
5. For an existing accepted run, resume from the immutable recovery manifest in the R2 registry and skip accepted units. Module III depends on the named Module I and II receipts. Keep the original pre-Test freeze, scene pairing, and artifact identities.

Example for an exact manifest reference, using an already configured read-only AWS profile:

```bash
aws --profile "$OCAMO_R2_PROFILE" --endpoint-url "$OCAMO_R2_ENDPOINT" \
  s3api get-object --bucket ocamo-research --key "$ASSET_KEY" "$DESTINATION"
printf '%s  %s\n' "$EXPECTED_SHA256" "$DESTINATION" | sha256sum -c -
```

[Final acceptance](FINAL_ACCEPTANCE.json) identifies coverage and limitations. [Billing and release](FINAL_BILLING_READBACK.json) records compute release and the R2 account invoice access boundary.
