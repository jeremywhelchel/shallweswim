# Scratch Storage

This directory applies the scratch bucket for the live GCS conformance test
(`tests/test_gcs_conformance.py`, run with `--run-gcs`) and grants the local
operator identity `roles/storage.objectUser` on it. The bucket is private,
uniformly accessed, in the archive bucket's region, unversioned, and deletes
objects after one day because it holds only test leftovers. It never holds
application data and is unrelated to the archive bucket described in
[`../README.md`](../README.md). Keep Terraform state in the state bucket from
[`../monitoring/README.md`](../monitoring/README.md), under its own prefix.

## Required grant (owner action)

`shallweswim-terraform` needs permission to create and configure buckets, and
nothing on objects. Create a project custom role holding only the bucket
permissions and bind it to the identity:

```bash
gcloud iam roles create scratchBucketAdmin --project="$CLOUDSDK_CORE_PROJECT" \
  --title="Scratch bucket admin" \
  --permissions=storage.buckets.create,storage.buckets.get,storage.buckets.update,storage.buckets.getIamPolicy,storage.buckets.setIamPolicy

gcloud projects add-iam-policy-binding "$CLOUDSDK_CORE_PROJECT" \
  --member="serviceAccount:shallweswim-terraform@$CLOUDSDK_CORE_PROJECT.iam.gserviceaccount.com" \
  --role="projects/$CLOUDSDK_CORE_PROJECT/roles/scratchBucketAdmin"
```

This role is outside the local operator's conditional grant list in
[`../README.md`](../README.md), so only the project owner can grant it.

`roles/storage.admin` on the project also works, but it is a fallback only: it
grants full object write and delete on the archive bucket too, which breaks the
invariant in [`../README.md`](../README.md) that the job is the only production
writer to the archive.

## Validate, plan, apply

The credential is reached as in the monitoring README: export
`GOOGLE_IMPERSONATE_SERVICE_ACCOUNT=shallweswim-terraform@PROJECT_ID.iam.gserviceaccount.com`
(or prefix each command with
`GOOGLE_APPLICATION_CREDENTIALS="$SHALLWESWIM_TERRAFORM_CREDENTIALS"`).

```bash
terraform -chdir=infra/storage fmt -check
terraform -chdir=infra/storage init \
  -backend-config="bucket=$SHALLWESWIM_TERRAFORM_STATE_BUCKET" \
  -backend-config="prefix=storage"
terraform -chdir=infra/storage validate
TF_VAR_project_id="$CLOUDSDK_CORE_PROJECT" \
  terraform -chdir=infra/storage plan -out=storage.tfplan
terraform -chdir=infra/storage show storage.tfplan
TF_VAR_project_id="$CLOUDSDK_CORE_PROJECT" \
  terraform -chdir=infra/storage apply storage.tfplan
```

Then run the test:

```bash
SHALLWESWIM_GCS_CONFORMANCE_BUCKET=shallweswim-scratch uv run pytest --run-gcs -v tests/test_gcs_conformance.py
```
