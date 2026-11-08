#!/usr/bin/env bash

set -euo pipefail

# Run from the repository root: the build context is the whole repository and
# cloudbuild.yaml reads the manifests as infra/service.yaml and
# infra/capture-job.yaml.
if [ ! -f infra/cloudbuild.yaml ]; then
  echo "ERROR: run ./infra/build_and_deploy.sh from the repository root." >&2
  exit 1
fi

# --build-only builds and pushes the image but deploys neither the service
# nor the job (cloudbuild.yaml's _DEPLOY substitution), for a manifest schema
# change, which deploys the job first by hand (infra/README.md, "Deploying a
# manifest schema change").
build_only=0
for arg in "$@"; do
  case "$arg" in
    --build-only) build_only=1 ;;
    *)
      echo "ERROR: unknown argument: $arg" >&2
      echo "Usage: ./infra/build_and_deploy.sh [--build-only]" >&2
      exit 1
      ;;
  esac
done

# The archive bucket, the project, and the region are installation-local, so
# they come from the operator environment rather than the repository. The
# build runs as the deploy identity, shallweswim-ci, in that project. Only the
# deploy steps read the bucket, so a build-only run does not require it.
required_vars=(CLOUDSDK_CORE_PROJECT CLOUDSDK_RUN_REGION)
if [ "$build_only" -eq 0 ]; then
  required_vars=(SHALLWESWIM_ARCHIVE_BUCKET "${required_vars[@]}")
fi
for required in "${required_vars[@]}"; do
  if [ -z "${!required:-}" ]; then
    echo "ERROR: $required is unset or empty." >&2
    echo "Set it in .env/.envrc (see .env.example), then re-run this script." >&2
    exit 1
  fi
done

submit=(
  gcloud builds submit --config infra/cloudbuild.yaml
  --project="$CLOUDSDK_CORE_PROJECT"
  --service-account="projects/$CLOUDSDK_CORE_PROJECT/serviceAccounts/shallweswim-ci@$CLOUDSDK_CORE_PROJECT.iam.gserviceaccount.com"
)

if [ "$build_only" -eq 0 ]; then
  "${submit[@]}" \
    --substitutions=_ARCHIVE_BUCKET="$SHALLWESWIM_ARCHIVE_BUCKET",_REGION="$CLOUDSDK_RUN_REGION"
  exit 0
fi

# With the log stream suppressed, stdout carries only the finished build's
# id, which is the image tag; gcloud still prints the build's log URL on
# stderr, so the build can be followed in the console.
build_id=$("${submit[@]}" \
  --substitutions=_DEPLOY=0,_REGION="$CLOUDSDK_RUN_REGION" \
  --suppress-logs \
  --format='value(id)')
if [ -z "$build_id" ]; then
  echo "ERROR: the build finished but gcloud printed no build id." >&2
  echo "Find it with: gcloud builds list --project=\"\$CLOUDSDK_CORE_PROJECT\" --limit=1" >&2
  exit 1
fi
echo "Build only: image pushed, nothing deployed."
echo "Image: $CLOUDSDK_RUN_REGION-docker.pkg.dev/$CLOUDSDK_CORE_PROJECT/gcr/shallweswim:$build_id"
echo "IMAGE_TAG=$build_id"
