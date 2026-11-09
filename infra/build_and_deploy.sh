#!/usr/bin/env bash

set -euo pipefail

# Run from the repository root: the build context is the whole repository and
# cloudbuild.yaml reads the manifests as infra/service.yaml and
# infra/capture-job.yaml.
if [ ! -f infra/cloudbuild.yaml ]; then
  echo "ERROR: run ./infra/build_and_deploy.sh from the repository root." >&2
  exit 1
fi

# With no argument the build deploys the service and then the job. The other
# modes serve a manifest schema hard cutover, which deploys the job before the
# service (infra/README.md, "Deploying a manifest schema change"):
#   --build-only          build and push the image, deploy nothing, and print
#                         the image tag (cloudbuild.yaml's _DEPLOY at "0").
#   --deploy-job TAG      deploy only the capture job on the existing image
#                         TAG, building nothing (_DEPLOY "job", _IMAGE_TAG).
#   --deploy-service TAG  deploy only the service on the existing image TAG,
#                         building nothing (_DEPLOY "service", _IMAGE_TAG).
# The three modes are mutually exclusive.
usage="Usage: ./infra/build_and_deploy.sh [--build-only | --deploy-job TAG | --deploy-service TAG]"
mode=all
image_tag=""
set_mode() {
  if [ "$mode" != all ]; then
    echo "ERROR: --build-only, --deploy-job, and --deploy-service are mutually exclusive." >&2
    echo "$usage" >&2
    exit 1
  fi
  mode=$1
}
while [ "$#" -gt 0 ]; do
  case "$1" in
    --build-only)
      set_mode build-only
      shift
      ;;
    --deploy-job | --deploy-service)
      set_mode "${1#--deploy-}"
      if [ "$#" -lt 2 ] || [ -z "$2" ] || [ "${2#--}" != "$2" ]; then
        echo "ERROR: $1 requires an image tag." >&2
        echo "$usage" >&2
        exit 1
      fi
      image_tag=$2
      shift 2
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      echo "$usage" >&2
      exit 1
      ;;
  esac
done

# The archive bucket, the project, and the region are installation-local, so
# they come from the operator environment rather than the repository. The
# build runs as the deploy identity, shallweswim-ci, in that project. Only the
# deploy steps read the bucket, so a build-only run does not require it.
required_vars=(CLOUDSDK_CORE_PROJECT CLOUDSDK_RUN_REGION)
if [ "$mode" != build-only ]; then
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

case "$mode" in
  all)
    "${submit[@]}" \
      --substitutions=_ARCHIVE_BUCKET="$SHALLWESWIM_ARCHIVE_BUCKET",_REGION="$CLOUDSDK_RUN_REGION"
    exit 0
    ;;
  job | service)
    "${submit[@]}" \
      --substitutions=_DEPLOY="$mode",_IMAGE_TAG="$image_tag",_ARCHIVE_BUCKET="$SHALLWESWIM_ARCHIVE_BUCKET",_REGION="$CLOUDSDK_RUN_REGION"
    exit 0
    ;;
esac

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
