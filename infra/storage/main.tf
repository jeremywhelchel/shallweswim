# Scratch bucket for the live GCS conformance test (tests/test_gcs_conformance.py).
# It holds only test leftovers and never application data.
resource "google_storage_bucket" "scratch" {
  name                        = var.scratch_bucket_name
  project                     = var.project_id
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  versioning {
    enabled = false
  }

  lifecycle_rule {
    condition {
      age = 1
    }
    action {
      type = "Delete"
    }
  }
}

# The test creates, patches, and deletes objects, so the operator needs
# objectUser on this bucket only.
resource "google_storage_bucket_iam_member" "operator_object_user" {
  bucket = google_storage_bucket.scratch.name
  role   = "roles/storage.objectUser"
  member = "serviceAccount:${var.local_operator_service_account}@${var.project_id}.iam.gserviceaccount.com"
}
