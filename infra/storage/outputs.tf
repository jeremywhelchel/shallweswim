output "scratch_bucket_name" {
  description = "Name of the scratch bucket; export it as SHALLWESWIM_GCS_CONFORMANCE_BUCKET."
  value       = google_storage_bucket.scratch.name
}
