variable "project_id" {
  description = "GCP project containing the Shall We Swim deployment."
  type        = string
}

variable "region" {
  description = "Location of the scratch bucket; the same region as the archive bucket."
  type        = string
  default     = "us-east4"
}

variable "scratch_bucket_name" {
  description = "Name of the scratch bucket the live GCS conformance test runs against."
  type        = string
  default     = "shallweswim-scratch"
}

variable "local_operator_service_account" {
  description = "Account id of the local operator identity that runs the conformance test."
  type        = string
  default     = "shallweswim-local-operator"
}
