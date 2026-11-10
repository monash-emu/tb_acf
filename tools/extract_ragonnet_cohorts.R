# Stub Inputs so upstream load_data.R can run without review_classes.R.
# The notebook injects the fetched load_data body at PLACEHOLDER below.

Inputs <- list(
  new = function() {
    self <- new.env(parent = emptyenv())
    self$cohorts <- list()
    self$add_cohort <- function(
      author, smear_status, cohort_name, year_range, cohort_size,
      times, perc_death, perc_alive, age_distribution = NULL
    ) {
      if (is.null(cohort_size)) return(invisible(NULL))
      if (is.null(perc_death)) perc_death <- 100 - perc_alive
      times <- as.numeric(times)
      perc_death <- as.numeric(perc_death)
      if (!(0 %in% times)) {
        times <- c(0, times)
        perc_death <- c(0, perc_death)
      }
      age_txt <- NA_character_
      if (!is.null(age_distribution)) {
        age_txt <- paste(vapply(age_distribution, function(v) {
          sprintf("%s-%s:%s", v[[1]], v[[2]], v[[3]])
        }, character(1)), collapse = ";")
      }
      id <- length(self$cohorts) + 1L
      self$cohorts[[id]] <- list(
        cohort_id = id,
        author = author,
        smear_status = smear_status,
        cohort_name = if (is.null(cohort_name)) "" else as.character(cohort_name),
        year_start = as.integer(year_range[[1]]),
        year_end = as.integer(year_range[[2]]),
        cohort_size = as.integer(cohort_size),
        times = times,
        perc_death = perc_death,
        age_distribution = age_txt
      )
      invisible(NULL)
    }
    self
  }
)

# PLACEHOLDER_SOURCE_LOAD_DATA

cohorts_df <- do.call(rbind, lapply(inputs$cohorts, function(c) {
  data.frame(
    cohort_id = c$cohort_id, author = c$author, smear_status = c$smear_status,
    cohort_name = c$cohort_name, year_start = c$year_start, year_end = c$year_end,
    cohort_size = c$cohort_size, age_distribution = c$age_distribution,
    stringsAsFactors = FALSE
  )
}))
obs_df <- do.call(rbind, lapply(inputs$cohorts, function(c) {
  data.frame(
    cohort_id = c$cohort_id, time_years = c$times, perc_death = c$perc_death,
    stringsAsFactors = FALSE
  )
}))
out_dir <- Sys.getenv("RAGONNET_OUT_DIR", unset = ".")
stamp <- Sys.getenv("RAGONNET_STAMP", unset = "")
suffix <- if (nzchar(stamp)) paste0("_", stamp) else ""
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
write.csv(
  cohorts_df,
  file.path(out_dir, paste0("ragonnet_cohorts", suffix, ".csv")),
  row.names = FALSE
)
write.csv(
  obs_df,
  file.path(out_dir, paste0("ragonnet_observations", suffix, ".csv")),
  row.names = FALSE
)
