# R helper functions and config parser for nbs-watershed-pipeline
# Uses strictly base R + recommended packages (like MASS/stats/graphics) without external dependencies

parse_yaml_flat <- function(filepath) {
  lines <- readLines(filepath, warn = FALSE)
  cfg <- list()
  for (line in lines) {
    line <- sub("#.*$", "", line)
    line <- trimws(line)
    if (nchar(line) == 0) next
    m <- regexec("^([A-Za-z_][A-Za-z0-9_]*)\\s*:\\s*(.*)$", line)
    match_res <- regmatches(line, m)[[1]]
    if (length(match_res) == 3) {
      key <- match_res[2]
      val_str <- trimws(match_res[3])
      # list [a, b, c]
      if (startsWith(val_str, "[") && endsWith(val_str, "]")) {
        inner <- substr(val_str, 2, nchar(val_str) - 1)
        items <- strsplit(inner, ",")[[1]]
        cfg[[key]] <- sapply(items, function(x) {
          x <- trimws(x)
          if (x %in% c("true", "True")) return(TRUE)
          if (x %in% c("false", "False")) return(FALSE)
          num <- suppressWarnings(as.numeric(x))
          if (!is.na(num)) return(num)
          gsub("[\"']", "", x)
        }, USE.NAMES = FALSE)
      } else {
        if (val_str %in% c("true", "True")) {
          cfg[[key]] <- TRUE
        } else if (val_str %in% c("false", "False")) {
          cfg[[key]] <- FALSE
        } else if (val_str %in% c("null", "~", "")) {
          cfg[[key]] <- NA
        } else {
          num <- suppressWarnings(as.numeric(val_str))
          if (!is.na(num)) {
            cfg[[key]] <- num
          } else {
            cfg[[key]] <- gsub("[\"']", "", val_str)
          }
        }
      }
    }
  }
  return(cfg)
}

get_config <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  cfg_path <- "config/run_config.yaml"
  if (length(args) > 0) {
    for (i in 1:length(args)) {
      if (args[i] == "--config" && i < length(args)) {
        cfg_path <- args[i + 1]
      }
    }
  }
  parse_yaml_flat(cfg_path)
}
