# Helpers shared by train_model.R, app.R and the R Markdown report.

PREDICTORS <- c("pregnant", "glucose", "pressure", "triceps",
                "insulin", "mass", "pedigree", "age")

# One row per predictor: labels, input rules and whether the field may be left
# blank (only the variables that have missing values in SynthDiabetes2).
variable_info <- data.frame(
  variable = PREDICTORS,
  label = c("Pregnancies", "Plasma glucose", "Diastolic blood pressure",
            "Triceps skinfold", "2-hour serum insulin", "Body mass index",
            "Diabetes pedigree function", "Age"),
  unit = c("count", "glucose tolerance test", "mm Hg", "mm", "mu U/ml",
           "kg/m2", "score", "years"),
  min = c(0, 20, 20, 3, 5, 10, 0, 18),
  max = c(20, 300, 160, 100, 1000, 80, 3, 100),
  integer = c(TRUE, FALSE, FALSE, FALSE, FALSE, FALSE, FALSE, TRUE),
  optional = c(FALSE, TRUE, TRUE, TRUE, TRUE, TRUE, FALSE, FALSE)
)

model_labels <- c(
  Logistic_Regression = "Logistic Regression",
  Decision_Tree = "Decision Tree",
  Random_Forest = "Random Forest",
  SVM_RBF = "SVM (RBF kernel)",
  XGBoost = "XGBoost",
  Tuned_Random_Forest = "Random Forest (tuned)",
  Tuned_XGBoost = "XGBoost (tuned)"
)

metric_labels <- c(
  accuracy = "Accuracy", precision = "Precision",
  sens = "Recall / Sensitivity", sensitivity = "Recall / Sensitivity",
  spec = "Specificity", specificity = "Specificity", f_meas = "F1-score",
  roc_auc = "ROC-AUC", pr_auc = "PR-AUC", brier_score = "Brier score",
  brier_class = "Brier score"
)

# Validate user input. Returns a list: errors, warnings, and a one-row data
# frame ready for predict(). Blank optional fields stay NA so that the fitted
# recipe imputes them with the training-set median.
validate_inputs <- function(values, reference) {
  errors <- character(0)
  warnings <- character(0)
  row <- list()
  for (i in seq_len(nrow(variable_info))) {
    info <- variable_info[i, ]
    x <- values[[info$variable]]
    if (is.null(x) || length(x) != 1 || is.na(x)) {
      if (info$optional) {
        med <- reference$median[reference$variable == info$variable]
        warnings <- c(warnings, sprintf(
          "%s is blank: the training median (%s) is used.", info$label,
          format(med)))
        row[[info$variable]] <- NA_real_
      } else {
        errors <- c(errors, sprintf("%s is required.", info$label))
      }
      next
    }
    x <- suppressWarnings(as.numeric(x))
    if (is.na(x) || !is.finite(x)) {
      errors <- c(errors, sprintf("%s must be a number.", info$label))
    } else if (x < info$min || x > info$max) {
      errors <- c(errors, sprintf("%s must be between %s and %s.",
                                  info$label, info$min, info$max))
    } else if (info$integer && x != round(x)) {
      errors <- c(errors, sprintf("%s must be a whole number.", info$label))
    } else {
      r <- reference[reference$variable == info$variable, ]
      if (x < r$min || x > r$max) {
        warnings <- c(warnings, sprintf(
          "%s is outside the range seen in training (%s to %s).",
          info$label, format(r$min), format(r$max)))
      }
      row[[info$variable]] <- x
    }
  }
  list(errors = errors, warnings = warnings,
       data = if (length(errors)) NULL else as.data.frame(row)[PREDICTORS])
}
