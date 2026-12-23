# Shiny application - Diabetes Classification (educational demonstration).
# Loads the saved workflow and result files; it never retrains a model.

library(shiny)
library(bslib)
library(DT)
library(plotly)
library(readr)
library(workflows)  # predict() method for the saved workflow
library(parsnip)
library(recipes)    # preprocessing stored inside the workflow
library(ranger)     # engine of the selected model

source("R/helpers.R")

required_files <- file.path("models", c(
  "final_workflow.rds", "selected_model.txt", "test_metrics.csv",
  "test_predictions.csv", "candidate_ranking.csv", "confusion_matrix.csv",
  "roc_curve.csv", "pr_curve.csv", "best_hyperparameters.csv",
  "training_reference.csv", "class_distribution.csv",
  "data_dictionary_audit.csv", "data_split_summary.csv",
  "variable_importance.csv"))
missing_files <- required_files[!file.exists(required_files)]
if (length(missing_files)) {
  stop("Missing files: ", paste(missing_files, collapse = ", "),
       ". Run train_model.R from the project root first.")
}

read_result <- function(name) {
  read_csv(file.path("models", name), show_col_types = FALSE)
}
final_fit <- readRDS("models/final_workflow.rds")
selected <- readLines("models/selected_model.txt", warn = FALSE)[1]
selected_label <- unname(model_labels[selected])
# If retraining ever selects another algorithm, load its engine package.
engine_package <- c(Tuned_XGBoost = "xgboost", XGBoost = "xgboost",
                    SVM_RBF = "kernlab", Decision_Tree = "rpart")[selected]
if (!is.na(engine_package)) loadNamespace(engine_package)
test_metrics <- read_result("test_metrics.csv")
predictions <- read_result("test_predictions.csv")
ranking <- read_result("candidate_ranking.csv")
confusion <- read_result("confusion_matrix.csv")
roc_data <- read_result("roc_curve.csv")
pr_data <- read_result("pr_curve.csv")
hyper <- read_result("best_hyperparameters.csv")
reference <- as.data.frame(read_result("training_reference.csv"))
class_dist <- read_result("class_distribution.csv")
audit <- read_result("data_dictionary_audit.csv")
split_summary <- read_result("data_split_summary.csv")
importance <- read_result("variable_importance.csv")

metric_value <- function(name) {
  test_metrics$.estimate[test_metrics$.metric == name]
}
cell <- function(pred, truth) {
  confusion$Freq[confusion$Prediction == pred & confusion$Truth == truth]
}
n_train <- sum(split_summary$n[split_summary$partition == "train"])
n_test <- sum(split_summary$n[split_summary$partition == "test"])

default_values <- c(pregnant = 3, glucose = 119, pressure = 74, triceps = 30,
                    insulin = 120, mass = 32.8, pedigree = 0.38, age = 29)

input_field <- function(i) {
  v <- variable_info[i, ]
  label <- sprintf("%s (%s)%s", v$label, v$unit,
                   if (v$optional) " - optional" else "")
  numericInput(v$variable, label, value = default_values[[v$variable]],
               min = v$min, max = v$max,
               step = if (v$integer) 1 else if (v$variable == "pedigree") 0.01 else 0.1)
}

descriptions <- data.frame(
  Variable = c(PREDICTORS, "diabetes"),
  Description = c(
    "Number of times pregnant",
    "Plasma glucose concentration (glucose tolerance test)",
    "Diastolic blood pressure (mm Hg)", "Triceps skin fold thickness (mm)",
    "2-hour serum insulin (mu U/ml)", "Body mass index",
    "Diabetes pedigree function", "Age (years)",
    "Outcome class: pos (positive) or neg (negative)"),
  Role = c(rep("Predictor", 8), "Target"),
  `Missing (%)` = audit$missing_pct[match(c(PREDICTORS, "diabetes"), audit$variable)],
  check.names = FALSE)

simple_table <- function(df, ...) {
  datatable(df, rownames = FALSE, class = "compact stripe",
            options = list(dom = "t", pageLength = 50, scrollX = TRUE,
                           ordering = FALSE), ...)
}

ui <- page_navbar(
  title = "Diabetes Classification",
  theme = bs_theme(version = 5, primary = "#176B87"),
  fillable = FALSE,
  footer = div(
    class = "container-fluid text-center small text-muted border-top py-2 mt-3",
    strong("Synthetic data - not a medical device. "),
    "Do not use for diagnosis, screening or treatment decisions. ",
    "Hiba Loughzal, SDBDIA3A - Machine Learning with R."),

  nav_panel(
    "Prediction",
    layout_sidebar(
      fillable = FALSE,
      sidebar = sidebar(
        width = 330, open = "always",
        h5("Predictor values"),
        lapply(seq_len(nrow(variable_info)), input_field),
        sliderInput("threshold", "Classification threshold",
                    min = 0.05, max = 0.95, value = 0.5, step = 0.05),
        actionButton("predict", "Run Prediction", class = "btn-primary w-100"),
        actionButton("reset", "Reset values", class = "btn-outline-secondary w-100")
      ),
      card(card_header("Prediction result"), uiOutput("prediction_result")),
      card(card_header("How to read this result"),
        p("The probability is the output of the saved model for the positive class. ",
          "The class is POSITIVE when the probability is at least equal to the ",
          "threshold. Moving the slider changes only the class, never the probability."),
        p("Optional fields may be left blank; the model then imputes the median ",
          "learned on the training data. The 0.50 threshold is a convention, not a ",
          "clinically validated cut-off."))
    )
  ),

  nav_panel(
    "Model Evaluation",
    p(class = "text-muted",
      sprintf(paste("%s evaluated on the held-out test set (%d observations).",
                    "Class metrics use a fixed threshold of 0.50; the slider of",
                    "the Prediction tab does not change them."),
              selected_label, n_test)),
    layout_column_wrap(
      width = "220px", fill = FALSE,
      !!!lapply(c("accuracy", "precision", "sensitivity", "specificity",
                  "f_meas", "roc_auc", "pr_auc", "brier_score"), function(m)
        value_box(title = metric_labels[[m]],
                  value = sprintf("%.3f", metric_value(m)),
                  p(if (m == "brier_score") "lower is better" else "higher is better")))
    ),
    layout_column_wrap(
      width = "420px",
      card(card_header("ROC curve"), plotlyOutput("roc_plot", height = 380)),
      card(card_header("Precision-recall curve"),
           plotlyOutput("pr_plot", height = 380))
    ),
    card(card_header("Confusion matrix (threshold 0.50)"),
         tableOutput("confusion_table")),
    card(card_header("Model comparison - five-fold cross-validation (training data)"),
         plotlyOutput("cv_plot", height = 360), DTOutput("ranking_table")),
    card(card_header("Test-set predictions"), DTOutput("predictions_table"))
  ),

  nav_panel(
    "Model & Data",
    card(card_header("Dataset"),
      p(code("mlbench::SynthDiabetes2"), ": a fully synthetic dataset of 768 ",
        "observations and 9 variables that mimics the historical Pima diabetes ",
        "data. No row corresponds to a real person."),
      p(sprintf("Classes: %s.", paste(sprintf("%s = %d (%.1f%%)",
        class_dist$diabetes, class_dist$n, class_dist$percent), collapse = ", "))),
      DTOutput("variables_table")),
    card(card_header("Methodology"),
      tags$ol(
        tags$li(sprintf("Stratified 80/20 split: %d training and %d test observations (seed 2026).", n_train, n_test)),
        tags$li("Preprocessing with recipes: median imputation, zero-variance removal, normalisation; re-estimated inside every fold."),
        tags$li("Five algorithms compared with stratified five-fold cross-validation."),
        tags$li("Random Forest and XGBoost tuned on the training folds only."),
        tags$li("Selection by highest mean cross-validation ROC-AUC, then one evaluation on the test set."))),
    layout_column_wrap(
      width = "420px",
      card(card_header("Selected model and hyperparameters"),
           h4(selected_label), p("1000 trees (fixed)."), DTOutput("hyper_table")),
      card(card_header("Variable importance (training data)"),
           plotlyOutput("importance_plot", height = 320))
    ),
    card(card_header("Limitations"),
      tags$ul(
        tags$li("Synthetic data: the performance says nothing about real patients."),
        tags$li("Small test set, so test metrics carry substantial uncertainty."),
        tags$li("Insulin and triceps have many missing values, imputed by a single median."),
        tags$li("No external validation, calibration correction or fairness audit."),
        tags$li("Sensitivity at the 0.50 threshold is low: many positive cases are missed.")))
  )
)

server <- function(input, output, session) {
  current_values <- reactive(
    setNames(lapply(PREDICTORS, function(v) input[[v]]), PREDICTORS))
  result <- reactiveVal(NULL)

  observeEvent(input$predict, {
    values <- current_values()
    checked <- validate_inputs(values, reference)
    if (length(checked$errors)) {
      result(list(errors = checked$errors, values = values))
      return()
    }
    outcome <- tryCatch(
      list(probability = predict(final_fit, checked$data, type = "prob")$.pred_pos[[1]],
           warnings = checked$warnings, values = values),
      error = function(e) list(errors = paste("Prediction failed:", conditionMessage(e)),
                               values = values))
    result(outcome)
  })

  observeEvent(input$reset, {
    for (v in PREDICTORS) updateNumericInput(session, v, value = default_values[[v]])
    updateSliderInput(session, "threshold", value = 0.5)
    result(NULL)
  })

  output$prediction_result <- renderUI({
    r <- result()
    if (is.null(r)) {
      return(p(class = "text-muted", "Enter the values and click Run Prediction."))
    }
    stale <- if (!identical(r$values, current_values())) {
      div(class = "alert alert-secondary py-2",
          "The inputs have changed. Click Run Prediction to update the result.")
    }
    if (!is.null(r$errors)) {
      return(tagList(stale, div(class = "alert alert-danger", role = "alert",
        strong("Please correct the following:"),
        tags$ul(lapply(r$errors, tags$li)))))
    }
    positive <- r$probability >= input$threshold
    colour <- if (positive) "#D95F0E" else "#2C7FB8"
    tagList(
      stale,
      h2(style = paste0("color:", colour), id = "predicted_class",
         paste("Predicted class:", if (positive) "POSITIVE" else "NEGATIVE")),
      h4(id = "predicted_probability",
         sprintf("Probability of the positive class: %.1f%%", 100 * r$probability)),
      div(style = "position:relative;height:22px;background:#e9ecef;border-radius:11px;",
        div(style = sprintf("width:%.1f%%;height:100%%;background:%s;border-radius:11px;",
                            100 * r$probability, colour)),
        div(style = sprintf("position:absolute;left:%.1f%%;top:-4px;height:30px;width:3px;background:#222;",
                            100 * input$threshold))),
      p(class = "mt-2", sprintf("Threshold: %.0f%% (black marker). Model: %s.",
                                100 * input$threshold, selected_label)),
      if (length(r$warnings)) div(class = "alert alert-warning",
        tags$ul(class = "mb-0", lapply(r$warnings, tags$li)))
    )
  })

  curve_plot <- function(x, y, xlab, ylab, colour, ref_x, ref_y) {
    plot_ly() %>%
      add_paths(x = ref_x, y = ref_y, line = list(dash = "dash", color = "grey"),
                hoverinfo = "skip", name = "No skill") %>%
      add_paths(x = x, y = y, line = list(color = colour, width = 3), name = "Model",
                hovertemplate = paste0(xlab, ": %{x:.3f}<br>", ylab,
                                       ": %{y:.3f}<extra></extra>")) %>%
      layout(xaxis = list(title = xlab, range = c(0, 1)),
             yaxis = list(title = ylab, range = c(0, 1.02)), showlegend = FALSE)
  }
  output$roc_plot <- renderPlotly(
    curve_plot(1 - roc_data$specificity, roc_data$sensitivity,
               "False positive rate", "True positive rate", "#176B87",
               c(0, 1), c(0, 1)))
  prevalence <- mean(predictions$diabetes == "pos")
  output$pr_plot <- renderPlotly(
    curve_plot(pr_data$recall, pr_data$precision, "Recall", "Precision",
               "#D95F0E", c(0, 1), rep(prevalence, 2)))

  output$confusion_table <- renderTable(
    data.frame(
      `Predicted \\ Actual` = c("Predicted positive", "Predicted negative"),
      `Actual positive` = c(cell("pos", "pos"), cell("neg", "pos")),
      `Actual negative` = c(cell("pos", "neg"), cell("neg", "neg")),
      check.names = FALSE),
    bordered = TRUE, width = "100%", align = "lcc", digits = 0)

  output$cv_plot <- renderPlotly({
    d <- ranking[order(ranking$roc_auc), ]
    d$name <- factor(model_labels[d$model], levels = model_labels[d$model])
    plot_ly(d, x = ~roc_auc, y = ~name, type = "scatter", mode = "markers",
            marker = list(size = 11, color = "#176B87"),
            error_x = list(array = d$roc_auc_std_err, color = "grey"),
            hovertemplate = "%{y}: %{x:.4f}<extra></extra>") %>%
      layout(xaxis = list(title = "Mean ROC-AUC (bars: one standard error)"),
             yaxis = list(title = ""))
  })

  output$ranking_table <- renderDT({
    d <- as.data.frame(ranking)
    d$model <- unname(model_labels[d$model])
    names(d) <- c("Model", "ROC-AUC", "SE", "PR-AUC", "Accuracy", "Recall",
                  "Specificity", "Precision", "F1", "Brier")
    simple_table(d) %>% formatRound(2:10, 4)
  })

  output$predictions_table <- renderDT({
    d <- data.frame(
      Row = predictions$row_id, Actual = predictions$diabetes,
      Predicted = predictions$predicted_class,
      `P(pos)` = predictions$.pred_pos, `P(neg)` = predictions$.pred_neg,
      Correct = ifelse(predictions$diabetes == predictions$predicted_class, "yes", "no"),
      predictions[PREDICTORS], check.names = FALSE)
    datatable(d, rownames = FALSE, filter = "top", class = "compact stripe",
              options = list(pageLength = 10, scrollX = TRUE)) %>%
      formatRound(c("P(pos)", "P(neg)"), 3)
  })

  output$variables_table <- renderDT(simple_table(descriptions))
  output$hyper_table <- renderDT({
    d <- as.data.frame(hyper[hyper$model == selected, c("hyperparameter", "value")])
    names(d) <- c("Hyperparameter", "Value")
    simple_table(d)
  })
  output$importance_plot <- renderPlotly({
    d <- importance[order(importance$relative), ]
    d$variable <- factor(d$variable, levels = d$variable)
    plot_ly(d, x = ~relative, y = ~variable, type = "bar", orientation = "h",
            marker = list(color = "#176B87"),
            hovertemplate = "%{y}: %{x:.1%}<extra></extra>") %>%
      layout(xaxis = list(title = "Relative importance", tickformat = ".0%"),
             yaxis = list(title = ""))
  })
}

shinyApp(ui, server)
