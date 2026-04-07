# Script Settings and Resources
setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
library(tidyverse)
library(caret)
library(xgboost) # install.packages("xgboost", repos = "https://p3m.dev/cran/2025-12-01") this took.....hours to get to work
library(haven)

# Data Import and Cleaning
gss_tbl <- read_sav("../data/GSS2016.sav", user_na = TRUE) %>%
  zap_missing() %>% # Convert tagged missingness values (there are many) to NA
  filter(!is.na(mosthrs)) %>% # remove NAs for work hours
  select(-hrs1, -hrs2) %>% # select all, but hrs1 and 2 variables
  select(where(~ mean(is.na(.)) < 0.75)) %>% # select all with less than 75% missingness to be retained
  mutate(across(everything(), as.numeric)) # coerce all data to numeric
  


# Visualization
gss_tbl %>%
  ggplot(aes(mosthrs)) + # plot univariate mosthrs data
  geom_histogram(fill = "steelblue") # Added blue fill color because it's easier on the eyes than the default.

# Analysis
set.seed(7) # set seed for reproducability
training_rows <- createDataPartition(gss_tbl$mosthrs, p = 0.75, list = FALSE) # partition data
training_data <- gss_tbl[training_rows, ] # save training data
holdout_data <- gss_tbl[-training_rows, ] # save test data

cross_val_control <- trainControl(
  method = "cv", # cross validation
  number = 10, # 10-fold
  search = "random",
  verboseIter = TRUE # Training log
)

model1 <- train(
  mosthrs ~ ., # set outcome
  training_data, # training dataset
  na.action = na.pass, # added na.pass to skipp NAs
  method = "lm", #OLS Linear Model as required
  preProcess = c("zv", "center", "scale", "medianImpute"), # zv used as there are zero variance columns, centered, scaled, and median imputed. steps done in required order
  trControl = cross_val_control) # Use saved fold


model2 <- train(
  mosthrs ~ ., # set outcome
  training_data, # training dataset
  na.action = na.pass, # added na.pass to skipp NAs
  method = "glmnet", # elastic net using glmnet as enet was giving me a lot of problemts
  preProcess = c("zv", "center", "scale", "medianImpute"), # zv used as there are zero variance columns, centered, scaled, and median imputed. steps done in required order
  tuneGrid = expand.grid( # grid search
    alpha = c(0,1), # elasticnet settings between lasso and ridge
    lambda = seq(0.001, 0.1, length = 10) # penalization/regularization 
  ),
  trControl = cross_val_control # Use saved fold
)
  
model3 <- train(
  mosthrs ~ ., # set outcome
  training_data, # training dataset
  na.action = na.pass, # added na.pass to skipp NAs
  method = "ranger", # random forest 
  preProcess = c("zv", "center", "scale", "medianImpute"), # zv used as there are zero variance columns, centered, scaled, and median imputed. steps done in required order
  tuneGrid = expand.grid( # grid search
    mtry = c(239, 387, 410, 522), # Based on tested values ploted on RMSE skipped 21 due to massive RMSE compared to other values
    splitrule = c("variance", "extratrees"), #pulled from help("ranger") 
    min.node.size = 5 
  ),
  trControl = cross_val_control # Use saved fold
  )

model4 <- train(
  mosthrs ~.,  # set outcome
  data = training_data,# training dataset
  na.action = na.pass, # added na.pass to skipp NAs
  method = "xgbTree", #eXtreme Gradient Boost selected tree
  preProcess = c("zv", "center", "scale", "medianImpute"), # zv used as there are zero variance columns, centered, scaled, and median imputed. steps done in required order
  tuneGrid = expand.grid( # grid search
    nrounds = 50, # number of boosting rounds
    eta = c(0.01, 0.1, 0.3), # learning rates
    max_depth = c(3, 6, 9), # tree depth
    min_child_weight = c(1, 5, 10), # smin sum of weight in a leaf
    gamma = c(0, 1, 5), # min loss reduction in split
    colsample_bytree = c(.5, .8, 1), # fraction of features per leaf
    subsample = c(.5, .8, 1) 
  ), #fraction of rows per tree
  verbose = 0, # needed to run otherwise it just prints list of options
  trControl = cross_val_control # Use saved fold
)
models <- list( #model list for easier processing later
  lm = model1,
  elastic_net = model2,
  rf = model3,
  xgb = model4
)
cv_sum <- summary(resamples(models)) # Estimates for 10-fold CV

preds1 <- predict(model1, newdata = holdout_data, na.action = na.pass) # Estimates for holdout cv for each model
preds2 <- predict(model2, newdata = holdout_data, na.action = na.pass)
preds3 <- predict(model3, newdata = holdout_data, na.action = na.pass)
preds4 <- predict(model4, newdata = holdout_data, na.action = na.pass)


# Publication
table1_tbl <- tibble(
  algo = names(models), # pull algo names from model list
  cv_rsq = sub("^0", "", round(sapply(models, function(m) {
    getTrainPerf(m)[["TrainRsquared"]] #sapply to get performance of each model and make formatting changes
  }), 2)),
  ho_rsq = paste0(
    sub("^0", "", round(c( # again remove leading zero
      cor(as.numeric(preds1), holdout_data$mosthrs, use = "complete.obs")^2, # pull ho_rsv for each model
      cor(as.numeric(preds2), holdout_data$mosthrs)^2,
      cor(preds3, holdout_data$mosthrs)^2,
      cor(as.numeric(preds4), holdout_data$mosthrs)^2
    ), 2)) # round
  )
) %>%
  write_csv(file = "../figs/table1.csv") # save as csv

# Q1 How did your results change between models? Why do you think this happened, specifically?

# Answer: The linear model performed poorly indicating the relationship between the predictors and outcome was poorly captured by a simple linear combination. Not surprising do to the massive number of predictors as some are bound to be highly correlated. Elastic net showed huge improvement which suggests some of the effect is linear, but regularization handled the correlated variables and prevented over fitting. The latter models perform better because they can capture complex nonlinear relationships and the interactions among predictors mentioned previously.
  
# Q2 How did you results change between k-fold CV and holdout CV? Why do you think this happened, specifically?

# Answer: It went down in holdout, becuase that is predicting on data outside of the training set. So the model is slightly overfitted to it's training data.
  
# Q3 Among the four models, which would you choose for a real-life prediction problem, and why? Are there tradeoffs? Write up to a paragraph.

# Answer: Random forests. It gave me about the same results much quicker than xgbTree. Around an hour quicker. And these two models had the highest in and out of sample R^2