# Script Settings and Resources
setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
library(tidyverse)
library(caret)
library(xgboost)

# Data Import and Cleaning
gss_tbl <- haven::read_sav("../data/GSS2016.sav", user_na = TRUE) %>%
  haven::zap_missing() %>% # Convert tagged missingness values (there are many) to NA
  filter(!is.na(mosthrs)) %>% # remove NAs for work hours
  select(-hrs1, -hrs2) %>% # select all, but hrs1 and 2 variables
  select(where(~ mean(is.na(.)) < 0.75)) # select all with less than 75% missingness to be retained


# Visualization
gss_tbl %>%
  ggplot(aes(mosthrs)) + 
  geom_histogram(fill = "steelblue") # Added blue fill color because it's easier on the eyes than the default.

# Analysis
for (m in c("lm", "enet", "rf", "xgbTree")) { # loop through models
  train(mosthrs ~ ., gss_tbl, method = m, # pass looped models to method as m
        trControl = trainControl(method = "cv", number = 10), # Add 10-fold CV
        preProcess = "medianImpute",
        ) # Median impute any missing data
}
# Find a way to add split and solve NA.fail issue



# Publication
#NEEDS TO BE SINGLE LOOP