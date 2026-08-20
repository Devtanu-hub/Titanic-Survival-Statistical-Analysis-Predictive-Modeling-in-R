############################################################
# Week 3 Task: Statistical Analysis & Predictive Modeling in R
# Dataset : Titanic Passenger Data (titanic_cleaned.csv)
# Author  : Data Analytics Intern
############################################################

## 0. SETUP -------------------------------------------------
required_pkgs <- c("dplyr", "ggplot2", "caret", "pROC", "car", "broom")
new_pkgs <- required_pkgs[!(required_pkgs %in% installed.packages()[,"Package"])]
if(length(new_pkgs)) install.packages(new_pkgs)

library(dplyr)
library(ggplot2)
library(caret)
library(pROC)
library(car)
library(broom)

set.seed(42)
titanic <- read.csv("titanic_cleaned.csv", stringsAsFactors = FALSE)
titanic$Survived <- factor(titanic$Survived, levels = c(0,1), labels = c("Died","Survived"))

## 1. HYPOTHESIS TESTING --------------------------------------

# H1: Mean age differs between survivors and non-survivors (Welch two-sample t-test)
t_age <- t.test(Age ~ Survived, data = titanic)
print(t_age)

# Check normality assumption underlying the t-test
shapiro_age <- shapiro.test(sample(titanic$Age, 500))
print(shapiro_age)
# Age is right-skewed / not normal (p < .001) -> t-test is used for its
# robustness under CLT at n=891, but results are cross-checked with the
# non-parametric Wilcoxon rank-sum test below.
wilcox_age <- wilcox.test(Age ~ Survived, data = titanic)
print(wilcox_age)

# H2: Survival is independent of Sex (chi-square test of independence)
tab_sex <- table(titanic$Sex, titanic$Survived)
chi_sex <- chisq.test(tab_sex)
print(chi_sex)

# H3: Survival is independent of Passenger Class (chi-square test)
tab_pclass <- table(titanic$Pclass, titanic$Survived)
chi_pclass <- chisq.test(tab_pclass)
print(chi_pclass)

# Correlation of numeric predictors with Survived (point-biserial via cor())
num_vars <- titanic %>%
  transmute(Survived = as.numeric(Survived) - 1, Pclass, Age, SibSp, Parch,
            Fare_capped, CabinKnown, Sex_encoded)
round(cor(num_vars), 3)

## 2. TRAIN / TEST SPLIT ----------------------------------------
train_idx <- createDataPartition(titanic$Survived, p = 0.7, list = FALSE)
train_df  <- titanic[train_idx, ]
test_df   <- titanic[-train_idx, ]

model_vars <- c("Pclass","Sex_encoded","Age","SibSp","Parch",
                 "Fare_capped","CabinKnown","Embarked_C","Embarked_Q")
form <- as.formula(paste("Survived ~", paste(model_vars, collapse = " + ")))

## 3. MODEL BUILDING: LOGISTIC REGRESSION ------------------------
log_model <- glm(form, data = train_df, family = binomial(link = "logit"))
summary(log_model)

# Odds ratios with 95% CIs
exp(cbind(OddsRatio = coef(log_model), confint(log_model)))

# Multicollinearity check
vif(log_model)

## 4. CROSS-VALIDATION -------------------------------------------
ctrl <- trainControl(method = "cv", number = 10,
                      classProbs = TRUE, summaryFunction = twoClassSummary)
cv_model <- train(form, data = train_df, method = "glm", family = "binomial",
                   trControl = ctrl, metric = "ROC")
print(cv_model)

## 5. TEST SET EVALUATION ----------------------------------------
test_probs <- predict(log_model, newdata = test_df, type = "response")
test_pred  <- factor(ifelse(test_probs > 0.5, "Survived", "Died"),
                      levels = c("Died","Survived"))

conf_mat <- confusionMatrix(test_pred, test_df$Survived, positive = "Survived")
print(conf_mat)

roc_obj <- roc(response = test_df$Survived, predictor = test_probs, levels = c("Died","Survived"))
auc(roc_obj)

## 6. DIAGNOSTIC PLOTS --------------------------------------------

# 6a. ROC curve
png("plots/08_roc_curve.png", width = 650, height = 550, res = 120)
plot(roc_obj, col = "#4C72B0", lwd = 2, main = "ROC Curve - Logistic Regression (Test Set)")
dev.off()

# 6b. Confusion matrix heatmap
cm_df <- as.data.frame(conf_mat$table)
ggplot(cm_df, aes(Prediction, Reference, fill = Freq)) +
  geom_tile() + geom_text(aes(label = Freq), size = 6) +
  scale_fill_gradient(low = "white", high = "#4C72B0") +
  labs(title = "Confusion Matrix - Test Set")
ggsave("plots/09_confusion_matrix.png", width = 5, height = 4.5)

# 6c. Coefficient / effect size plot
coef_tbl <- tidy(log_model) %>% filter(term != "(Intercept)")
ggplot(coef_tbl, aes(x = reorder(term, estimate), y = estimate)) +
  geom_col(aes(fill = estimate > 0)) +
  coord_flip() +
  labs(title = "Predictor Effects on Survival Log-Odds", x = "", y = "Coefficient") +
  theme(legend.position = "none")
ggsave("plots/10_coefficients.png", width = 7, height = 5)

# 6d. Binned residual plot (standard diagnostic for logistic regression,
#     since raw residual-vs-fitted plots are uninformative for binary outcomes)
fitted_vals <- fitted(log_model)
resid_vals  <- residuals(log_model, type = "deviance")
binnedplot_df <- data.frame(fitted = fitted_vals, resid = resid_vals) %>%
  mutate(bin = ntile(fitted, 10)) %>%
  group_by(bin) %>%
  summarise(mean_fitted = mean(fitted), mean_resid = mean(resid))

ggplot(binnedplot_df, aes(mean_fitted, mean_resid)) +
  geom_point(color = "#4C72B0", size = 2) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  labs(title = "Binned Residual Plot", x = "Mean Fitted Probability", y = "Mean Deviance Residual")
ggsave("plots/11_binned_residuals.png", width = 6.5, height = 5)

## 7. SUMMARY ------------------------------------------------------
cat("Training rows:", nrow(train_df), " | Test rows:", nrow(test_df), "\n")
cat("10-fold CV AUC (train):", round(max(cv_model$results$ROC), 3), "\n")
cat("Test-set AUC           :", round(as.numeric(auc(roc_obj)), 3), "\n")
cat("Test-set Accuracy      :", round(conf_mat$overall["Accuracy"], 3), "\n")
cat("Test-set Sensitivity   :", round(conf_mat$byClass["Sensitivity"], 3), "\n")
cat("Test-set Specificity   :", round(conf_mat$byClass["Specificity"], 3), "\n")

############################################################
# END OF SCRIPT
############################################################
