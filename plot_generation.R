library(readr)
library(tidyverse)
X200_rounds_S_python <- read_csv("~/zbt/github_repo/DPMFuelCellChannel/200-rounds-S-python.csv", 
                                 col_names = FALSE)

X200rounds_S_matlab <- read_csv("~/zbt/github_repo/DPMFuelCellChannel/200rounds-S-matlab.csv", 
                                col_names = FALSE)
names(X200_rounds_S_python) <- c("t", "TotalP", "sum_Vevap", "mean_velocity")

names(X200rounds_S_matlab) <-  c("t", "TotalP", "sum_Vevap", "mean_velocity")

X200rounds_S_matlab["iteration"] <- seq(1, 201)
X200rounds_S_matlab["lang"] <- rep("matlab", 201)
X200_rounds_S_python["iteration"] <- seq(1, 200)
X200_rounds_S_python["lang"] <- rep("python", 200)


S <- rbind(X200_rounds_S_python, X200rounds_S_matlab)
S %>%
  group_by(lang) %>%
ggplot(aes(iteration, TotalP, color = lang)) + geom_line() + theme_bw()


X200_rounds_Droplets_matlab <- read_csv("~/zbt/github_repo/DPMFuelCellChannel/200-rounds-Droplets-matlab.csv", 
                                        col_names = FALSE)
X200_rounds_Droplets_python <- read_csv("~/zbt/github_repo/DPMFuelCellChannel/200-rounds-Droplets-python.csv", 
                                        col_names = FALSE)

python_droplets <- X200_rounds_Droplets_python %>%
  select(num_range("X", 3:6), X28) %>%
  rename("X" = X3, "Y" = X4, "Z" = X5, "Regime" = X6, "Iteration" = X28) %>%
  mutate("lang" = "python")

matlab_droplets <- X200_rounds_Droplets_matlab %>%
  select(num_range("X", 3:6), X28) %>%
  rename("X" = X3, "Y" = X4, "Z" = X5, "Regime" = X6, "Iteration" = X28) %>%
  mutate("lang" = "matlab", Iteration = Iteration + 1)

droplets <- rbind(python_droplets, matlab_droplets)
head(matlab_droplets)
head(python_droplets)

  droplets %>%
  group_by(Iteration, lang) %>%
  summarise(no_droplets = n(), .groups = "drop") %>%
  ungroup() %>%
  ggplot(aes(Iteration, no_droplets, color = lang)) +
  geom_line() +
  geom_point() +
  theme_bw() +
  labs(title = "Anzahl Droplets je Iteration") +
  xlab("Iteration") +
  ylab("Anzahl Droplets")